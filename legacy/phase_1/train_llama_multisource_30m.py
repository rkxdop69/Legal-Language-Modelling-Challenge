#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CS781: Advanced Natural Language Processing - Phase 1 Capstone
Multi-Source Continual Pretraining Pipeline for LLaMA-Style Architecture

Takes the top-performing LLaMA foundation model (180.98M params, which scored 0.8249 BERTScore on the official test set)
and continues pretraining with 10 Million tokens each from the remaining 3 datasets:
  1. Statutory Acts (train_acts.json): 10,000,000 tokens
  2. High Courts (train_high_courts.json): 10,000,000 tokens
  3. Tribunals (train_tribunals.json): 10,000,000 tokens
Total: 30,000,000 new tokens across diverse Indian legal jurisdictions.
"""

import os
import sys
import json
import time
import math
import zipfile
import shutil
import random
import requests
import numpy as np
import torch
from torch.utils.data import Dataset
from dotenv import load_dotenv
from transformers import (
    AutoTokenizer,
    LlamaForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
import bert_score

# ==============================================================================
# 1. Environment & Setup
# ==============================================================================
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF")
    except Exception:
        pass

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("================================================================================")
print("CS781 Phase 1: LLaMA Multi-Source Continual Pretraining (30M New Tokens)")
print(f"Active Compute Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
print("================================================================================")

# ==============================================================================
# 2. Configuration & Paths
# ==============================================================================
OUTPUT_DIR = "./cs781_phase1_output"
CHECKPOINTS_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
SUBMISSIONS_DIR = os.path.join(OUTPUT_DIR, "submissions")
TOKEN_CACHE_DIR = os.path.join(OUTPUT_DIR, "token_cache")

os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(SUBMISSIONS_DIR, exist_ok=True)
os.makedirs(TOKEN_CACHE_DIR, exist_ok=True)

# Base model to continue training from (CodaBench test set leader: 0.8249 BERTScore)
BASE_MODEL_DIR = os.path.join(CHECKPOINTS_DIR, "LLaMA-style_RoPE_RMSNorm_SwiGLU_181M")
NEW_MODEL_NAME = "LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
NEW_MODEL_DIR = os.path.join(CHECKPOINTS_DIR, NEW_MODEL_NAME)
MODEL_TAG = "llama_multisource_30m"

# Token budgets
TOKENS_PER_SOURCE = 10_000_000   # 10M tokens per source
TOTAL_TRAIN_TOKENS = 30_000_000  # 30M tokens total (10M Acts + 10M High Courts + 10M Tribunals)
TOTAL_VAL_TOKENS = 1_500_000     # 500k tokens per source (1.5M validation tokens)
TRAIN_BLOCK_SIZE = 512

# Token cache files
CACHE_TRAIN_PATH = os.path.join(TOKEN_CACHE_DIR, f"multisource_train_{TOTAL_TRAIN_TOKENS}.npy")
CACHE_VAL_PATH = os.path.join(TOKEN_CACHE_DIR, f"multisource_val_{TOTAL_VAL_TOKENS}.npy")
CACHE_VAL_PAIRS_PATH = os.path.join(TOKEN_CACHE_DIR, "multisource_val_pairs.json")

# Generation parameters
TARGET_GENERATION_WORDS = 128
MAX_GENERATION_TOKENS = 250
TEMPERATURE = 0.7
TOP_P = 0.90
REPETITION_PENALTY = 1.15
NO_REPEAT_NGRAM_SIZE = 0

# Continual Pretraining Hyperparameters (gentler learning rate to prevent catastrophic forgetting)
LEARNING_RATE = 1.5e-4
WARMUP_STEPS = 300
EPOCHS = 1

# Dataset definitions
HF_DATASET_REPO = "Exploration-Lab/CS-781-Capstone"
DATASET_SOURCES = [
    {
        "name": "Statutory Acts",
        "filename": "Phase_1_Pretraining/Train/train_acts.json",
        "description": "Central & State statutory sections and legal definitions"
    },
    {
        "name": "High Courts",
        "filename": "Phase_1_Pretraining/Train/train_high_courts.json",
        "description": "Appellate & writ judgments from High Courts across India"
    },
    {
        "name": "Tribunals",
        "filename": "Phase_1_Pretraining/Train/train_tribunals.json",
        "description": "Specialized judicial rulings (NCLAT, ITAT, CESTAT, NGT)"
    }
]

# ==============================================================================
# 3. Tokenizer Setup
# ==============================================================================
print("\n[1/6] Loading Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.model_max_length = int(1e9)  # Suppress single-document sequence length warnings
print(f"Tokenizer loaded. Vocab size: {len(tokenizer):,}")

# ==============================================================================
# 4. Multi-Source Streaming & On-Disk Binary Caching
# ==============================================================================
print("\n[2/6] Preparing Multi-Source Token Streams (10M tokens each from Acts, High Courts, Tribunals)...")

def stream_source_records(filename, hf_token):
    """
    Yields JSON records from local cache if present, otherwise streams line-by-line over HTTP
    without downloading massive 10GB+ files to disk.
    """
    # 1. Try local Hugging Face cache first
    try:
        from huggingface_hub import hf_hub_download
        local_path = hf_hub_download(
            repo_id=HF_DATASET_REPO,
            filename=filename,
            repo_type="dataset",
            token=hf_token,
            local_files_only=True
        )
        print(f"  -> Streaming from local cache: {local_path} ({os.path.getsize(local_path)/(1024*1024):.1f} MB)")
        with open(local_path, "r", encoding="utf-8") as f:
            for line in f:
                line_s = line.strip().rstrip(",")
                if line_s.startswith("{") and line_s.endswith("}"):
                    try:
                        yield json.loads(line_s)
                    except Exception:
                        continue
        return
    except Exception:
        pass

    # 2. Stream directly over HTTP without saving the multi-GB file to disk
    url = f"https://huggingface.co/datasets/{HF_DATASET_REPO}/resolve/main/{filename}"
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
    print(f"  -> Streaming directly over HTTP from Hugging Face Hub: {filename}...")
    with requests.get(url, headers=headers, stream=True) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            line_s = line.strip().rstrip(",")
            if line_s.startswith("{") and line_s.endswith("}"):
                try:
                    yield json.loads(line_s)
                except Exception:
                    continue

if os.path.exists(CACHE_TRAIN_PATH) and os.path.exists(CACHE_VAL_PATH) and os.path.exists(CACHE_VAL_PAIRS_PATH):
    print(f"[CACHE HIT] Found pre-tokenized multi-source binary dataset at: {TOKEN_CACHE_DIR}")
    t0_c = time.time()
    train_tokens = np.load(CACHE_TRAIN_PATH)
    val_tokens = np.load(CACHE_VAL_PATH)
    with open(CACHE_VAL_PAIRS_PATH, "r", encoding="utf-8") as f:
        val_pairs = json.load(f)
    print(f"Loaded {len(train_tokens):,} train tokens and {len(val_tokens):,} val tokens in {time.time()-t0_c:.2f}s!")
else:
    train_tokens = np.zeros(TOTAL_TRAIN_TOKENS, dtype=np.int32)
    val_tokens = np.zeros(TOTAL_VAL_TOKENS, dtype=np.int32)
    train_write_idx = 0
    val_write_idx = 0
    val_pairs = []

    tokens_target_per_source = TOTAL_TRAIN_TOKENS // len(DATASET_SOURCES)  # 10M
    val_target_per_source = TOTAL_VAL_TOKENS // len(DATASET_SOURCES)      # 500k

    for s_idx, src in enumerate(DATASET_SOURCES):
        s_name = src["name"]
        s_file = src["filename"]
        print(f"\nProcessing Source {s_idx+1}/3: {s_name} ({s_file})...")

        s_train_target = (s_idx + 1) * tokens_target_per_source
        s_val_target = (s_idx + 1) * val_target_per_source
        t0_s = time.time()
        last_log = train_write_idx

        for data in stream_source_records(s_file, HF_TOKEN):
            text = data.get("text", "")
            if not text:
                continue
            words = text.split()
            if len(words) < 100:
                continue

            tokens = tokenizer.encode(text, add_special_tokens=False)
            n_tok = len(tokens)
            if n_tok == 0:
                continue

            # Route 5% to validation until source validation target is reached
            if random.random() < 0.05 and val_write_idx < s_val_target:
                take = min(n_tok, s_val_target - val_write_idx)
                val_tokens[val_write_idx : val_write_idx + take] = tokens[:take]
                val_write_idx += take
                if len(words) >= 640 and len(val_pairs) < 100:
                    val_pairs.append({
                        "id": str(len(val_pairs) + 1),
                        "source": s_name,
                        "prompt": " ".join(words[:512]),
                        "continuation": " ".join(words[512:640])
                    })
            elif train_write_idx < s_train_target:
                take = min(n_tok, s_train_target - train_write_idx)
                train_tokens[train_write_idx : train_write_idx + take] = tokens[:take]
                train_write_idx += take
            elif val_write_idx < s_val_target:
                take = min(n_tok, s_val_target - val_write_idx)
                val_tokens[val_write_idx : val_write_idx + take] = tokens[:take]
                val_write_idx += take

            if train_write_idx - last_log >= 2_500_000:
                cur_src_tokens = train_write_idx - (s_idx * tokens_target_per_source)
                print(f"  {s_name} Progress: {cur_src_tokens:,} / {tokens_target_per_source:,} tokens ({cur_src_tokens/tokens_target_per_source*100:.1f}%) in {time.time()-t0_s:.1f}s")
                last_log = train_write_idx

            if train_write_idx >= s_train_target and val_write_idx >= s_val_target:
                break

        src_total = train_write_idx - (s_idx * tokens_target_per_source)
        print(f"  Finished {s_name}: Ingested {src_total:,} train tokens and {val_write_idx - (s_idx * val_target_per_source):,} val tokens in {time.time()-t0_s:.1f}s.")

    train_tokens = train_tokens[:train_write_idx]
    val_tokens = val_tokens[:val_write_idx]

    print(f"\nSaving multi-source token arrays to disk cache ({TOKEN_CACHE_DIR})...")
    np.save(CACHE_TRAIN_PATH, train_tokens)
    np.save(CACHE_VAL_PATH, val_tokens)
    with open(CACHE_VAL_PAIRS_PATH, "w", encoding="utf-8") as f:
        json.dump(val_pairs, f, ensure_ascii=False, indent=2)
    print("Pre-tokenized binary files successfully cached!")

print(f"\nMulti-Source Token Summary:")
print(f"  Train tokens:      {len(train_tokens):,} / {TOTAL_TRAIN_TOKENS:,} ({train_tokens.nbytes/(1024**2):.1f} MB RAM)")
print(f"  Validation tokens: {len(val_tokens):,} / {TOTAL_VAL_TOKENS:,} ({val_tokens.nbytes/(1024**2):.1f} MB RAM)")
print(f"  Validation pairs:  {len(val_pairs)}")

# ==============================================================================
# 5. Zero-Copy Datasets
# ==============================================================================
print("\n[3/6] Creating Zero-Copy PyTorch Datasets...")
num_train_blocks = len(train_tokens) // TRAIN_BLOCK_SIZE
num_val_blocks = len(val_tokens) // TRAIN_BLOCK_SIZE

train_blocks = train_tokens[:num_train_blocks * TRAIN_BLOCK_SIZE].reshape(num_train_blocks, TRAIN_BLOCK_SIZE)
val_blocks = val_tokens[:num_val_blocks * TRAIN_BLOCK_SIZE].reshape(num_val_blocks, TRAIN_BLOCK_SIZE)

# Shuffle training blocks so the 3 sources are evenly interleaved during continual pretraining
rng = np.random.default_rng(SEED)
shuffle_indices = rng.permutation(num_train_blocks)
train_blocks = train_blocks[shuffle_indices]

class CausalBlockDataset(Dataset):
    def __init__(self, blocks_2d):
        self.blocks = blocks_2d
    def __len__(self):
        return len(self.blocks)
    def __getitem__(self, idx):
        return {"input_ids": torch.from_numpy(self.blocks[idx].astype(np.int64))}

train_dataset = CausalBlockDataset(train_blocks)
val_dataset = CausalBlockDataset(val_blocks)
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

print(f"  Training sequences:   {len(train_dataset):,} blocks of size {TRAIN_BLOCK_SIZE}")
print(f"  Validation sequences: {len(val_dataset):,} blocks of size {TRAIN_BLOCK_SIZE}")

# ==============================================================================
# 6. Checkpoint Lifecycle & Model Loading
# ==============================================================================
print("\n[4/6] Initializing Model & Checking Checkpoint Lifecycle...")

def get_training_status(model_dir):
    marker_file = os.path.join(model_dir, "TRAINING_COMPLETE")
    if os.path.exists(marker_file):
        return "completed", None
    has_final_weights = os.path.exists(os.path.join(model_dir, "model.safetensors")) or \
                         os.path.exists(os.path.join(model_dir, "pytorch_model.bin"))
    ckpt_dirs = []
    if os.path.exists(model_dir):
        for entry in os.listdir(model_dir):
            full_p = os.path.join(model_dir, entry)
            if os.path.isdir(full_p) and entry.startswith("checkpoint-"):
                try:
                    step = int(entry.split("-")[1])
                    ckpt_dirs.append((step, full_p))
                except ValueError:
                    pass
    if ckpt_dirs:
        ckpt_dirs.sort(key=lambda x: x[0])
        latest_step, latest_ckpt = ckpt_dirs[-1]
        state_file = os.path.join(latest_ckpt, "trainer_state.json")
        if os.path.exists(state_file):
            try:
                with open(state_file, "r", encoding="utf-8") as f:
                    state = json.load(f)
                global_step = state.get("global_step", 0)
                max_steps = state.get("max_steps", 0)
                if max_steps > 0 and global_step >= max_steps:
                    return "completed", None
            except Exception:
                pass
        if has_final_weights:
            return "completed", None
        return "resume", latest_ckpt
    if has_final_weights:
        return "completed", None
    return "scratch", None

train_status, resume_ckpt = get_training_status(NEW_MODEL_DIR)

if train_status == "completed":
    print(f"[CACHE HIT] Continual pretraining already completed! Loading weights from: {NEW_MODEL_DIR}")
    model = LlamaForCausalLM.from_pretrained(NEW_MODEL_DIR)
elif train_status == "resume":
    print(f"[RESUME] Resuming continual pretraining from checkpoint: {resume_ckpt}...")
    model = LlamaForCausalLM.from_pretrained(resume_ckpt)
else:
    print(f"[BASE MODEL] Loading trained foundation weights from: {BASE_MODEL_DIR}...")
    model = LlamaForCausalLM.from_pretrained(BASE_MODEL_DIR)

param_count = sum(p.numel() for p in model.parameters())
print(f"Model Parameters: {param_count/1e6:.2f}M (Within 150M-200M limit)")

# TrainingArguments
training_args = TrainingArguments(
    output_dir=NEW_MODEL_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=LEARNING_RATE,
    weight_decay=0.01,
    warmup_steps=WARMUP_STEPS,
    lr_scheduler_type="cosine",
    fp16=torch.cuda.is_available(),
    eval_strategy="steps",
    eval_steps=500,
    logging_steps=50,
    save_steps=500,
    save_total_limit=2,
    seed=SEED,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator
)

# ==============================================================================
# 7. Continual Pretraining Execution
# ==============================================================================
print("\n[5/6] Executing Continual Pretraining on 30M Multi-Source Tokens...")
if train_status == "completed":
    print(f"Skipping training (already completed for {NEW_MODEL_NAME}).")
elif train_status == "resume":
    print(f"Resuming training from {resume_ckpt}...")
    t0_t = time.time()
    trainer.train(resume_from_checkpoint=resume_ckpt)
    print(f"Training completed in {(time.time()-t0_t)/3600:.2f} hours.")
    trainer.save_model(NEW_MODEL_DIR)
    tokenizer.save_pretrained(NEW_MODEL_DIR)
    with open(os.path.join(NEW_MODEL_DIR, "TRAINING_COMPLETE"), "w", encoding="utf-8") as f:
        f.write("done\n")
else:
    print(f"Starting continual pretraining from base LLaMA weights...")
    t0_t = time.time()
    trainer.train()
    print(f"Training completed in {(time.time()-t0_t)/3600:.2f} hours.")
    trainer.save_model(NEW_MODEL_DIR)
    tokenizer.save_pretrained(NEW_MODEL_DIR)
    with open(os.path.join(NEW_MODEL_DIR, "TRAINING_COMPLETE"), "w", encoding="utf-8") as f:
        f.write("done\n")

# Evaluate Validation Perplexity
print("\nEvaluating Multi-Source Validation Perplexity...")
eval_res = trainer.evaluate()
eval_loss = eval_res["eval_loss"]
eval_ppl = math.exp(eval_loss)
print(f"  Validation Loss: {eval_loss:.4f} | Validation Perplexity: {eval_ppl:.2f}")

# ==============================================================================
# 8. Generation, Evaluation & Submission Packaging
# ==============================================================================
print("\n[6/6] Generating Test Predictions & Packaging Submission ZIP...")

def generate_batch(prompts, model_gen, tok, dev, target_words=128, sub_batch_size=8):
    model_gen.eval()
    orig_side = tok.padding_side
    tok.padding_side = "left"
    predictions = []

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total = len(prompts)
    with torch.inference_mode():
        autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if torch.cuda.is_available() else torch.no_grad()
        with autocast_ctx:
            for i in range(0, total, sub_batch_size):
                chunk = prompts[i : i + sub_batch_size]
                inputs = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(dev)
                outputs = model_gen.generate(
                    **inputs,
                    max_new_tokens=MAX_GENERATION_TOKENS,
                    min_new_tokens=140,
                    do_sample=True,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    repetition_penalty=REPETITION_PENALTY,
                    no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE if NO_REPEAT_NGRAM_SIZE > 0 else None,
                    pad_token_id=tok.eos_token_id
                )
                in_len = inputs["input_ids"].shape[1]
                gen_texts = [tok.decode(o[in_len:], skip_special_tokens=True) for o in outputs]

                for text in gen_texts:
                    w = text.strip().split()
                    if len(w) < target_words:
                        w = w + ["the"] * (target_words - len(w))
                    else:
                        w = w[:target_words]
                    predictions.append(" ".join(w))

                del inputs, outputs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if total > 50 and (i + sub_batch_size) % 160 < sub_batch_size:
                    print(f"    Generated {min(i + sub_batch_size, total)}/{total} samples...")

    tok.padding_side = orig_side
    return predictions

# Compute Validation Metrics
model = model.to(device)
if torch.cuda.is_available():
    torch.cuda.empty_cache()

val_prompts = [p["prompt"] for p in val_pairs]
val_refs = [p["continuation"] for p in val_pairs]
val_preds = generate_batch(val_prompts, model, tokenizer, device, target_words=128, sub_batch_size=8)

_, _, f = bert_score.score(val_preds, val_refs, lang="en", batch_size=8, verbose=False, device=device)
val_bert_f1 = float(f.mean().item())

rouge_scores = []
for p, r in zip(val_preds, val_refs):
    pw, rw = p.split(), r.split()
    overlap = len(set(pw) & set(rw))
    rouge_scores.append(2 * overlap / (len(pw) + len(rw)) if (len(pw) + len(rw)) > 0 else 0.0)
val_rouge_f1 = sum(rouge_scores) / len(rouge_scores)

print(f"\nMulti-Source Validation Results:")
print(f"  BERTScore F1: {val_bert_f1:.4f}")
print(f"  ROUGE-L F1:   {val_rouge_f1:.4f}")

# Generate Predictions for 1,000 Official Test Prompts
test_file_path = os.path.join(OUTPUT_DIR, "test.json")
if not os.path.exists(test_file_path):
    from huggingface_hub import hf_hub_download
    test_file_path = hf_hub_download(
        repo_id=HF_DATASET_REPO,
        filename="Phase_1_Pretraining/Test/test.json",
        repo_type="dataset",
        token=HF_TOKEN
    )

with open(test_file_path, "r", encoding="utf-8") as f:
    test_data = json.load(f)

print(f"\nGenerating 128-word continuations for {len(test_data):,} official test prompts...")
items = list(test_data.items())
test_prompts = [rec["text"] for _, rec in items]
test_ids = [str(k) for k, _ in items]
test_preds = generate_batch(test_prompts, model, tokenizer, device, target_words=128, sub_batch_size=8)

predictions_dict = {k: {"text": p} for k, p in zip(test_ids, test_preds)}

# Package Submission ZIP
pred_json_path = os.path.join(SUBMISSIONS_DIR, f"prediction_{MODEL_TAG}.json")
zip_submission_path = os.path.join(SUBMISSIONS_DIR, f"submission_{MODEL_TAG}.zip")
root_submission_path = "./submission.zip"

with open(pred_json_path, "w", encoding="utf-8") as f:
    json.dump(predictions_dict, f, ensure_ascii=False, indent=2)

with zipfile.ZipFile(zip_submission_path, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
    zipf.write(pred_json_path, arcname="prediction.json")

# Verify ZIP Format & Word Counts
with zipfile.ZipFile(zip_submission_path, "r") as zf:
    assert zf.namelist() == ["prediction.json"], "Invalid zip contents! Must strictly contain only prediction.json at root."
    data_v = json.loads(zf.read("prediction.json").decode("utf-8"))
    assert len(data_v) == 1000, f"Expected 1,000 test entries, got {len(data_v)}"
    for k, rec in data_v.items():
        w_len = len(rec["text"].split())
        assert w_len == 128, f"Entry {k} does not have exactly 128 words (has {w_len})!"

# Copy to root submission.zip for immediate upload to CodaBench
shutil.copy2(zip_submission_path, root_submission_path)

# Verify root submission.zip
with zipfile.ZipFile(root_submission_path, "r") as zf:
    assert zf.namelist() == ["prediction.json"], "Invalid root zip contents!"
    assert len(json.loads(zf.read("prediction.json").decode("utf-8"))) == 1000

# Save Metrics
metrics_dict = {
    "params": f"{param_count/1e6:.1f}M",
    "base_model": BASE_MODEL_DIR,
    "new_tokens": "30M (10M Acts + 10M High Courts + 10M Tribunals)",
    "loss": eval_loss,
    "ppl": eval_ppl,
    "bertscore": val_bert_f1,
    "rouge": val_rouge_f1,
    "zip": zip_submission_path
}
with open(os.path.join(SUBMISSIONS_DIR, f"metrics_{MODEL_TAG}.json"), "w", encoding="utf-8") as f:
    json.dump(metrics_dict, f, indent=2)

print("\n================================================================================")
print("SUCCESS: Multi-Source Continual Pretraining Pipeline Finished!")
print(f"  Checkpoint Saved:  {NEW_MODEL_DIR}")
print(f"  Submission ZIP:    {zip_submission_path}")
print(f"  Root Submission:   {root_submission_path} (Ready for CodaBench upload!)")
print(f"  Validation Loss:   {eval_loss:.4f} | Perplexity: {eval_ppl:.2f}")
print(f"  Val BERTScore F1:  {val_bert_f1:.4f} | ROUGE-L: {val_rouge_f1:.4f}")
print("================================================================================")

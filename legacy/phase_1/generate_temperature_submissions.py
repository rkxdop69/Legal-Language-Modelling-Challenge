#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CS781 Capstone Project: Phase 1
Inference & Submission Generator for LLaMA-230M Multi-Source Model
Evaluates and generates CodaBench submissions at Temperature = 0.5 and Temperature = 0.9.
"""

import os
import sys
import json
import time
import zipfile
import shutil
import random
import numpy as np
import torch
from transformers import AutoTokenizer, LlamaForCausalLM
import bert_score

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("================================================================================")
print("CS781 Phase 1: LLaMA-230M Temperature Ablation & Submission Generation")
print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
print("================================================================================")

# Paths
OUTPUT_DIR = "./cs781_phase1_output"
CHECKPOINTS_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
SUBMISSIONS_DIR = os.path.join(OUTPUT_DIR, "submissions")
TOKEN_CACHE_DIR = os.path.join(OUTPUT_DIR, "token_cache")

os.makedirs(SUBMISSIONS_DIR, exist_ok=True)

MODEL_DIR = os.path.join(CHECKPOINTS_DIR, "LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M")
TEST_FILE = os.path.join(OUTPUT_DIR, "test.json")
VAL_PAIRS_FILE = os.path.join(TOKEN_CACHE_DIR, "multisource_val_pairs.json")

if not os.path.isdir(MODEL_DIR):
    raise FileNotFoundError(f"Trained model directory not found at: {MODEL_DIR}")

if not os.path.isfile(TEST_FILE):
    raise FileNotFoundError(f"Test prompts file not found at: {TEST_FILE}")

# Load Tokenizer & Model
print(f"\n[1/4] Loading Tokenizer & Model from: {MODEL_DIR}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.model_max_length = int(1e9)

model = LlamaForCausalLM.from_pretrained(MODEL_DIR)
model.eval()
model.to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"Model loaded successfully. Parameter count: {total_params / 1e6:.2f}M")

# Load Validation Pairs & Test Prompts
print("\n[2/4] Loading Test and Validation Data...")
with open(TEST_FILE, "r", encoding="utf-8") as f:
    test_data = json.load(f)

test_items = list(test_data.items())
test_prompts = [rec["text"] for _, rec in test_items]
test_ids = [str(k) for k, _ in test_items]
print(f"Loaded {len(test_prompts):,} official test prompts.")

val_pairs = []
if os.path.isfile(VAL_PAIRS_FILE):
    with open(VAL_PAIRS_FILE, "r", encoding="utf-8") as f:
        val_pairs = json.load(f)
    print(f"Loaded {len(val_pairs):,} multi-source validation pairs.")
else:
    print("Validation pairs not found; skipping validation metric evaluation.")

# Memory-Safe Generation Function
def generate_batch(prompts, model_gen, tok, dev, temperature=0.7, target_words=128, sub_batch_size=8):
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
                    max_new_tokens=250,
                    min_new_tokens=140,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.90,
                    repetition_penalty=1.15,
                    no_repeat_ngram_size=None,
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

                if total > 50 and (i + sub_batch_size) % 200 < sub_batch_size:
                    print(f"    Generated {min(i + sub_batch_size, total)}/{total} samples...")

    tok.padding_side = orig_side
    return predictions


# Temperature Ablation Configurations
temperatures_to_run = [0.5, 0.9]

for temp in temperatures_to_run:
    tag_suffix = f"temp{str(temp).replace('.', '')}"
    model_tag = f"llama_230m_{tag_suffix}"
    print(f"\n================================================================================")
    print(f"Running Inference with Temperature = {temp} (Tag: {model_tag})")
    print(f"================================================================================")

    val_bert_f1 = None
    val_rouge_f1 = None
    if val_pairs:
        print(f"\n[Validation] Computing metrics on {len(val_pairs)} held-out pairs (T={temp})...")
        v_prompts = [p["prompt"] for p in val_pairs]
        v_refs = [p["continuation"] for p in val_pairs]
        v_preds = generate_batch(v_prompts, model, tokenizer, device, temperature=temp, target_words=128, sub_batch_size=8)

        # BERTScore
        _, _, f = bert_score.score(v_preds, v_refs, lang="en", batch_size=8, verbose=False, device=device)
        val_bert_f1 = float(f.mean().item())

        # ROUGE-L approximation
        rouge_scores = []
        for p, r in zip(v_preds, v_refs):
            pw, rw = p.split(), r.split()
            overlap = len(set(pw) & set(rw))
            rouge_scores.append(2 * overlap / (len(pw) + len(rw)) if (len(pw) + len(rw)) > 0 else 0.0)
        val_rouge_f1 = float(sum(rouge_scores) / len(rouge_scores))

        print(f"  Validation BERTScore F1: {val_bert_f1:.4f}")
        print(f"  Validation ROUGE-L F1:   {val_rouge_f1:.4f}")

    print(f"\n[Test] Generating 128-word continuations for 1,000 official test prompts (T={temp})...")
    t0 = time.time()
    test_preds = generate_batch(test_prompts, model, tokenizer, device, temperature=temp, target_words=128, sub_batch_size=8)
    gen_time = time.time() - t0
    print(f"  Completed test generation in {gen_time:.1f}s ({gen_time / len(test_prompts):.3f}s per sample).")

    # Format predictions
    predictions_dict = {k: {"text": p} for k, p in zip(test_ids, test_preds)}

    # Paths for output files
    pred_json_path = os.path.join(SUBMISSIONS_DIR, f"prediction_{model_tag}.json")
    zip_submission_path = os.path.join(SUBMISSIONS_DIR, f"submission_{model_tag}.zip")
    metrics_path = os.path.join(SUBMISSIONS_DIR, f"metrics_{model_tag}.json")

    # Save prediction JSON
    with open(pred_json_path, "w", encoding="utf-8") as f:
        json.dump(predictions_dict, f, ensure_ascii=False, indent=2)
    print(f"  Saved prediction JSON to: {pred_json_path}")

    # Create submission ZIP
    with zipfile.ZipFile(zip_submission_path, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(pred_json_path, arcname="prediction.json")
    print(f"  Created submission ZIP: {zip_submission_path}")

    # Rigorous Verification of ZIP Archive
    print(f"  Verifying submission ZIP format & constraints...")
    with zipfile.ZipFile(zip_submission_path, "r") as zf:
        namelist = zf.namelist()
        assert namelist == ["prediction.json"], f"ERROR: Invalid files in zip: {namelist}. Must strictly contain only prediction.json"
        
        content = json.loads(zf.read("prediction.json").decode("utf-8"))
        assert len(content) == 1000, f"ERROR: Expected 1,000 items, got {len(content)}"
        
        for k, v in content.items():
            assert "text" in v, f"ERROR: Missing 'text' key in item {k}"
            words = v["text"].split()
            assert len(words) == 128, f"ERROR: Item {k} has {len(words)} words, expected exactly 128"

    print(f"  VERIFICATION PASSED: exactly 1,000 predictions, each with exactly 128 words, formatted for CodaBench.")

    # Save metrics JSON
    metrics_data = {
        "model": "LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M",
        "total_training_tokens": "230M (200M initial + 30M multi-source)",
        "temperature": temp,
        "top_p": 0.90,
        "repetition_penalty": 1.15,
        "target_words": 128,
        "generation_time_seconds": round(gen_time, 2),
        "val_bertscore_f1": val_bert_f1,
        "val_rouge_f1": val_rouge_f1,
        "prediction_file": pred_json_path,
        "submission_zip": zip_submission_path,
        "zip_size_bytes": os.path.getsize(zip_submission_path)
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2)
    print(f"  Saved metrics to: {metrics_path}")

print("\n================================================================================")
print("ALL TEMPERATURE SUBMISSIONS GENERATED AND VERIFIED SUCCESSFULLY!")
print("================================================================================")

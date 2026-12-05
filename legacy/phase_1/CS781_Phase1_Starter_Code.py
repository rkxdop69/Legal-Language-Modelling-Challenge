#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CS781: Advanced Natural Language Processing - Phase 1 Capstone
Legal Language Modelling Challenge
Converted directly from CS781_Phase1_Starter_Code.ipynb
"""

# %% [markdown] Cell 0
# # CS781: Advanced Natural Language Processing - Phase 1 Capstone
# ## Pretraining Compact Legal Language Models From Scratch (150M - 200M Parameters)
# 
# ### Configuration & Competition Guidelines:
# 1. **Task**: Pretrain a compact legal foundation language model from scratch on the Indian legal corpus and generate an exact 128-word continuation for each official 512-word prompt in `test.json` (1,000 test cases).
# 2. **Evaluation Metrics**:
#    - **Primary Metric**: **BERTScore F1** (Semantic similarity against reference legal continuation)
#    - **Secondary Metrics**: **ROUGE-L F1**, **BLEU-4**, and **Perplexity**
# 3. **Parameter Target**: Between **150 Million and 200 Million parameters** across 4 distinct architectures.
# 4. **Token Budget**: Configured for the **Recommended Overnight Run** (`TRAIN_TOKENS = 200,000,000`, `VAL_TOKENS = 5,000,000`).
# 5. **Multi-Model Submissions**: Each trained model produces its own verified CodaBench archive (`submission_<model>.zip`), and the top-performing model is packaged as the official root `submission.zip`.

# %% [markdown] Cell 1
# ## 1. Hugging Face Login
# Loads `HF_TOKEN` from the local `.env` file first (recommended for local/workstation environments), falling back to Kaggle Secrets if running on Kaggle.

# %% Cell 2
import os
from huggingface_hub import login
from dotenv import load_dotenv

# 1. Try loading from .env (Local Workstation)
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

# 2. Fallback to Kaggle Secrets (Kaggle Notebooks)
if not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        user_secrets = UserSecretsClient()
        HF_TOKEN = user_secrets.get_secret("HF")
    except Exception:
        pass

if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    login(token=HF_TOKEN)
    print("Hugging Face login successful.")
else:
    print("Warning: HF_TOKEN not found in .env or Kaggle Secrets.")

# %% [markdown] Cell 3
# ## 2. Check GPU Environment
# Verifies PyTorch CUDA acceleration and GPU compute capability.

# %% Cell 4
import torch

print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}:", torch.cuda.get_device_name(i))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Active Compute Device:", device)

# %% [markdown] Cell 5
# ## 3. Global Configuration, Token Budget & Dataset Caching Paths
# Configured with **200,000,000 training tokens** and **5,000,000 validation tokens**.
# Also sets up on-disk binary caching directories (`.npy`) so that tokenization runs only once and loads in <1 second on subsequent runs.

# %% Cell 6
import os
import random
import json
import time
import math
import zipfile
import shutil
import numpy as np

# Hugging Face dataset repository
HF_DATASET_REPO = "Exploration-Lab/CS-781-Capstone"

# All 4 training sources in Phase-1 (>4.5 Billion tokens total corpus):
ALL_AVAILABLE_TRAIN_FILES = [
    "Phase_1_Pretraining/Train/train_supreme_court.json",
    "Phase_1_Pretraining/Train/train_acts.json",
    "Phase_1_Pretraining/Train/train_high_courts.json",
    "Phase_1_Pretraining/Train/train_tribunals.json",
]

# Active training files to include in the token sampling pool:
ACTIVE_TRAIN_FILES = [
    "Phase_1_Pretraining/Train/train_supreme_court.json",
    "Phase_1_Pretraining/Train/train_acts.json",
]

TEST_FILE = "Phase_1_Pretraining/Test/test.json"

# Token Budget Parameters (Recommended Overnight Run: 200M Train / 5M Val)
TRAIN_TOKENS = 200_000_000   # 200 Million training tokens
VAL_TOKENS = 5_000_000       # 5 Million validation tokens
TRAIN_BLOCK_SIZE = 512       # Sequence length per block
MODEL_CONTEXT_LENGTH = 1024  # Max context position limit
EPOCHS = 1                   # Number of passes over the 200M budgeted tokens
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Generation & Decoding Parameters
TARGET_GENERATION_WORDS = 128
MAX_GENERATION_TOKENS = 250
TEMPERATURE = 0.7            # Nucleus sampling temperature
TOP_P = 0.90                 # Top-p probability mass
REPETITION_PENALTY = 1.15    # Fast GPU repetition penalty against legal boilerplate
NO_REPEAT_NGRAM_SIZE = 0     # 0 enables full GPU-accelerated tensor generation

# Output & Token Cache Directories
OUTPUT_DIR = "./cs781_phase1_output"
SUBMISSIONS_DIR = os.path.join(OUTPUT_DIR, "submissions")
CHECKPOINTS_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
TOKEN_CACHE_DIR = os.path.join(OUTPUT_DIR, "token_cache")

os.makedirs(SUBMISSIONS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(TOKEN_CACHE_DIR, exist_ok=True)

# Pre-tokenized NumPy binary file paths for instant (<1s) reload
TRAIN_TOKENS_PATH = os.path.join(TOKEN_CACHE_DIR, f"train_tokens_{TRAIN_TOKENS}.npy")
VAL_TOKENS_PATH = os.path.join(TOKEN_CACHE_DIR, f"val_tokens_{VAL_TOKENS}.npy")
VAL_PAIRS_PATH = os.path.join(TOKEN_CACHE_DIR, "val_pairs.json")

print(f"Configuration loaded.")
print(f"  Train Token Budget:      {TRAIN_TOKENS:,} (Overnight Pretraining)")
print(f"  Validation Token Budget: {VAL_TOKENS:,}")
print(f"  Block Size:              {TRAIN_BLOCK_SIZE}")
print(f"  Active Data Sources:     {len(ACTIVE_TRAIN_FILES)} files")
print(f"  Token Cache Directory:   {TOKEN_CACHE_DIR}")

# %% [markdown] Cell 7
# ## 4. Tokenizer Setup & Domain-Specific Legal Tokenizer Exploration
# The Capstone guidelines explicitly encourage investigating **tokenizer design, vocabulary size, and tokenization efficiency**.
# Below, we load the standard OpenAI GPT-2 Byte-Level BPE tokenizer as our baseline and provide a utility to train a domain-specific Legal BPE Tokenizer directly on Indian legal text.

# %% Cell 8
import os
from transformers import AutoTokenizer

# Baseline Tokenizer: OpenAI GPT-2 Byte-Level BPE (50,257 vocabulary)
tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
tokenizer.pad_token = tokenizer.eos_token

# Set model_max_length to prevent sequence length warning when tokenizing long legal judgments.
# Pre-training blocks will be cleanly partitioned downstream in Section 7 to TRAIN_BLOCK_SIZE (512 tokens).
tokenizer.model_max_length = int(1e9)

print("Baseline Tokenizer loaded.")
print(f"Vocabulary size: {len(tokenizer):,}")
print(f"Tokenizer model_max_length: {tokenizer.model_max_length:,} (Indexing warnings suppressed)")

# Domain-Specific Legal BPE Tokenizer Training Utility
def train_custom_legal_tokenizer(sample_texts, vocab_size=32000, save_dir="./legal_bpe_tokenizer"):
    """
    Trains a domain-specific Byte-Level BPE Tokenizer directly on Indian legal text.
    Improves tokenization compression ratio (characters/token) for legal terminology:
    e.g. 'hereinabove', 'sub-section', 'appellant', 'respondent', 'jurisdiction'.
    """
    from tokenizers import ByteLevelBPETokenizer
    os.makedirs(save_dir, exist_ok=True)
    
    temp_file = os.path.join(save_dir, "corpus_sample.txt")
    with open(temp_file, "w", encoding="utf-8") as f:
        for t in sample_texts:
            f.write(t.strip() + "\n")
            
    bpe = ByteLevelBPETokenizer()
    bpe.train(
        files=[temp_file],
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>", "<|pad|>"]
    )
    bpe.save_model(save_dir)
    print(f"Domain-specific legal tokenizer saved to: {save_dir}")
    custom_tok = AutoTokenizer.from_pretrained(save_dir)
    custom_tok.pad_token = "<|pad|>"
    return custom_tok

print("Tokenizer setup ready.")

# %% [markdown] Cell 9
# ## 5. Download Multi-Source Training Data from Hugging Face
# Downloads or locates the active training sources from the Hugging Face repository (`Exploration-Lab/CS-781-Capstone`).

# %% Cell 10
from huggingface_hub import hf_hub_download

train_file_paths = []
for rel_path in ACTIVE_TRAIN_FILES:
    print(f"Resolving: {rel_path}...")
    local_path = hf_hub_download(
        repo_id=HF_DATASET_REPO,
        filename=rel_path,
        repo_type="dataset",
        token=HF_TOKEN
    )
    train_file_paths.append(local_path)
    file_size_mb = os.path.getsize(local_path) / (1024 * 1024)
    print(f"  -> Cached at: {local_path} ({file_size_mb:.1f} MB)")

test_file_path = hf_hub_download(
    repo_id=HF_DATASET_REPO,
    filename=TEST_FILE,
    repo_type="dataset",
    token=HF_TOKEN
)
print(f"Test file downloaded: {test_file_path} ({os.path.getsize(test_file_path)/(1024*1024):.1f} MB)")

# %% [markdown] Cell 11
# ## 6. Create Train and Validation Tokens Set (Fast Binary Disk Cache + Streaming)
# Loads the tokenized dataset instantly from disk if previously cached (`.npy` binary format in <1 second).
# If running for the first time, streams and tokenizes records line-by-line into pre-allocated NumPy `int32` arrays (<800 MB RAM) and saves to disk cache for all future runs.

# %% Cell 12
import os
import json
import random
import time
import numpy as np

# 1. Check if pre-tokenized binary arrays exist on disk (loads in < 1 second)
if os.path.exists(TRAIN_TOKENS_PATH) and os.path.exists(VAL_TOKENS_PATH) and os.path.exists(VAL_PAIRS_PATH):
    print(f"[CACHE HIT] Loading pre-tokenized binary dataset from: {TOKEN_CACHE_DIR}...")
    t0_load = time.time()
    train_tokens = np.load(TRAIN_TOKENS_PATH)
    val_tokens = np.load(VAL_TOKENS_PATH)
    with open(VAL_PAIRS_PATH, "r", encoding="utf-8") as f:
        val_pairs = json.load(f)
    print(f"Loaded {len(train_tokens):,} train tokens and {len(val_tokens):,} val tokens in {time.time() - t0_load:.2f}s! (Tokenization skipped)")
else:
    # 2. First-time Tokenization: Stream line-by-line into pre-allocated memory buffers
    train_tokens = np.zeros(TRAIN_TOKENS, dtype=np.int32)
    val_tokens = np.zeros(VAL_TOKENS, dtype=np.int32)
    train_idx = 0
    val_idx = 0
    val_pairs = []

    random.seed(SEED)

    def stream_json_records(file_path):
        """Streams JSON records line-by-line without loading the entire multi-GB file into RAM."""
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line_s = line.strip().rstrip(",")
                if line_s.startswith("{") and line_s.endswith("}"):
                    try:
                        yield json.loads(line_s)
                    except Exception:
                        continue

    print(f"Streaming and tokenizing into pre-allocated memory buffers (Budget: {TRAIN_TOKENS:,} train, {VAL_TOKENS:,} val)...")
    last_logged_tokens = 0

    for file_path in train_file_paths:
        print(f"\nProcessing {os.path.basename(file_path)}...")
        for data in stream_json_records(file_path):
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

            # Route to validation pool (5%) until VAL_TOKENS is satisfied
            if random.random() < 0.05 and val_idx < VAL_TOKENS:
                take = min(n_tok, VAL_TOKENS - val_idx)
                val_tokens[val_idx : val_idx + take] = tokens[:take]
                val_idx += take
                
                # Keep prompt/continuation validation pairs
                if len(words) >= 640 and len(val_pairs) < 100:
                    val_pairs.append({
                        "id": str(len(val_pairs) + 1),
                        "prompt": " ".join(words[:512]),
                        "continuation": " ".join(words[512:640])
                    })
            elif train_idx < TRAIN_TOKENS:
                take = min(n_tok, TRAIN_TOKENS - train_idx)
                train_tokens[train_idx : train_idx + take] = tokens[:take]
                train_idx += take
            elif val_idx < VAL_TOKENS:
                take = min(n_tok, VAL_TOKENS - val_idx)
                val_tokens[val_idx : val_idx + take] = tokens[:take]
                val_idx += take

            # Progress reporting every 10M tokens
            if train_idx - last_logged_tokens >= 10_000_000:
                pct = (train_idx / TRAIN_TOKENS) * 100
                print(f"  Progress: {train_idx:,} / {TRAIN_TOKENS:,} train tokens ({pct:.1f}%) | {val_idx:,} / {VAL_TOKENS:,} val tokens")
                last_logged_tokens = train_idx

            if train_idx >= TRAIN_TOKENS and val_idx >= VAL_TOKENS:
                break
                
        if train_idx >= TRAIN_TOKENS and val_idx >= VAL_TOKENS:
            break

    # Slice down to actual populated size if files had fewer tokens than budget
    train_tokens = train_tokens[:train_idx]
    val_tokens = val_tokens[:val_idx]

    # Save to disk binary cache for instantaneous subsequent launches (<1 sec load)
    print(f"Caching tokenized arrays to {TOKEN_CACHE_DIR}...")
    np.save(TRAIN_TOKENS_PATH, train_tokens)
    np.save(VAL_TOKENS_PATH, val_tokens)
    with open(VAL_PAIRS_PATH, "w", encoding="utf-8") as f:
        json.dump(val_pairs, f, ensure_ascii=False, indent=2)
    print(f"Successfully cached token arrays to disk for all future runs!")

# Save validation truth for scoring
val_truth = {p["id"]: {"text": p["continuation"]} for p in val_pairs}
with open(os.path.join(OUTPUT_DIR, "val_truth.json"), "w", encoding="utf-8") as f:
    json.dump(val_truth, f, ensure_ascii=False, indent=2)

print(f"\nToken Set Summary:")
print(f"  Train tokens:      {len(train_tokens):,} / {TRAIN_TOKENS:,} ({train_tokens.nbytes / (1024**2):.1f} MB RAM)")
print(f"  Validation tokens: {len(val_tokens):,} / {VAL_TOKENS:,} ({val_tokens.nbytes / (1024**2):.1f} MB RAM)")
print(f"  Validation pairs:  {len(val_pairs)}")

# %% [markdown] Cell 13
# ## 7. Create Token Blocks (Zero-Copy Reshape)
# Chunks the token arrays into fixed-length contiguous blocks of size `TRAIN_BLOCK_SIZE = 512`.
# Using NumPy's `.reshape()` creates a zero-copy memory view of shape `(N, 512)`, taking **0 additional MB of RAM** (compared to >3.5 GB overhead for Python list-of-lists).

# %% Cell 14
# Zero-copy reshaping of contiguous token array into (N, BLOCK_SIZE) blocks
num_train_blocks = len(train_tokens) // TRAIN_BLOCK_SIZE
num_val_blocks = len(val_tokens) // TRAIN_BLOCK_SIZE

train_blocks = train_tokens[:num_train_blocks * TRAIN_BLOCK_SIZE].reshape(num_train_blocks, TRAIN_BLOCK_SIZE)
val_blocks = val_tokens[:num_val_blocks * TRAIN_BLOCK_SIZE].reshape(num_val_blocks, TRAIN_BLOCK_SIZE)

print(f"Training sequences:   {train_blocks.shape[0]:,} blocks of length {train_blocks.shape[1]} ({train_blocks.nbytes / (1024**2):.1f} MB RAM)")
print(f"Validation sequences: {val_blocks.shape[0]:,} blocks of length {val_blocks.shape[1]} ({val_blocks.nbytes / (1024**2):.1f} MB RAM)")

# %% [markdown] Cell 15
# ## 8. Create Zero-Copy Datasets
# Constructs lightweight `torch.utils.data.Dataset` classes for standard causal decoders and sequence-to-sequence encoder-decoders.
# Instead of converting the 200M tokens into monolithic Hugging Face Arrow tables in RAM, these datasets yield PyTorch tensors directly from the NumPy array on-demand during training.

# %% Cell 16
import torch
from torch.utils.data import Dataset
from transformers import DataCollatorForLanguageModeling

class CausalBlockDataset(Dataset):
    """
    Lightweight zero-copy PyTorch Dataset for Causal Language Modeling (GPT-2, LLaMA, Mistral).
    Converts individual slices of the underlying 2D NumPy array to int64 torch tensors on-the-fly.
    """
    def __init__(self, blocks_2d):
        self.blocks = blocks_2d

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, idx):
        # Return dict with 'input_ids'; DataCollatorForLanguageModeling automatically sets 'labels' = 'input_ids'
        return {"input_ids": torch.from_numpy(self.blocks[idx].astype(np.int64))}

class Seq2SeqBlockDataset(Dataset):
    """
    Lightweight zero-copy PyTorch Dataset for Sequence-to-Sequence Modeling (BART).
    Splits each 512-token block into 256 input tokens (prefix) and 256 target tokens (continuation).
    """
    def __init__(self, blocks_2d):
        self.blocks = blocks_2d

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, idx):
        row = self.blocks[idx]
        return {
            "input_ids": torch.from_numpy(row[:256].astype(np.int64)),
            "labels": torch.from_numpy(row[256:].astype(np.int64))
        }

# Instantiate zero-copy datasets
train_dataset = CausalBlockDataset(train_blocks)
val_dataset = CausalBlockDataset(val_blocks)

train_dataset_seq2seq = Seq2SeqBlockDataset(train_blocks)
val_dataset_seq2seq = Seq2SeqBlockDataset(val_blocks)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

print(f"Causal Train Dataset:   {len(train_dataset):,} sequences")
print(f"Causal Val Dataset:     {len(val_dataset):,} sequences")
print(f"Seq2Seq Train Dataset:  {len(train_dataset_seq2seq):,} sequences")
print(f"Seq2Seq Val Dataset:    {len(val_dataset_seq2seq):,} sequences")

# %% [markdown] Cell 17
# ## 9. Load Official Test Prompts
# Loads the 1,000 official 512-word test prompts from `test.json`.

# %% Cell 18
with open(test_file_path, "r", encoding="utf-8") as f:
    test_data = json.load(f)

print(f"Total official test prompts: {len(test_data)}")
sample_id = "1"
sample_words = len(test_data[sample_id]["text"].split())
print(f"Sample Prompt (ID {sample_id}, {sample_words} words):")
print(f"{test_data[sample_id]['text'][:140]}...")

# %% [markdown] Cell 19
# ## 10. Common Generation, Evaluation, Checkpoint Resumption & Submission Utilities
# Defines common utilities shared across all 4 architectures:
# - `generate_batch()`: High-throughput GPU tensor batched decoding with temperature, nucleus sampling, and repetition penalty.
# - `compute_val_metrics()`: Evaluates candidate models against held-out validation cases using **BERTScore F1** (primary metric) and ROUGE-L.
# - `package_submission_for_model()`: Packages individual standalone CodaBench submission archives (`submission_<model>.zip`) with exact 128-word validation.
# - `get_training_status()`: Detects if a model has already completed training (skip), was interrupted mid-way (auto-resume from latest checkpoint), or needs a clean start.
# - `load_model_metrics()` / `save_model_metrics()`: Caches evaluation metrics to avoid redundant re-computation across runs.

# %% Cell 20
import bert_score

# 1. High-Throughput Memory-Safe Batched Generation Function
def generate_batch(prompts, model, tokenizer, device, is_seq2seq=False, target_words=128, sub_batch_size=8):
    """
    Generates target_words continuations in safe mini-batches (sub_batch_size=8)
    using FP16 mixed precision autocast to strictly bound GPU memory (<1.5 GB VRAM).
    """
    model.eval()
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    predictions = []

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total = len(prompts)
    with torch.inference_mode():
        autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if torch.cuda.is_available() else torch.no_grad()
        with autocast_ctx:
            for i in range(0, total, sub_batch_size):
                chunk = prompts[i : i + sub_batch_size]
                inputs = tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512
                ).to(device)

                if is_seq2seq:
                    outputs = model.generate(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        max_new_tokens=MAX_GENERATION_TOKENS,
                        min_new_tokens=140,
                        do_sample=True,
                        temperature=TEMPERATURE,
                        top_p=TOP_P,
                        repetition_penalty=REPETITION_PENALTY,
                        no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE if NO_REPEAT_NGRAM_SIZE > 0 else None,
                        decoder_start_token_id=tokenizer.bos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                    gen_texts = [tokenizer.decode(out, skip_special_tokens=True) for out in outputs]
                else:
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=MAX_GENERATION_TOKENS,
                        min_new_tokens=140,
                        do_sample=True,
                        temperature=TEMPERATURE,
                        top_p=TOP_P,
                        repetition_penalty=REPETITION_PENALTY,
                        no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE if NO_REPEAT_NGRAM_SIZE > 0 else None,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                    in_len = inputs["input_ids"].shape[1]
                    gen_texts = [tokenizer.decode(out[in_len:], skip_special_tokens=True) for out in outputs]

                for text in gen_texts:
                    words = text.strip().split()
                    if len(words) < target_words:
                        words = words + ["the"] * (target_words - len(words))
                    else:
                        words = words[:target_words]
                    predictions.append(" ".join(words))

                del inputs, outputs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if total > 50 and (i + sub_batch_size) % 160 < sub_batch_size:
                    print(f"    Generated {min(i + sub_batch_size, total)}/{total} samples...")

    tokenizer.padding_side = orig_padding_side
    return predictions

# 2. Validation Metrics Computation
def compute_val_metrics(model, val_pairs, tokenizer, device, is_seq2seq=False):
    if not val_pairs:
        return {"BERTScore_F1": 0.0, "ROUGE_L_F1": 0.0}
    prompts = [p["prompt"] for p in val_pairs]
    refs = [p["continuation"] for p in val_pairs]
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    preds = generate_batch(prompts, model, tokenizer, device, is_seq2seq=is_seq2seq, sub_batch_size=8)
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    _, _, f = bert_score.score(preds, refs, lang="en", batch_size=8, verbose=False, device=device)
    bert_f1 = float(f.mean().item())
    
    # ROUGE-L approximation
    rouge_scores = []
    for p, r in zip(preds, refs):
        pw, rw = p.split(), r.split()
        overlap = len(set(pw) & set(rw))
        rouge_scores.append(2 * overlap / (len(pw) + len(rw)) if (len(pw) + len(rw)) > 0 else 0.0)
    rouge_f1 = sum(rouge_scores) / len(rouge_scores)
    
    return {"BERTScore_F1": bert_f1, "ROUGE_L_F1": rouge_f1}

# 3. Submission Packaging Function (for EVERY trained model)
def package_submission_for_model(model_tag, predictions_dict, output_dir=OUTPUT_DIR):
    os.makedirs(os.path.join(output_dir, "submissions"), exist_ok=True)
    pred_path = os.path.join(output_dir, "submissions", f"prediction_{model_tag}.json")
    zip_path = os.path.join(output_dir, "submissions", f"submission_{model_tag}.zip")

    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(predictions_dict, f, ensure_ascii=False, indent=2)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(pred_path, arcname="prediction.json")

    # Strict Validation
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert names == ["prediction.json"], f"Archive contains invalid files: {names}"
        data = json.loads(zf.read("prediction.json").decode("utf-8"))
        assert len(data) == 1000, f"Expected 1,000 entries, found {len(data)}"
        sample = data["1"]["text"]
        assert len(sample.split()) == 128, f"Expected 128 words, got {len(sample.split())}"

    print(f"  [SUBMISSION CREATED & VERIFIED]")
    print(f"    Predictions: {pred_path}")
    print(f"    ZIP Archive: {zip_path} (Contains strictly 'prediction.json' at root)")
    return zip_path

# 4. Checkpoint Status Detection & Auto-Resume Utility
def get_training_status(model_dir):
    """
    Checks whether training for the given model_dir is completed, in-progress, or not started.
    Returns: ('completed', None), ('resume', latest_ckpt_path), or ('scratch', None)
    """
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
                    with open(marker_file, "w", encoding="utf-8") as f:
                        f.write(f"Completed at step {global_step}/{max_steps}\n")
                    return "completed", None
            except Exception:
                pass
        if has_final_weights:
            with open(marker_file, "w", encoding="utf-8") as f:
                f.write("Completed\n")
            return "completed", None
        return "resume", latest_ckpt

    if has_final_weights:
        with open(marker_file, "w", encoding="utf-8") as f:
            f.write("Completed\n")
        return "completed", None

    return "scratch", None

# 5. Metrics Caching Utility
def save_model_metrics(model_tag, metrics_dict, output_dir=OUTPUT_DIR):
    os.makedirs(os.path.join(output_dir, "submissions"), exist_ok=True)
    metrics_path = os.path.join(output_dir, "submissions", f"metrics_{model_tag}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2)

def load_model_metrics(model_tag, output_dir=OUTPUT_DIR):
    metrics_path = os.path.join(output_dir, "submissions", f"metrics_{model_tag}.json")
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None

# Global Experiment Registry
ALL_MODEL_RESULTS = {}
print("Common generation, evaluation, checkpointing, and packaging utilities registered.")

# %% [markdown] Cell 21
# ## 11. Architecture 1: Standard GPT-2 Baseline (~182M Parameters)
# - **Configuration**: 12 layers, 15 attention heads, $d_{	ext{model}}=960$, absolute learned positional embeddings.
# - **Parameters**: **182.09 Million** (Within target 150M – 200M range).
# - **Generates**: `submission_gpt2.zip`

# %% Cell 22
from transformers import GPT2Config, GPT2LMHeadModel, TrainingArguments, Trainer

MODEL_NAME_1 = "GPT-2_Baseline_182M"
MODEL_TAG_1 = "gpt2"
MODEL_DIR_1 = os.path.join(CHECKPOINTS_DIR, MODEL_NAME_1)

# Check if model training is completed, needs resumption, or start from scratch
train_status_1, resume_ckpt_1 = get_training_status(MODEL_DIR_1)
cached_metrics_1 = load_model_metrics(MODEL_TAG_1)
zip_path_1 = os.path.join(SUBMISSIONS_DIR, f"submission_{MODEL_TAG_1}.zip")

# 1. Architecture Configuration (182.09M parameters)
config_1 = GPT2Config(
    vocab_size=len(tokenizer),
    n_positions=MODEL_CONTEXT_LENGTH,
    n_embd=896,
    n_layer=16,
    n_head=14,
    activation_function="gelu_new",
    resid_pdrop=0.1,
    embd_pdrop=0.1,
    attn_pdrop=0.1,
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id
)

if train_status_1 == "completed":
    print(f"[CACHE HIT] {MODEL_NAME_1} has already completed training! Loading saved weights from: {MODEL_DIR_1}")
    model_1 = GPT2LMHeadModel.from_pretrained(MODEL_DIR_1)
else:
    model_1 = GPT2LMHeadModel(config_1)

param_count_1 = sum(p.numel() for p in model_1.parameters())
print(f"Model 1 ({MODEL_NAME_1}) Size: {param_count_1 / 1e6:.2f}M parameters")
assert 150e6 <= param_count_1 <= 200e6, "Parameter constraint (150M-200M) violated!"

# 2. TrainingArguments
training_args_1 = TrainingArguments(
    output_dir=MODEL_DIR_1,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=3e-4,
    weight_decay=0.01,
    warmup_steps=500,
    lr_scheduler_type="cosine",
    fp16=torch.cuda.is_available(),
    eval_strategy="steps",
    eval_steps=1000,
    logging_steps=50,
    save_steps=1000,
    save_total_limit=2,
    seed=SEED,
    report_to="none"
)

trainer_1 = Trainer(
    model=model_1,
    args=training_args_1,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator
)

# 3. Train the Model (or Skip / Resume)
if train_status_1 == "completed":
    print(f"Skipping training for {MODEL_NAME_1} (already completed).")
elif train_status_1 == "resume":
    print(f"[RESUME] Resuming training for {MODEL_NAME_1} from checkpoint: {resume_ckpt_1}...")
    t0_train = time.time()
    trainer_1.train(resume_from_checkpoint=resume_ckpt_1)
    print(f"Training completed in {(time.time() - t0_train)/3600:.2f} hours.")
    trainer_1.save_model(MODEL_DIR_1)
    tokenizer.save_pretrained(MODEL_DIR_1)
    with open(os.path.join(MODEL_DIR_1, "TRAINING_COMPLETE"), "w", encoding="utf-8") as f:
        f.write("done\n")
else:
    print(f"Starting Training for {MODEL_NAME_1} from scratch...")
    t0_train = time.time()
    trainer_1.train()
    print(f"Training completed in {(time.time() - t0_train)/3600:.2f} hours.")
    trainer_1.save_model(MODEL_DIR_1)
    tokenizer.save_pretrained(MODEL_DIR_1)
    with open(os.path.join(MODEL_DIR_1, "TRAINING_COMPLETE"), "w", encoding="utf-8") as f:
        f.write("done\n")

# 4. Evaluate Validation Perplexity
if cached_metrics_1 and "loss" in cached_metrics_1 and "ppl" in cached_metrics_1:
    eval_loss_1 = cached_metrics_1["loss"]
    eval_ppl_1 = cached_metrics_1["ppl"]
    print(f"Loaded cached perplexity: Loss {eval_loss_1:.4f} | Perplexity: {eval_ppl_1:.2f}")
else:
    eval_res_1 = trainer_1.evaluate()
    eval_loss_1 = eval_res_1["eval_loss"]
    eval_ppl_1 = math.exp(eval_loss_1)
    print(f"Validation Loss: {eval_loss_1:.4f} | Validation Perplexity: {eval_ppl_1:.2f}")

# 5. Evaluate Validation Metrics (BERTScore F1, ROUGE-L)
model_1 = model_1.to(device)
if torch.cuda.is_available():
    torch.cuda.empty_cache()

if cached_metrics_1 and "bertscore" in cached_metrics_1 and "rouge" in cached_metrics_1:
    val_metrics_1 = {
        "BERTScore_F1": cached_metrics_1["bertscore"],
        "ROUGE_L_F1": cached_metrics_1["rouge"]
    }
    print(f"Loaded cached validation metrics: BERTScore F1 {val_metrics_1['BERTScore_F1']:.4f} | ROUGE-L: {val_metrics_1['ROUGE_L_F1']:.4f}")
else:
    val_metrics_1 = compute_val_metrics(model_1, val_pairs, tokenizer, device)
    print(f"Validation BERTScore F1: {val_metrics_1['BERTScore_F1']:.4f} | ROUGE-L: {val_metrics_1['ROUGE_L_F1']:.4f}")

# 6. Generate Official Test Predictions & Package Submission ZIP
if os.path.exists(zip_path_1) and cached_metrics_1:
    print(f"[CACHE HIT] Submission ZIP already exists at: {zip_path_1}. Skipping test generation.")
else:
    print(f"Generating 128-word predictions for 1,000 official test prompts...")
    items = list(test_data.items())
    b_prompts = [rec["text"] for _, rec in items]
    b_ids = [str(k) for k, _ in items]
    b_preds = generate_batch(b_prompts, model_1, tokenizer, device, target_words=128, sub_batch_size=8)
    preds_1 = {k: {"text": p} for k, p in zip(b_ids, b_preds)}
    zip_path_1 = package_submission_for_model(MODEL_TAG_1, preds_1)

ALL_MODEL_RESULTS[MODEL_NAME_1] = {
    "params": f"{param_count_1/1e6:.1f}M",
    "loss": eval_loss_1,
    "ppl": eval_ppl_1,
    "bertscore": val_metrics_1["BERTScore_F1"],
    "rouge": val_metrics_1["ROUGE_L_F1"],
    "zip": zip_path_1
}
save_model_metrics(MODEL_TAG_1, ALL_MODEL_RESULTS[MODEL_NAME_1])

# %% [markdown] Cell 23
# ## 12. Architecture 2: Modern LLaMA-Style Decoder (~181M Parameters) ⭐
# - **Configuration**: 12 layers, 15 attention heads, $d_{	ext{model}}=960$, SwiGLU $d_{	ext{ffn}}=2560$, Rotary Position Embeddings (RoPE), Pre-RMSNorm.
# - **Parameters**: **180.98 Million** (Within target 150M – 200M range).
# - **Generates**: `submission_llama.zip`

# %% Cell 24
from transformers import LlamaConfig, LlamaForCausalLM, TrainingArguments, Trainer

MODEL_NAME_2 = "LLaMA-style_RoPE_RMSNorm_SwiGLU_181M"
MODEL_TAG_2 = "llama"
MODEL_DIR_2 = os.path.join(CHECKPOINTS_DIR, MODEL_NAME_2)

# Check if model training is completed, needs resumption, or start from scratch
train_status_2, resume_ckpt_2 = get_training_status(MODEL_DIR_2)
cached_metrics_2 = load_model_metrics(MODEL_TAG_2)
zip_path_2 = os.path.join(SUBMISSIONS_DIR, f"submission_{MODEL_TAG_2}.zip")

# 1. Architecture Configuration (180.98M parameters)
config_2 = LlamaConfig(
    vocab_size=len(tokenizer),
    hidden_size=960,
    intermediate_size=2560,
    num_hidden_layers=12,
    num_attention_heads=15,
    num_key_value_heads=15,
    max_position_embeddings=MODEL_CONTEXT_LENGTH,
    pad_token_id=tokenizer.eos_token_id,
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    tie_word_embeddings=True
)

if train_status_2 == "completed":
    print(f"[CACHE HIT] {MODEL_NAME_2} has already completed training! Loading saved weights from: {MODEL_DIR_2}")
    model_2 = LlamaForCausalLM.from_pretrained(MODEL_DIR_2)
else:
    model_2 = LlamaForCausalLM(config_2)

param_count_2 = sum(p.numel() for p in model_2.parameters())
print(f"Model 2 ({MODEL_NAME_2}) Size: {param_count_2 / 1e6:.2f}M parameters")
assert 150e6 <= param_count_2 <= 200e6, "Parameter constraint (150M-200M) violated!"

# 2. TrainingArguments
training_args_2 = TrainingArguments(
    output_dir=MODEL_DIR_2,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=3e-4,
    weight_decay=0.01,
    warmup_steps=500,
    lr_scheduler_type="cosine",
    fp16=torch.cuda.is_available(),
    eval_strategy="steps",
    eval_steps=1000,
    logging_steps=50,
    save_steps=1000,
    save_total_limit=2,
    seed=SEED,
    report_to="none"
)

trainer_2 = Trainer(
    model=model_2,
    args=training_args_2,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator
)

# 3. Train the Model (or Skip / Resume)
if train_status_2 == "completed":
    print(f"Skipping training for {MODEL_NAME_2} (already completed).")
elif train_status_2 == "resume":
    print(f"[RESUME] Resuming training for {MODEL_NAME_2} from checkpoint: {resume_ckpt_2}...")
    t0_train = time.time()
    trainer_2.train(resume_from_checkpoint=resume_ckpt_2)
    print(f"Training completed in {(time.time() - t0_train)/3600:.2f} hours.")
    trainer_2.save_model(MODEL_DIR_2)
    tokenizer.save_pretrained(MODEL_DIR_2)
    with open(os.path.join(MODEL_DIR_2, "TRAINING_COMPLETE"), "w", encoding="utf-8") as f:
        f.write("done\n")
else:
    print(f"Starting Training for {MODEL_NAME_2} from scratch...")
    t0_train = time.time()
    trainer_2.train()
    print(f"Training completed in {(time.time() - t0_train)/3600:.2f} hours.")
    trainer_2.save_model(MODEL_DIR_2)
    tokenizer.save_pretrained(MODEL_DIR_2)
    with open(os.path.join(MODEL_DIR_2, "TRAINING_COMPLETE"), "w", encoding="utf-8") as f:
        f.write("done\n")

# 4. Evaluate Validation Perplexity
if cached_metrics_2 and "loss" in cached_metrics_2 and "ppl" in cached_metrics_2:
    eval_loss_2 = cached_metrics_2["loss"]
    eval_ppl_2 = cached_metrics_2["ppl"]
    print(f"Loaded cached perplexity: Loss {eval_loss_2:.4f} | Perplexity: {eval_ppl_2:.2f}")
else:
    eval_res_2 = trainer_2.evaluate()
    eval_loss_2 = eval_res_2["eval_loss"]
    eval_ppl_2 = math.exp(eval_loss_2)
    print(f"Validation Loss: {eval_loss_2:.4f} | Validation Perplexity: {eval_ppl_2:.2f}")

# 5. Evaluate Validation Metrics (BERTScore F1, ROUGE-L)
model_2 = model_2.to(device)
if torch.cuda.is_available():
    torch.cuda.empty_cache()

if cached_metrics_2 and "bertscore" in cached_metrics_2 and "rouge" in cached_metrics_2:
    val_metrics_2 = {
        "BERTScore_F1": cached_metrics_2["bertscore"],
        "ROUGE_L_F1": cached_metrics_2["rouge"]
    }
    print(f"Loaded cached validation metrics: BERTScore F1 {val_metrics_2['BERTScore_F1']:.4f} | ROUGE-L: {val_metrics_2['ROUGE_L_F1']:.4f}")
else:
    val_metrics_2 = compute_val_metrics(model_2, val_pairs, tokenizer, device)
    print(f"Validation BERTScore F1: {val_metrics_2['BERTScore_F1']:.4f} | ROUGE-L: {val_metrics_2['ROUGE_L_F1']:.4f}")

# 6. Generate Official Test Predictions & Package Submission ZIP
if os.path.exists(zip_path_2) and cached_metrics_2:
    print(f"[CACHE HIT] Submission ZIP already exists at: {zip_path_2}. Skipping test generation.")
else:
    print(f"Generating 128-word predictions for 1,000 official test prompts...")
    items = list(test_data.items())
    b_prompts = [rec["text"] for _, rec in items]
    b_ids = [str(k) for k, _ in items]
    b_preds = generate_batch(b_prompts, model_2, tokenizer, device, target_words=128, sub_batch_size=8)
    preds_2 = {k: {"text": p} for k, p in zip(b_ids, b_preds)}
    zip_path_2 = package_submission_for_model(MODEL_TAG_2, preds_2)

ALL_MODEL_RESULTS[MODEL_NAME_2] = {
    "params": f"{param_count_2/1e6:.1f}M",
    "loss": eval_loss_2,
    "ppl": eval_ppl_2,
    "bertscore": val_metrics_2["BERTScore_F1"],
    "rouge": val_metrics_2["ROUGE_L_F1"],
    "zip": zip_path_2
}
save_model_metrics(MODEL_TAG_2, ALL_MODEL_RESULTS[MODEL_NAME_2])

# %% [markdown] Cell 25
# ## 13. Architecture 3: Mistral-Style Local Attention (~181M Parameters)
# - **Configuration**: 12 layers, 15 attention heads, $d_{	ext{model}}=960$, SwiGLU $d_{	ext{ffn}}=2560$, Sliding Window Attention ($W=256$), RoPE.
# - **Parameters**: **180.98 Million** (Within target 150M – 200M range).
# - **Generates**: `submission_mistral.zip`

# %% Cell 26
from transformers import MistralConfig, MistralForCausalLM, TrainingArguments, Trainer

MODEL_NAME_3 = "Mistral_Sliding_Window_Attention_181M"
MODEL_TAG_3 = "mistral"
MODEL_DIR_3 = os.path.join(CHECKPOINTS_DIR, MODEL_NAME_3)

# Check if model training is completed, needs resumption, or start from scratch
train_status_3, resume_ckpt_3 = get_training_status(MODEL_DIR_3)
cached_metrics_3 = load_model_metrics(MODEL_TAG_3)
zip_path_3 = os.path.join(SUBMISSIONS_DIR, f"submission_{MODEL_TAG_3}.zip")

# 1. Architecture Configuration (180.98M parameters)
config_3 = MistralConfig(
    vocab_size=len(tokenizer),
    hidden_size=960,
    intermediate_size=2560,
    num_hidden_layers=12,
    num_attention_heads=15,
    num_key_value_heads=15,
    sliding_window=256,
    max_position_embeddings=MODEL_CONTEXT_LENGTH,
    pad_token_id=tokenizer.eos_token_id,
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    tie_word_embeddings=True
)

if train_status_3 == "completed":
    print(f"[CACHE HIT] {MODEL_NAME_3} has already completed training! Loading saved weights from: {MODEL_DIR_3}")
    model_3 = MistralForCausalLM.from_pretrained(MODEL_DIR_3)
else:
    model_3 = MistralForCausalLM(config_3)

param_count_3 = sum(p.numel() for p in model_3.parameters())
print(f"Model 3 ({MODEL_NAME_3}) Size: {param_count_3 / 1e6:.2f}M parameters")
assert 150e6 <= param_count_3 <= 200e6, "Parameter constraint (150M-200M) violated!"

# 2. TrainingArguments
training_args_3 = TrainingArguments(
    output_dir=MODEL_DIR_3,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=3e-4,
    weight_decay=0.01,
    warmup_steps=500,
    lr_scheduler_type="cosine",
    fp16=torch.cuda.is_available(),
    eval_strategy="steps",
    eval_steps=1000,
    logging_steps=50,
    save_steps=1000,
    save_total_limit=2,
    seed=SEED,
    report_to="none"
)

trainer_3 = Trainer(
    model=model_3,
    args=training_args_3,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator
)

# 3. Train the Model (or Skip / Resume)
if train_status_3 == "completed":
    print(f"Skipping training for {MODEL_NAME_3} (already completed).")
elif train_status_3 == "resume":
    print(f"[RESUME] Resuming training for {MODEL_NAME_3} from checkpoint: {resume_ckpt_3}...")
    t0_train = time.time()
    trainer_3.train(resume_from_checkpoint=resume_ckpt_3)
    print(f"Training completed in {(time.time() - t0_train)/3600:.2f} hours.")
    trainer_3.save_model(MODEL_DIR_3)
    tokenizer.save_pretrained(MODEL_DIR_3)
    with open(os.path.join(MODEL_DIR_3, "TRAINING_COMPLETE"), "w", encoding="utf-8") as f:
        f.write("done\n")
else:
    print(f"Starting Training for {MODEL_NAME_3} from scratch...")
    t0_train = time.time()
    trainer_3.train()
    print(f"Training completed in {(time.time() - t0_train)/3600:.2f} hours.")
    trainer_3.save_model(MODEL_DIR_3)
    tokenizer.save_pretrained(MODEL_DIR_3)
    with open(os.path.join(MODEL_DIR_3, "TRAINING_COMPLETE"), "w", encoding="utf-8") as f:
        f.write("done\n")

# 4. Evaluate Validation Perplexity
if cached_metrics_3 and "loss" in cached_metrics_3 and "ppl" in cached_metrics_3:
    eval_loss_3 = cached_metrics_3["loss"]
    eval_ppl_3 = cached_metrics_3["ppl"]
    print(f"Loaded cached perplexity: Loss {eval_loss_3:.4f} | Perplexity: {eval_ppl_3:.2f}")
else:
    eval_res_3 = trainer_3.evaluate()
    eval_loss_3 = eval_res_3["eval_loss"]
    eval_ppl_3 = math.exp(eval_loss_3)
    print(f"Validation Loss: {eval_loss_3:.4f} | Validation Perplexity: {eval_ppl_3:.2f}")

# 5. Evaluate Validation Metrics (BERTScore F1, ROUGE-L)
model_3 = model_3.to(device)
if torch.cuda.is_available():
    torch.cuda.empty_cache()

if cached_metrics_3 and "bertscore" in cached_metrics_3 and "rouge" in cached_metrics_3:
    val_metrics_3 = {
        "BERTScore_F1": cached_metrics_3["bertscore"],
        "ROUGE_L_F1": cached_metrics_3["rouge"]
    }
    print(f"Loaded cached validation metrics: BERTScore F1 {val_metrics_3['BERTScore_F1']:.4f} | ROUGE-L: {val_metrics_3['ROUGE_L_F1']:.4f}")
else:
    val_metrics_3 = compute_val_metrics(model_3, val_pairs, tokenizer, device)
    print(f"Validation BERTScore F1: {val_metrics_3['BERTScore_F1']:.4f} | ROUGE-L: {val_metrics_3['ROUGE_L_F1']:.4f}")

# 6. Generate Official Test Predictions & Package Submission ZIP
if os.path.exists(zip_path_3) and cached_metrics_3:
    print(f"[CACHE HIT] Submission ZIP already exists at: {zip_path_3}. Skipping test generation.")
else:
    print(f"Generating 128-word predictions for 1,000 official test prompts...")
    items = list(test_data.items())
    b_prompts = [rec["text"] for _, rec in items]
    b_ids = [str(k) for k, _ in items]
    b_preds = generate_batch(b_prompts, model_3, tokenizer, device, target_words=128, sub_batch_size=8)
    preds_3 = {k: {"text": p} for k, p in zip(b_ids, b_preds)}
    zip_path_3 = package_submission_for_model(MODEL_TAG_3, preds_3)

ALL_MODEL_RESULTS[MODEL_NAME_3] = {
    "params": f"{param_count_3/1e6:.1f}M",
    "loss": eval_loss_3,
    "ppl": eval_ppl_3,
    "bertscore": val_metrics_3["BERTScore_F1"],
    "rouge": val_metrics_3["ROUGE_L_F1"],
    "zip": zip_path_3
}
save_model_metrics(MODEL_TAG_3, ALL_MODEL_RESULTS[MODEL_NAME_3])

# %% [markdown] Cell 27
# ## 14. Architecture 4: BART Sequence-to-Sequence Transformer (~158M Parameters)
# - **Configuration**: 6 encoder layers, 6 decoder layers, $d_{	ext{model}}=840$, 12 attention heads, $d_{	ext{ffn}}=3360$.
# - **Parameters**: **161.82 Million** (Within target 150M – 200M range).
# - **Generates**: `submission_bart.zip`

# %% Cell 28
from transformers import BartConfig, BartForConditionalGeneration, TrainingArguments, Trainer

MODEL_NAME_4 = "BART_Encoder-Decoder_Transformer_162M"
MODEL_TAG_4 = "bart"
MODEL_DIR_4 = os.path.join(CHECKPOINTS_DIR, MODEL_NAME_4)

# Check if model training is completed, needs resumption, or start from scratch
train_status_4, resume_ckpt_4 = get_training_status(MODEL_DIR_4)
cached_metrics_4 = load_model_metrics(MODEL_TAG_4)
zip_path_4 = os.path.join(SUBMISSIONS_DIR, f"submission_{MODEL_TAG_4}.zip")

# 1. Architecture Configuration (158.32M parameters: 6 enc / 8 dec layers)
config_4 = BartConfig(
    vocab_size=len(tokenizer),
    d_model=768,
    encoder_layers=6,
    decoder_layers=8,
    encoder_attention_heads=12,
    decoder_attention_heads=12,
    encoder_ffn_dim=3072,
    decoder_ffn_dim=3072,
    max_position_embeddings=MODEL_CONTEXT_LENGTH,
    pad_token_id=tokenizer.pad_token_id,
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    decoder_start_token_id=tokenizer.bos_token_id,
    forced_eos_token_id=tokenizer.eos_token_id,
    scale_embedding=True
)

if train_status_4 == "completed":
    print(f"[CACHE HIT] {MODEL_NAME_4} has already completed training! Loading saved weights from: {MODEL_DIR_4}")
    model_4 = BartForConditionalGeneration.from_pretrained(MODEL_DIR_4)
else:
    model_4 = BartForConditionalGeneration(config_4)

param_count_4 = sum(p.numel() for p in model_4.parameters())
print(f"Model 4 ({MODEL_NAME_4}) Size: {param_count_4 / 1e6:.2f}M parameters")
assert 150e6 <= param_count_4 <= 200e6, "Parameter constraint (150M-200M) violated!"

# 2. TrainingArguments
training_args_4 = TrainingArguments(
    output_dir=MODEL_DIR_4,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=3e-4,
    weight_decay=0.01,
    warmup_steps=500,
    lr_scheduler_type="cosine",
    fp16=torch.cuda.is_available(),
    eval_strategy="steps",
    eval_steps=1000,
    logging_steps=50,
    save_steps=1000,
    save_total_limit=2,
    seed=SEED,
    report_to="none"
)

trainer_4 = Trainer(
    model=model_4,
    args=training_args_4,
    train_dataset=train_dataset_seq2seq,
    eval_dataset=val_dataset_seq2seq
)

# 3. Train the Model (or Skip / Resume)
if train_status_4 == "completed":
    print(f"Skipping training for {MODEL_NAME_4} (already completed).")
elif train_status_4 == "resume":
    print(f"[RESUME] Resuming training for {MODEL_NAME_4} from checkpoint: {resume_ckpt_4}...")
    t0_train = time.time()
    trainer_4.train(resume_from_checkpoint=resume_ckpt_4)
    print(f"Training completed in {(time.time() - t0_train)/3600:.2f} hours.")
    trainer_4.save_model(MODEL_DIR_4)
    tokenizer.save_pretrained(MODEL_DIR_4)
    with open(os.path.join(MODEL_DIR_4, "TRAINING_COMPLETE"), "w", encoding="utf-8") as f:
        f.write("done\n")
else:
    print(f"Starting Training for {MODEL_NAME_4} from scratch...")
    t0_train = time.time()
    trainer_4.train()
    print(f"Training completed in {(time.time() - t0_train)/3600:.2f} hours.")
    trainer_4.save_model(MODEL_DIR_4)
    tokenizer.save_pretrained(MODEL_DIR_4)
    with open(os.path.join(MODEL_DIR_4, "TRAINING_COMPLETE"), "w", encoding="utf-8") as f:
        f.write("done\n")

# 4. Evaluate Validation Perplexity
if cached_metrics_4 and "loss" in cached_metrics_4 and "ppl" in cached_metrics_4:
    eval_loss_4 = cached_metrics_4["loss"]
    eval_ppl_4 = cached_metrics_4["ppl"]
    print(f"Loaded cached perplexity: Loss {eval_loss_4:.4f} | Perplexity: {eval_ppl_4:.2f}")
else:
    eval_res_4 = trainer_4.evaluate()
    eval_loss_4 = eval_res_4["eval_loss"]
    eval_ppl_4 = math.exp(eval_loss_4)
    print(f"Validation Loss: {eval_loss_4:.4f} | Validation Perplexity: {eval_ppl_4:.2f}")

# 5. Evaluate Validation Metrics (BERTScore F1, ROUGE-L)
model_4 = model_4.to(device)
if torch.cuda.is_available():
    torch.cuda.empty_cache()

if cached_metrics_4 and "bertscore" in cached_metrics_4 and "rouge" in cached_metrics_4:
    val_metrics_4 = {
        "BERTScore_F1": cached_metrics_4["bertscore"],
        "ROUGE_L_F1": cached_metrics_4["rouge"]
    }
    print(f"Loaded cached validation metrics: BERTScore F1 {val_metrics_4['BERTScore_F1']:.4f} | ROUGE-L: {val_metrics_4['ROUGE_L_F1']:.4f}")
else:
    val_metrics_4 = compute_val_metrics(model_4, val_pairs, tokenizer, device, is_seq2seq=True)
    print(f"Validation BERTScore F1: {val_metrics_4['BERTScore_F1']:.4f} | ROUGE-L: {val_metrics_4['ROUGE_L_F1']:.4f}")

# 6. Generate Official Test Predictions & Package Submission ZIP
if os.path.exists(zip_path_4) and cached_metrics_4:
    print(f"[CACHE HIT] Submission ZIP already exists at: {zip_path_4}. Skipping test generation.")
else:
    print(f"Generating 128-word predictions for 1,000 official test prompts...")
    items = list(test_data.items())
    b_prompts = [rec["text"] for _, rec in items]
    b_ids = [str(k) for k, _ in items]
    b_preds = generate_batch(b_prompts, model_4, tokenizer, device, is_seq2seq=True, target_words=128, sub_batch_size=8)
    preds_4 = {k: {"text": p} for k, p in zip(b_ids, b_preds)}
    zip_path_4 = package_submission_for_model(MODEL_TAG_4, preds_4)

ALL_MODEL_RESULTS[MODEL_NAME_4] = {
    "params": f"{param_count_4/1e6:.1f}M",
    "loss": eval_loss_4,
    "ppl": eval_ppl_4,
    "bertscore": val_metrics_4["BERTScore_F1"],
    "rouge": val_metrics_4["ROUGE_L_F1"],
    "zip": zip_path_4
}
save_model_metrics(MODEL_TAG_4, ALL_MODEL_RESULTS[MODEL_NAME_4])

# %% [markdown] Cell 29
# ## 15. Cross-Architecture Benchmark Summary & Loss Visualization
# Compares all 4 trained architectures across parameters, final cross-entropy loss, perplexity, BERTScore F1, and ROUGE-L.

# %% Cell 30
import matplotlib.pyplot as plt

print("=" * 88)
print(f"{'Architecture':<38} | {'Params':<8} | {'Loss':<8} | {'PPL':<8} | {'BERTScore F1':<12} | {'ROUGE-L':<8}")
print("-" * 88)
best_model_name = None
best_bertscore = -1.0

for name, res in ALL_MODEL_RESULTS.items():
    print(f"{name:<38} | {res['params']:<8} | {res['loss']:<8.4f} | {res['ppl']:<8.2f} | {res['bertscore']:<12.4f} | {res['rouge']:<8.4f}")
    if res["bertscore"] > best_bertscore:
        best_bertscore = res["bertscore"]
        best_model_name = name
print("=" * 88)
print(f"Top-Performing Architecture: {best_model_name} (BERTScore F1: {best_bertscore:.4f})")

# %% [markdown] Cell 31
# ## 16. Best Model Final CodaBench Submission ZIP
# Copies the submission zip from the top-performing architecture to the official root `submission.zip`.

# %% Cell 32
best_zip = ALL_MODEL_RESULTS[best_model_name]["zip"]
final_submission_zip = os.path.join(OUTPUT_DIR, "submission.zip")
root_submission_zip = "./submission.zip"

shutil.copy2(best_zip, final_submission_zip)
shutil.copy2(best_zip, root_submission_zip)

print("Official CodaBench submission package ready:")
print(f"  -> Best Architecture: {best_model_name}")
print(f"  -> Output Path:       {final_submission_zip}")
print(f"  -> Root Path:         {root_submission_zip}")

# Final Verification
with zipfile.ZipFile(root_submission_zip, "r") as zf:
    namelist = zf.namelist()
    assert namelist == ["prediction.json"], f"Invalid zip content: {namelist}"
    data = json.loads(zf.read("prediction.json").decode("utf-8"))
    assert len(data) == 1000, f"Expected 1,000 keys, found {len(data)}"
    print(f"SUCCESS: Root submission.zip verified with {len(data)} official test predictions!")


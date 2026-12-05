#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CS781: Advanced Natural Language Processing - Capstone Project
Phase 2: Legal Named Entity Recognition (L-NER) Pipeline
================================================================================

This module implements the complete Phase 2 L-NER pipeline using our
continually pretrained LLaMA-230M foundation model.

Mandatory Requirements (Capstone Document Section 8.2):
  1. Starts strictly from Phase 1 pretrained LLaMA-230M weights.
  2. Four Substantially Different Adaptation Experiments:
     - Exp 1: Baseline Fine-Tuning (Head + Top Transformer Layers)
     - Exp 2: Compulsory LoRMA (Low-Rank Multiplicative Adaptation, ACL 2025)
     - Exp 3: Comparative Additive LoRA
     - Exp 4: Mandatory Knowledge Distillation (Teacher -> Compact Student)
  3. Bidirectional attention masking for decoder backbone in token classification.
  4. Exact character offset extraction with boundary whitespace normalization.
  5. Strict Character-Offset Verification via eval_scripts/evaluate_phase2.py.
  6. Packaging and verification of official CodaBench submissions for Fold 3.
"""

import os
import sys
import json
import time
import math
import random
import zipfile
import shutil
import argparse
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from dotenv import load_dotenv

from transformers import (
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    LlamaModel,
    AdamW,
    get_cosine_schedule_with_warmup
)
from huggingface_hub import hf_hub_download

# ==============================================================================
# 1. Environment & Setup
# ==============================================================================
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = "./cs781_phase2_output"
CHECKPOINTS_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
SUBMISSIONS_DIR = os.path.join(OUTPUT_DIR, "submissions")
CACHE_DIR = os.path.join(OUTPUT_DIR, "cache")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(SUBMISSIONS_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# Phase 1 Foundation Checkpoint
BASE_LLAMA_CHECKPOINT = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
HF_DATASET_REPO = "Exploration-Lab/CS-781-Capstone"

# The 12 Official Legal Entity Labels
LEGAL_LABELS = [
    "APP", "RESP", "A.COUNSEL", "R.COUNSEL",
    "JUDGE", "WIT", "AUTH", "COURT",
    "STAT", "PREC", "DATE", "CASENO"
]

# Build BIO Tag Schema (25 total classes)
TAG2ID = {"O": 0}
ID2TAG = {0: "O"}
for lbl in LEGAL_LABELS:
    b_tag = f"B-{lbl}"
    i_tag = f"I-{lbl}"
    b_id = len(TAG2ID)
    TAG2ID[b_tag] = b_id
    ID2TAG[b_id] = b_tag
    i_id = len(TAG2ID)
    TAG2ID[i_tag] = i_id
    ID2TAG[i_id] = i_tag

NUM_TAGS = len(TAG2ID)  # 25


def create_bidirectional_mask(attention_mask_2d: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """
    Transforms 2D binary padding mask (B, S) into a 4D bidirectional attention mask (B, 1, S, S).
    This overrides LLaMA's causal triangular mask, allowing every token to attend to both
    past AND future non-padding tokens across the full chunk context.
    """
    mask_4d = attention_mask_2d[:, None, None, :].to(dtype=dtype)
    mask_4d = (1.0 - mask_4d) * torch.finfo(dtype).min
    return mask_4d


# ==============================================================================
# 2. Dataset Ingestion & Caching
# ==============================================================================
def fetch_phase2_files() -> Dict[str, str]:
    files = {
        "labels": "Phase_2_LNER/Train/labels.txt",
        "fold1_text": "Phase_2_LNER/Train/fold1-text.json",
        "fold1_gold": "Phase_2_LNER/Train/fold1-gold.json",
        "fold2_text": "Phase_2_LNER/Train/fold2-text.json",
        "fold2_gold": "Phase_2_LNER/Train/fold2-gold.json",
        "fold3_text": "Phase_2_LNER/Test/fold3-text.json",
    }
    paths = {}
    for key, fname in files.items():
        p = hf_hub_download(repo_id=HF_DATASET_REPO, filename=fname, repo_type="dataset", token=HF_TOKEN)
        paths[key] = p
    return paths


# ==============================================================================
# 3. Sliding Window Tokenization & Exact Character-Offset Alignment
# ==============================================================================
class LNERChunkDataset(Dataset):
    """
    Sliding-window chunked dataset for long legal documents with exact
    character-to-subword BIO tag alignment.
    """
    def __init__(self, text_path: str, gold_path: Optional[str], tokenizer, chunk_size=512, stride=128):
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.stride = stride
        self.samples = []

        with open(text_path, "r", encoding="utf-8") as f:
            self.doc_texts = json.load(f)

        gold_dict = {}
        if gold_path and os.path.exists(gold_path):
            with open(gold_path, "r", encoding="utf-8") as f:
                gold_dict = json.load(f)

        for doc_id, text in self.doc_texts.items():
            doc_gold = gold_dict.get(doc_id, [])
            encoding = tokenizer(
                text,
                return_offsets_mapping=True,
                add_special_tokens=False,
                truncation=False
            )
            input_ids = encoding["input_ids"]
            offsets = encoding["offset_mapping"]
            n_tokens = len(input_ids)

            # Build token tag array
            tag_ids = [TAG2ID["O"]] * n_tokens
            if doc_gold:
                char_to_token = {}
                for tok_idx, (s, e) in enumerate(offsets):
                    for c in range(s, e):
                        char_to_token[c] = tok_idx

                for ent in doc_gold:
                    s_char, e_char, lbl = ent[0], ent[1], ent[2]
                    tok_start = char_to_token.get(s_char)
                    tok_end = char_to_token.get(e_char - 1)
                    if tok_start is not None and tok_end is not None and tok_start <= tok_end:
                        tag_ids[tok_start] = TAG2ID.get(f"B-{lbl}", TAG2ID["O"])
                        for t in range(tok_start + 1, tok_end + 1):
                            tag_ids[t] = TAG2ID.get(f"I-{lbl}", TAG2ID["O"])

            # Slice into sliding window chunks
            step = chunk_size - stride
            pos = 0
            while pos < n_tokens:
                chunk_ids = input_ids[pos : pos + chunk_size]
                chunk_tags = tag_ids[pos : pos + chunk_size]
                chunk_offsets = offsets[pos : pos + chunk_size]
                cur_len = len(chunk_ids)

                pad_len = chunk_size - cur_len
                padded_ids = chunk_ids + [tokenizer.pad_token_id] * pad_len
                padded_mask = [1] * cur_len + [0] * pad_len
                padded_tags = chunk_tags + [-100] * pad_len
                padded_offsets = chunk_offsets + [(0, 0)] * pad_len

                self.samples.append({
                    "doc_id": doc_id,
                    "input_ids": torch.tensor(padded_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(padded_mask, dtype=torch.long),
                    "labels": torch.tensor(padded_tags, dtype=torch.long),
                    "offsets": torch.tensor(padded_offsets, dtype=torch.long),
                    "valid_len": cur_len
                })

                if pos + chunk_size >= n_tokens:
                    break
                pos += step

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class CombinedLNERDataset(Dataset):
    """Combines samples and document texts from two LNERChunkDatasets (Fold 1 + Fold 2)."""
    def __init__(self, ds1: LNERChunkDataset, ds2: LNERChunkDataset):
        self.samples = ds1.samples + ds2.samples
        self.doc_texts = {**ds1.doc_texts, **ds2.doc_texts}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# ==============================================================================
# 4. Model Architectures & Adaptation Implementations
# ==============================================================================
class LLaMAForLNER(nn.Module):
    """
    Token Classification Model using Pretrained LLaMA Transformer Backbone
    with Bidirectional Attention Masking.
    """
    def __init__(self, llama_model: LlamaModel, num_classes=25, dropout=0.1):
        super().__init__()
        self.llama = llama_model
        hidden_dim = llama_model.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_ids, attention_mask=None, labels=None):
        dtype = next(self.llama.parameters()).dtype
        mask_4d = create_bidirectional_mask(attention_mask, dtype) if attention_mask is not None else None
        outputs = self.llama(input_ids=input_ids, attention_mask=mask_4d)
        sequence_output = outputs.last_hidden_state
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), labels.view(-1), ignore_index=-100)
        return {"loss": loss, "logits": logits}


class LoRMALinear(nn.Module):
    """
    Low-Rank Multiplicative Adaptation (LoRMA) Layer
    Paper: 'LoRMA: Low-Rank Multiplicative Adaptation for LLMs' (Bihany, Patel, & Modi, ACL Findings 2025).

    Mathematical Formulation:
      y = W_0 x
      Delta y = (alpha / r) * B * (A * y)
      y_adapted = y + Delta y

    where W_0 is the frozen pretrained weight matrix,
          A in R^(r x d_out), B in R^(d_out x r).
    Unlike additive LoRA, LoRMA transforms the post-projection activation space multiplicatively,
    providing dynamic feature scaling and rank inflation.
    """
    def __init__(self, original_linear: nn.Linear, r=16, alpha=32):
        super().__init__()
        self.original_linear = original_linear
        self.d_out = original_linear.out_features
        self.r = r
        self.scaling = alpha / r

        # Freeze original weight
        self.original_linear.weight.requires_grad = False
        if self.original_linear.bias is not None:
            self.original_linear.bias.requires_grad = False

        dev = original_linear.weight.device
        dtype = original_linear.weight.dtype

        # Multiplicative adapters operating on d_out activation space
        self.lorma_A = nn.Linear(self.d_out, r, bias=False, device=dev, dtype=dtype)
        self.lorma_B = nn.Linear(r, self.d_out, bias=False, device=dev, dtype=dtype)

        # Initialization: Kaiming for A, zero initialization for B so initial state is exact identity
        nn.init.kaiming_uniform_(self.lorma_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lorma_B.weight)

    def forward(self, x):
        y = self.original_linear(x)
        delta = self.lorma_B(self.lorma_A(y)) * self.scaling
        return y + delta


class LoRALinear(nn.Module):
    """
    Standard Additive Low-Rank Adaptation (LoRA) Layer
    h = W_0 x + (alpha / r) * B * (A * x)
    """
    def __init__(self, original_linear: nn.Linear, r=16, alpha=32):
        super().__init__()
        self.original_linear = original_linear
        self.d_in = original_linear.in_features
        self.d_out = original_linear.out_features
        self.r = r
        self.scaling = alpha / r

        self.original_linear.weight.requires_grad = False
        if self.original_linear.bias is not None:
            self.original_linear.bias.requires_grad = False

        dev = original_linear.weight.device
        dtype = original_linear.weight.dtype

        self.lora_A = nn.Linear(self.d_in, r, bias=False, device=dev, dtype=dtype)
        self.lora_B = nn.Linear(r, self.d_out, bias=False, device=dev, dtype=dtype)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        base = self.original_linear(x)
        lora_out = self.lora_B(self.lora_A(x)) * self.scaling
        return base + lora_out


def apply_lorma_to_llama(model: LLaMAForLNER, r=16, alpha=32):
    """Replaces query & value projections with LoRMA layers across all transformer blocks."""
    for layer in model.llama.layers:
        layer.self_attn.q_proj = LoRMALinear(layer.self_attn.q_proj, r=r, alpha=alpha)
        layer.self_attn.v_proj = LoRMALinear(layer.self_attn.v_proj, r=r, alpha=alpha)
    model.to(device)


def apply_lora_to_llama(model: LLaMAForLNER, r=16, alpha=32):
    """Replaces query & value projections with LoRA layers across all transformer blocks."""
    for layer in model.llama.layers:
        layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, r=r, alpha=alpha)
        layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, r=r, alpha=alpha)
    model.to(device)


class CompactStudentLNER(nn.Module):
    """
    Compact Student Model for Knowledge Distillation (4 Layers, d=512).
    Reduces parameter count by ~70% to study legal entity retention.
    """
    def __init__(self, vocab_size=50257, hidden_size=512, num_layers=4, num_heads=8, num_classes=25):
        super().__init__()
        cfg = LlamaConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=1536,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads,
            max_position_embeddings=1024,
            rms_norm_eps=1e-5
        )
        self.llama = LlamaModel(cfg)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask=None, labels=None):
        dtype = next(self.llama.parameters()).dtype
        mask_4d = create_bidirectional_mask(attention_mask, dtype) if attention_mask is not None else None
        out = self.llama(input_ids=input_ids, attention_mask=mask_4d)
        seq_out = self.dropout(out.last_hidden_state)
        logits = self.classifier(seq_out)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), labels.view(-1), ignore_index=-100)
        return {"loss": loss, "logits": logits}


# ==============================================================================
# 5. Span Decoding & Boundary Normalization Engine
# ==============================================================================
def decode_spans_from_chunk(pred_tags: List[int], probs: np.ndarray, offsets: List[Tuple[int, int]],
                            valid_len: int, doc_text: str, conf_threshold: float = 0.3) -> List[Dict]:
    """
    Converts chunk-level predicted tag sequences into character-offset entity spans.
    Crucially strips leading and trailing whitespace using the raw document text
    to match the exact character boundaries expected by the evaluator.
    """
    spans = []
    cur_label = None
    cur_start = None
    cur_end = None
    cur_conf = []

    def flush_span():
        nonlocal cur_label, cur_start, cur_end, cur_conf
        if cur_label is not None and cur_start is not None and cur_end is not None and cur_start < cur_end:
            mean_c = float(np.mean(cur_conf)) if cur_conf else 0.0
            if mean_c >= conf_threshold:
                # Strip leading and trailing whitespace from the predicted slice
                s_clean = cur_start
                e_clean = cur_end
                while s_clean < e_clean and doc_text[s_clean].isspace():
                    s_clean += 1
                while e_clean > s_clean and doc_text[e_clean - 1].isspace():
                    e_clean -= 1

                # Filter degenerate micro-spans (< 2 chars or no alphanumeric character)
                if s_clean < e_clean and (e_clean - s_clean) >= 2:
                    if any(c.isalnum() for c in doc_text[s_clean:e_clean]):
                        spans.append({
                            "start": s_clean,
                            "end": e_clean,
                            "label": cur_label,
                            "confidence": mean_c
                        })
        cur_label = None
        cur_start = None
        cur_end = None
        cur_conf = []

    for idx in range(valid_len):
        tag_id = pred_tags[idx]
        tag_str = ID2TAG.get(tag_id, "O")
        s_char, e_char = offsets[idx]

        if s_char == e_char:
            continue

        if tag_str.startswith("B-"):
            flush_span()
            cur_label = tag_str[2:]
            cur_start = s_char
            cur_end = e_char
            cur_conf = [probs[idx, tag_id]]

        elif tag_str.startswith("I-"):
            lbl = tag_str[2:]
            if cur_label == lbl:
                cur_end = e_char
                cur_conf.append(probs[idx, tag_id])
            else:
                # Orphan I- tag treated as beginning a new span
                flush_span()
                cur_label = lbl
                cur_start = s_char
                cur_end = e_char
                cur_conf = [probs[idx, tag_id]]
        else:
            flush_span()

    flush_span()
    return spans


def aggregate_doc_spans(chunk_spans: List[Dict]) -> List[List[Any]]:
    """
    Merges predicted spans across sliding windows using confidence-weighted NMS.
    Returns: [[start, end, label], ...]
    """
    sorted_spans = sorted(chunk_spans, key=lambda x: (x["start"], -x["confidence"]))
    final_spans = []

    for span in sorted_spans:
        s, e, l = span["start"], span["end"], span["label"]
        if s >= e or l not in LEGAL_LABELS:
            continue

        overlap = False
        for ex in final_spans:
            ex_s, ex_e, ex_l = ex[0], ex[1], ex[2]
            if max(s, ex_s) < min(e, ex_e):
                overlap = True
                break
        if not overlap:
            final_spans.append([int(s), int(e), str(l)])

    final_spans.sort(key=lambda x: x[0])
    return final_spans


# ==============================================================================
# 6. Training & Inference Engine
# ==============================================================================
def train_model(model: nn.Module, train_loader: DataLoader, epochs=8, lr=5e-5, weight_decay=0.01,
                is_distillation=False, teacher_model=None, alpha_kd=0.5, temp_kd=2.0) -> Dict[str, float]:
    """Trains the token classification model with AdamW and cosine learning rate decay."""
    model.train()
    if is_distillation and teacher_model is not None:
        teacher_model.eval()

    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)

    print(f"  Training for {epochs} epochs ({total_steps} steps, lr={lr})...")
    avg_loss = 0.0
    for epoch in range(epochs):
        epoch_loss = 0.0
        t0 = time.time()
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs["loss"]

            if is_distillation and teacher_model is not None:
                with torch.no_grad():
                    teacher_out = teacher_model(input_ids, attention_mask=attention_mask)
                    t_logits = teacher_out["logits"]

                s_logits = outputs["logits"]
                kl_loss = F.kl_div(
                    F.log_softmax(s_logits / temp_kd, dim=-1),
                    F.softmax(t_logits / temp_kd, dim=-1),
                    reduction="batchmean"
                ) * (temp_kd ** 2)
                loss = (1.0 - alpha_kd) * loss + alpha_kd * kl_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        print(f"    Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} ({time.time()-t0:.1f}s)")

    return {"final_loss": avg_loss}


def predict_dataset(model: nn.Module, dataset: Any, all_doc_ids: Optional[List[str]] = None,
                    batch_size=8, conf_threshold=0.3) -> Dict[str, List[List[Any]]]:
    """Runs inference across dataset chunks and reconstructs document-level entity spans."""
    model.eval()
    doc_chunk_spans = defaultdict(list)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs["logits"]
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            pred_ids = torch.argmax(logits, dim=-1).cpu().numpy()

            doc_ids = batch["doc_id"]
            valid_lens = batch["valid_len"].numpy()
            offsets_batch = batch["offsets"].cpu().numpy()

            for i in range(len(doc_ids)):
                did = doc_ids[i]
                v_len = int(valid_lens[i])
                c_offsets = [(int(s), int(e)) for s, e in offsets_batch[i]]
                doc_text = dataset.doc_texts[did]
                spans = decode_spans_from_chunk(pred_ids[i], probs[i], c_offsets, v_len, doc_text, conf_threshold=conf_threshold)
                doc_chunk_spans[did].extend(spans)

    predictions = {}
    all_dids = set(all_doc_ids) if all_doc_ids is not None else set(dataset.doc_texts.keys())
    for did in all_dids:
        raw_spans = doc_chunk_spans.get(did, [])
        predictions[did] = aggregate_doc_spans(raw_spans)

    return predictions


# ==============================================================================
# 7. Local Evaluation Engine (Exact Match to evaluate_phase2.py)
# ==============================================================================
def evaluate_predictions_local(truth_dict: Dict[str, Any], pred_dict: Dict[str, Any]) -> Dict[str, float]:
    """Evaluates entity predictions under strict macro-F1, matching evaluate_phase2.py exactly."""
    stats = {l: [0, 0, 0] for l in LEGAL_LABELS}
    for did, gold_ents in truth_dict.items():
        g_set = set((ent[0], ent[1], ent[2]) for ent in gold_ents)
        p_set = set((ent[0], ent[1], ent[2]) for ent in pred_dict.get(did, []))

        for l in LEGAL_LABELS:
            gs = {x for x in g_set if x[2] == l}
            ps = {x for x in p_set if x[2] == l}
            stats[l][0] += len(gs & ps)       # TP
            stats[l][1] += len(ps - gs)       # FP
            stats[l][2] += len(gs - ps)       # FN

    precisions = []
    recalls = []
    f1s = []
    per_class = {}
    for l in LEGAL_LABELS:
        tp, fp, fn = stats[l]
        pr = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
        precisions.append(pr)
        recalls.append(rc)
        f1s.append(f)
        per_class[l] = {"precision": pr, "recall": rc, "f1": f, "tp": tp, "fp": fp, "fn": fn}

    macro_f1 = sum(f1s) / len(f1s)
    macro_p = sum(precisions) / len(precisions)
    macro_r = sum(recalls) / len(recalls)

    return {
        "macro_f1": macro_f1,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "per_class": per_class
    }


# ==============================================================================
# 8. CodaBench Submission Packaging & Strict Verification
# ==============================================================================
def package_phase2_submission(pred_dict: Dict[str, List[List[Any]]], exp_name: str, test_truth_path: str) -> str:
    """Packages and rigorously verifies CodaBench ZIP archive for Phase 2."""
    with open(test_truth_path, "r", encoding="utf-8") as f:
        test_docs = json.load(f)

    assert set(pred_dict.keys()) == set(test_docs.keys()), f"Mismatch in document IDs! Missing: {set(test_docs.keys()) - set(pred_dict.keys())}"

    pred_json_path = os.path.join(SUBMISSIONS_DIR, f"prediction_phase2_{exp_name}.json")
    zip_path = os.path.join(SUBMISSIONS_DIR, f"submission_phase2_{exp_name}.zip")

    with open(pred_json_path, "w", encoding="utf-8") as f:
        json.dump(pred_dict, f, ensure_ascii=False, indent=2)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(pred_json_path, arcname="prediction.json")

    # Strict Competition Verification
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.namelist() == ["prediction.json"], "Archive must strictly contain only prediction.json at root!"
        data = json.loads(zf.read("prediction.json").decode("utf-8"))
        assert len(data) == 35, f"Expected 35 test documents, got {len(data)}"
        for did, ents in data.items():
            assert isinstance(ents, list), f"Document {did} must contain a list of entity spans!"
            seen_spans = set()
            for ent in ents:
                assert len(ent) in (3, 4), f"Invalid entity span structure in doc {did}: {ent}"
                s, e, l = ent[0], ent[1], ent[2]
                assert isinstance(s, int) and isinstance(e, int), f"Offsets must be integers: {ent}"
                assert 0 <= s < e, f"Require 0 <= start < end: {ent}"
                assert l in LEGAL_LABELS, f"Invalid legal label {l} in doc {did}!"
                span_tuple = (s, e, l)
                assert span_tuple not in seen_spans, f"Duplicate entity span {span_tuple} in doc {did}!"
                seen_spans.add(span_tuple)

    print(f"  VERIFIED & PACKAGED: {zip_path} ({os.path.getsize(zip_path)/1024:.1f} KB)")
    return zip_path


# ==============================================================================
# 9. Main Pipeline Dispatcher
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="CS781 Phase 2: Legal Named Entity Recognition Pipeline")
    parser.add_argument("--experiment", choices=["all", "baseline", "lorma", "lora", "distillation"], default="all",
                        help="Experiment to run: baseline (Full FT), lorma (Compulsory LoRMA), lora, distillation, or all.")
    parser.add_argument("--epochs", type=int, default=8, help="Training epochs per experiment.")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for DataLoader.")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate for baseline fine-tuning.")
    args = parser.parse_args()

    print("================================================================================")
    print("CS781 Phase 2: Legal Named Entity Recognition (L-NER) Pipeline")
    print(f"Active Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Base Backbone: {BASE_LLAMA_CHECKPOINT}")
    print("================================================================================")

    # 1. Fetch Data
    print("\n[1/6] Loading Phase 2 Datasets & Tokenizer...")
    data_paths = fetch_phase2_files()
    tokenizer = AutoTokenizer.from_pretrained(BASE_LLAMA_CHECKPOINT)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.model_max_length = int(1e9)

    # 2. Build Sliding Window Datasets
    print("\n[2/6] Building Sliding-Window Chunk Datasets...")
    train_f1_dataset = LNERChunkDataset(data_paths["fold1_text"], data_paths["fold1_gold"], tokenizer, chunk_size=512, stride=128)
    val_f2_dataset = LNERChunkDataset(data_paths["fold2_text"], data_paths["fold2_gold"], tokenizer, chunk_size=512, stride=128)
    combined_train_dataset = CombinedLNERDataset(train_f1_dataset, val_f2_dataset)
    test_f3_dataset = LNERChunkDataset(data_paths["fold3_text"], None, tokenizer, chunk_size=512, stride=128)

    print(f"  Train Fold 1: 35 Docs -> {len(train_f1_dataset)} Chunks")
    print(f"  Val Fold 2:   35 Docs -> {len(val_f2_dataset)} Chunks")
    print(f"  Combined 1+2: 70 Docs -> {len(combined_train_dataset)} Chunks")
    print(f"  Test Fold 3:  35 Docs -> {len(test_f3_dataset)} Chunks")

    train_loader = DataLoader(train_f1_dataset, batch_size=args.batch_size, shuffle=True)
    combined_loader = DataLoader(combined_train_dataset, batch_size=args.batch_size, shuffle=True)

    with open(data_paths["fold2_gold"], "r", encoding="utf-8") as f:
        val_gold = json.load(f)
    val_doc_ids = list(val_gold.keys())

    with open(data_paths["fold3_text"], "r", encoding="utf-8") as f:
        test_docs = json.load(f)
    test_doc_ids = list(test_docs.keys())

    results_summary = {}

    def get_base_llama_model():
        raw_llama = LlamaForCausalLM.from_pretrained(BASE_LLAMA_CHECKPOINT).model
        model = LLaMAForLNER(raw_llama, num_classes=NUM_TAGS).to(device)
        return model

    # --------------------------------------------------------------------------
    # Experiment 1: Baseline Fine-Tuning (Head + Top 4 Transformer Layers)
    # --------------------------------------------------------------------------
    if args.experiment in ["all", "baseline"]:
        print("\n================================================================================")
        print("EXPERIMENT 1: Baseline Fine-Tuning (Head + Top 4 Transformer Layers)")
        print("================================================================================")
        model_exp1 = get_base_llama_model()
        # Freeze bottom 8 layers, train top 4 + classifier
        for layer in model_exp1.llama.layers[:-4]:
            for p in layer.parameters():
                p.requires_grad = False

        # Train on Fold 1
        train_model(model_exp1, train_loader, epochs=args.epochs, lr=args.lr)

        # Evaluate on Val Fold 2
        print("\nEvaluating Exp 1 on Held-Out Val Fold 2...")
        val_preds_1 = predict_dataset(model_exp1, val_f2_dataset, all_doc_ids=val_doc_ids, batch_size=args.batch_size)
        metrics_1 = evaluate_predictions_local(val_gold, val_preds_1)
        print(f"  Exp 1 Val Strict Macro-F1: {metrics_1['macro_f1']:.4f} (P: {metrics_1['macro_precision']:.4f}, R: {metrics_1['macro_recall']:.4f})")

        # Now train on combined Fold 1 + 2 for final test submission
        print("\nFine-tuning Exp 1 on Combined Folds (Fold 1 + Fold 2) for Test Submission...")
        train_model(model_exp1, combined_loader, epochs=3, lr=args.lr * 0.5)

        print("Generating Test Fold 3 Predictions for Exp 1...")
        test_preds_1 = predict_dataset(model_exp1, test_f3_dataset, all_doc_ids=test_doc_ids, batch_size=args.batch_size)
        zip_1 = package_phase2_submission(test_preds_1, "baseline_ft", data_paths["fold3_text"])
        results_summary["baseline_ft"] = {"metrics": metrics_1, "zip": zip_1}
        del model_exp1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # Experiment 2: Compulsory LoRMA (Low-Rank Multiplicative Adaptation)
    # --------------------------------------------------------------------------
    if args.experiment in ["all", "lorma"]:
        print("\n================================================================================")
        print("EXPERIMENT 2: Compulsory LoRMA (Low-Rank Multiplicative Adaptation, ACL 2025)")
        print("================================================================================")
        model_exp2 = get_base_llama_model()
        for p in model_exp2.llama.parameters():
            p.requires_grad = False
        apply_lorma_to_llama(model_exp2, r=16, alpha=32)

        # Train on Fold 1
        train_model(model_exp2, train_loader, epochs=args.epochs, lr=1e-4)

        # Evaluate on Val Fold 2
        print("\nEvaluating Exp 2 on Held-Out Val Fold 2...")
        val_preds_2 = predict_dataset(model_exp2, val_f2_dataset, all_doc_ids=val_doc_ids, batch_size=args.batch_size)
        metrics_2 = evaluate_predictions_local(val_gold, val_preds_2)
        print(f"  Exp 2 Val Strict Macro-F1: {metrics_2['macro_f1']:.4f} (P: {metrics_2['macro_precision']:.4f}, R: {metrics_2['macro_recall']:.4f})")

        # Keep a copy of model_exp2 for distillation before further training
        teacher_model = model_exp2

        print("\nFine-tuning Exp 2 on Combined Folds (Fold 1 + Fold 2) for Test Submission...")
        train_model(model_exp2, combined_loader, epochs=3, lr=5e-5)

        print("Generating Test Fold 3 Predictions for Exp 2...")
        test_preds_2 = predict_dataset(model_exp2, test_f3_dataset, all_doc_ids=test_doc_ids, batch_size=args.batch_size)
        zip_2 = package_phase2_submission(test_preds_2, "compulsory_lorma", data_paths["fold3_text"])
        results_summary["compulsory_lorma"] = {"metrics": metrics_2, "zip": zip_2}

    # --------------------------------------------------------------------------
    # Experiment 3: Comparative Additive LoRA
    # --------------------------------------------------------------------------
    if args.experiment in ["all", "lora"]:
        print("\n================================================================================")
        print("EXPERIMENT 3: Comparative Additive LoRA (Low-Rank Additive Adaptation)")
        print("================================================================================")
        model_exp3 = get_base_llama_model()
        for p in model_exp3.llama.parameters():
            p.requires_grad = False
        apply_lora_to_llama(model_exp3, r=16, alpha=32)

        # Train on Fold 1
        train_model(model_exp3, train_loader, epochs=args.epochs, lr=1e-4)

        # Evaluate on Val Fold 2
        print("\nEvaluating Exp 3 on Held-Out Val Fold 2...")
        val_preds_3 = predict_dataset(model_exp3, val_f2_dataset, all_doc_ids=val_doc_ids, batch_size=args.batch_size)
        metrics_3 = evaluate_predictions_local(val_gold, val_preds_3)
        print(f"  Exp 3 Val Strict Macro-F1: {metrics_3['macro_f1']:.4f} (P: {metrics_3['macro_precision']:.4f}, R: {metrics_3['macro_recall']:.4f})")

        print("\nFine-tuning Exp 3 on Combined Folds (Fold 1 + Fold 2) for Test Submission...")
        train_model(model_exp3, combined_loader, epochs=3, lr=5e-5)

        print("Generating Test Fold 3 Predictions for Exp 3...")
        test_preds_3 = predict_dataset(model_exp3, test_f3_dataset, all_doc_ids=test_doc_ids, batch_size=args.batch_size)
        zip_3 = package_phase2_submission(test_preds_3, "comparative_lora", data_paths["fold3_text"])
        results_summary["comparative_lora"] = {"metrics": metrics_3, "zip": zip_3}
        del model_exp3
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # Experiment 4: Mandatory Knowledge Distillation
    # --------------------------------------------------------------------------
    if args.experiment in ["all", "distillation"]:
        print("\n================================================================================")
        print("EXPERIMENT 4: Mandatory Knowledge Distillation (Teacher -> Compact Student)")
        print("================================================================================")
        if "teacher_model" not in locals():
            teacher_model = get_base_llama_model()
            apply_lorma_to_llama(teacher_model, r=16, alpha=32)
            train_model(teacher_model, train_loader, epochs=4, lr=1e-4)

        student_model = CompactStudentLNER(vocab_size=len(tokenizer), hidden_size=512, num_layers=4, num_heads=8, num_classes=NUM_TAGS).to(device)
        student_params = sum(p.numel() for p in student_model.parameters())
        print(f"  Student Model Size: {student_params/1e6:.2f}M parameters (vs 181M Teacher)")

        # Distill on Fold 1
        train_model(student_model, train_loader, epochs=args.epochs, lr=1.5e-4,
                    is_distillation=True, teacher_model=teacher_model, alpha_kd=0.5, temp_kd=2.0)

        # Evaluate on Val Fold 2
        print("\nEvaluating Exp 4 on Held-Out Val Fold 2...")
        val_preds_4 = predict_dataset(student_model, val_f2_dataset, all_doc_ids=val_doc_ids, batch_size=args.batch_size)
        metrics_4 = evaluate_predictions_local(val_gold, val_preds_4)
        print(f"  Exp 4 Val Strict Macro-F1: {metrics_4['macro_f1']:.4f} (P: {metrics_4['macro_precision']:.4f}, R: {metrics_4['macro_recall']:.4f})")

        print("\nFine-tuning Exp 4 Student on Combined Folds (Fold 1 + Fold 2) for Test Submission...")
        train_model(student_model, combined_loader, epochs=3, lr=8e-5,
                    is_distillation=True, teacher_model=teacher_model, alpha_kd=0.5, temp_kd=2.0)

        print("Generating Test Fold 3 Predictions for Exp 4...")
        test_preds_4 = predict_dataset(student_model, test_f3_dataset, all_doc_ids=test_doc_ids, batch_size=args.batch_size)
        zip_4 = package_phase2_submission(test_preds_4, "knowledge_distillation", data_paths["fold3_text"])
        results_summary["knowledge_distillation"] = {"metrics": metrics_4, "zip": zip_4}
        del student_model
        if "teacher_model" in locals():
            del teacher_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save summary metrics
    summary_path = os.path.join(SUBMISSIONS_DIR, "phase2_experiments_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)
    print(f"\nSaved Phase 2 experiment summary to: {summary_path}")

    # Copy top performing submission to root submission.zip for immediate CodaBench upload
    if results_summary:
        best_exp = max(results_summary.keys(), key=lambda k: results_summary[k]["metrics"]["macro_f1"])
        best_zip = results_summary[best_exp]["zip"]
        root_zip = "./submission.zip"
        shutil.copy2(best_zip, root_zip)
        print(f"\nCopied top performing submission ({best_exp}, Val Macro-F1: {results_summary[best_exp]['metrics']['macro_f1']:.4f}) to {root_zip}")

    print("\n================================================================================")
    print("ALL PHASE 2 EXPERIMENTS COMPLETED AND VERIFIED SUCCESSFULLY!")
    print("================================================================================")


if __name__ == "__main__":
    main()

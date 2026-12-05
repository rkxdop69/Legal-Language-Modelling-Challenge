#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CS781: Advanced Natural Language Processing - Capstone Project
Phase 4: Court Judgment Prediction (CJPE) in Indian Supreme Court Judgments
================================================================================

Comprehensive pipeline implementing long-document legal court judgment prediction:
1. Foundation Model Transfer from Phase 1 Continually Pretrained LLaMA-230M Backbone.
2. Long-Document Representation via Head-Tail Windowing & Hierarchical Chunk Pooling.
3. Class-Balanced Training & Threshold Calibration for Macro-F1 Optimization.
4. Six Methodologically Distinct Architectural Adaptation Paradigms:
   - Exp 1: Baseline Context-Aware Partial Fine-Tuning (Top 4 Layers)
   - Exp 2: Compulsory LoRMA (Low-Rank Multiplicative Adaptation, ACL Findings 2025)
   - Exp 3: Comparative Additive LoRA (r=16, alpha=32)
   - Exp 4: Mandatory Knowledge Distillation (Teacher -> 4-Layer Student)
   - Exp 5: Hierarchical Chunk Attention Pooling (Multi-Chunk Representation)
   - Exp 6: rsLoRA (Rank-Stabilized LoRA, r=32, alpha=16)
5. Rigorous Local Validation mirroring CodaBench (`eval_scripts/evaluate_phase4.py`).
6. Automated Verification and Packaging of Valid CodaBench Submission Archives (6 Submissions).
================================================================================
"""

import os, sys, json, time, math, random, zipfile, shutil
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, LlamaModel, LlamaConfig, get_cosine_schedule_with_warmup
from sklearn.metrics import f1_score, precision_score, recall_score
import dotenv

dotenv.load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

OUTPUT_DIR = "./cs781_phase4_output"
SUBMISSIONS_DIR = os.path.join(OUTPUT_DIR, "submissions")
CHECKPOINTS_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
EVAL_DIR = os.path.join(OUTPUT_DIR, "local_eval")
os.makedirs(SUBMISSIONS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

BASE_LLAMA_CHECKPOINT = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
DATASET_SNAPSHOT_DIR = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\89edba6a44d6bb9593fd13b6895b5cd3b06eb82e\Phase_4_CJPE"

print(f"Phase 4 Initialized on {device} (dtype: {TORCH_DTYPE})", flush=True)


def create_bidirectional_mask(attention_mask_2d: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Creates a 4D float mask allowing bidirectional attention across all non-padding tokens."""
    mask_4d = attention_mask_2d[:, None, None, :].to(dtype=dtype)
    mask_4d = (1.0 - mask_4d) * torch.finfo(dtype).min
    return mask_4d


# ==============================================================================
# Long Document Processing & Dataset
# ==============================================================================

def extract_head_tail_text(text: str, head_chars: int = 2000, tail_chars: int = 6000) -> str:
    """
    Extracts informative head (facts, lower court rulings) and tail (court ratio & holding)
    while discarding procedural boilerplate from middle sections.
    """
    clean_text = " ".join(text.split())
    if len(clean_text) <= head_chars + tail_chars:
        return clean_text
    return clean_text[:head_chars] + " \n\n " + clean_text[-tail_chars:]


class CJPEHeadTailDataset(Dataset):
    """
    Standard Head-Tail Dataset: Tokenizes head and tail segments into 1024 token sequence.
    """
    def __init__(self, data_list: List[Dict[str, Any]], tokenizer, max_length: int = 1024, is_test: bool = False):
        self.samples = []
        self.is_test = is_test

        print(f"Tokenizing {len(data_list)} examples (max_length={max_length})...", flush=True)
        t0 = time.time()
        
        # Batch pre-processing for fast loading
        texts = [extract_head_tail_text(item["text"]) for item in data_list]
        encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt"
        )
        
        input_ids = encodings["input_ids"]
        attention_mask = encodings["attention_mask"]

        for i, item in enumerate(data_list):
            label = int(item["label"]) if not is_test and "label" in item and item["label"] is not None else -100
            self.samples.append({
                "id": item["id"],
                "input_ids": input_ids[i],
                "attention_mask": attention_mask[i],
                "label": label
            })
        print(f"Tokenization complete in {time.time() - t0:.2f}s ({len(self.samples)} samples).", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class CJPEHierarchicalDataset(Dataset):
    """
    Hierarchical Dataset: Partitions document into 4 distinct semantic chunks (512 tokens each):
    - Chunk 0: Head (Opening Facts & Lower Court Context)
    - Chunk 1: Early Arguments & Issues (25%-35% into text)
    - Chunk 2: Legal Analysis & Precedents (65%-75% into text)
    - Chunk 3: Tail Holding & Ratio Decidendi (Final 512 tokens)
    """
    def __init__(self, data_list: List[Dict[str, Any]], tokenizer, chunk_len: int = 512, is_test: bool = False):
        self.samples = []
        self.is_test = is_test

        print(f"Tokenizing {len(data_list)} hierarchical examples (4 chunks x {chunk_len} tokens)...", flush=True)
        t0 = time.time()

        for item in data_list:
            text = " ".join(item["text"].split())
            total_len = len(text)
            
            # Slice 4 text regions
            if total_len <= 3000:
                c0 = text
                c1 = text
                c2 = text
                c3 = text
            else:
                c0 = text[:2500]
                q1 = int(total_len * 0.25)
                c1 = text[q1:q1 + 2500]
                q2 = int(total_len * 0.65)
                c2 = text[q2:q2 + 2500]
                c3 = text[-2500:]

            chunks_text = [c0, c1, c2, c3]
            enc = tokenizer(
                chunks_text,
                truncation=True,
                max_length=chunk_len,
                padding="max_length",
                return_tensors="pt"
            )

            label = int(item["label"]) if not is_test and "label" in item and item["label"] is not None else -100
            self.samples.append({
                "id": item["id"],
                "input_ids": enc["input_ids"],          # shape: [4, chunk_len]
                "attention_mask": enc["attention_mask"],  # shape: [4, chunk_len]
                "label": label
            })
        print(f"Hierarchical tokenization complete in {time.time() - t0:.2f}s ({len(self.samples)} samples).", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_head_tail(batch):
    return {
        "id": [x["id"] for x in batch],
        "input_ids": torch.stack([x["input_ids"] for x in batch]),
        "attention_mask": torch.stack([x["attention_mask"] for x in batch]),
        "label": torch.tensor([x["label"] for x in batch], dtype=torch.long)
    }


def collate_hierarchical(batch):
    return {
        "id": [x["id"] for x in batch],
        "input_ids": torch.stack([x["input_ids"] for x in batch]),          # [B, 4, chunk_len]
        "attention_mask": torch.stack([x["attention_mask"] for x in batch]),  # [B, 4, chunk_len]
        "label": torch.tensor([x["label"] for x in batch], dtype=torch.long)
    }


# ==============================================================================
# Model Architectures & Adaptation Modules
# ==============================================================================

class LLaMAForCJPE(nn.Module):
    """
    Standard CJPE Model with LLaMA Backbone & Attention-Weighted Pooling Head.
    """
    def __init__(self, llama_model: LlamaModel, hidden_size: int = 960, dropout: float = 0.2):
        super().__init__()
        self.llama = llama_model
        dtype = next(llama_model.parameters()).dtype
        self.dropout = nn.Dropout(dropout)
        self.attn_pool = nn.Linear(hidden_size, 1, dtype=dtype)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256, dtype=dtype),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2, dtype=dtype)
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: Optional[torch.Tensor] = None):
        dtype = next(self.llama.parameters()).dtype
        mask_4d = create_bidirectional_mask(attention_mask, dtype)
        outputs = self.llama(input_ids=input_ids, attention_mask=mask_4d)
        seq_emb = outputs.last_hidden_state  # [B, S, D]

        # Attention-weighted pooling across tokens
        attn_scores = self.attn_pool(seq_emb).squeeze(-1)  # [B, S]
        mask_float = attention_mask.to(dtype=attn_scores.dtype)
        attn_scores = attn_scores + (1.0 - mask_float) * -1e4
        weights = F.softmax(attn_scores, dim=-1).unsqueeze(-1)  # [B, S, 1]
        pooled = torch.sum(seq_emb * weights, dim=1)           # [B, D]

        pooled = self.dropout(pooled)
        logits = self.classifier(pooled).float()               # [B, 2]

        loss = None
        if labels is not None and (labels >= 0).any():
            loss = F.cross_entropy(logits, labels, ignore_index=-100)
        return {"loss": loss, "logits": logits}


class LoRMALinear(nn.Module):
    """
    Compulsory LoRMA (Low-Rank Multiplicative Adaptation, Bihany et al., ACL Findings 2025).
    Formula: y_adapted = (I + alpha/r * B * A) * (W_0 * x)
    """
    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / r
        d_out = base_linear.out_features
        dtype = next(base_linear.parameters()).dtype
        dev = next(base_linear.parameters()).device
        self.lorma_A = nn.Parameter(torch.empty(r, d_out, dtype=dtype, device=dev))
        self.lorma_B = nn.Parameter(torch.zeros(d_out, r, dtype=dtype, device=dev))
        nn.init.kaiming_uniform_(self.lorma_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base_linear(x)
        delta_y = F.linear(F.linear(y, self.lorma_A), self.lorma_B) * self.scaling
        return y + delta_y


class LoRALinear(nn.Module):
    """
    Standard Additive LoRA (Hu et al., ICLR 2022).
    Formula: h = W_0 * x + (alpha/r) * B(A(x))
    """
    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / r
        d_in = base_linear.in_features
        d_out = base_linear.out_features
        dtype = next(base_linear.parameters()).dtype
        dev = next(base_linear.parameters()).device
        self.lora_A = nn.Parameter(torch.empty(r, d_in, dtype=dtype, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r, dtype=dtype, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


class RSLoRALinear(nn.Module):
    """
    Rank-Stabilized LoRA (rsLoRA, Dam et al., 2023).
    Formula: h = W_0 * x + (alpha / sqrt(r)) * B(A(x))
    """
    def __init__(self, base_linear: nn.Linear, r: int = 32, alpha: float = 16.0):
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / math.sqrt(r)
        d_in = base_linear.in_features
        d_out = base_linear.out_features
        dtype = next(base_linear.parameters()).dtype
        dev = next(base_linear.parameters()).device
        self.lora_A = nn.Parameter(torch.empty(r, d_in, dtype=dtype, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r, dtype=dtype, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


def apply_lorma_to_model(model: LLaMAForCJPE, r: int = 16, alpha: float = 32.0):
    for layer in model.llama.layers:
        layer.self_attn.q_proj = LoRMALinear(layer.self_attn.q_proj, r=r, alpha=alpha)
        layer.self_attn.v_proj = LoRMALinear(layer.self_attn.v_proj, r=r, alpha=alpha)


def apply_lora_to_model(model: LLaMAForCJPE, r: int = 16, alpha: float = 32.0):
    for layer in model.llama.layers:
        layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, r=r, alpha=alpha)
        layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, r=r, alpha=alpha)


def apply_rslora_to_model(model: LLaMAForCJPE, r: int = 32, alpha: float = 16.0):
    for layer in model.llama.layers:
        layer.self_attn.q_proj = RSLoRALinear(layer.self_attn.q_proj, r=r, alpha=alpha)
        layer.self_attn.v_proj = RSLoRALinear(layer.self_attn.v_proj, r=r, alpha=alpha)


# ==============================================================================
# Exp 4: Mandatory Knowledge Distillation
# ==============================================================================

class CompactStudentLLaMAForCJPE(nn.Module):
    """
    Compact 4-Layer Student Model for Knowledge Distillation (78% Parameter Compression).
    Hidden dim: 512, Heads: 8, Intermediate: 1536, Vocab: 50257.
    """
    def __init__(self, vocab_size: int = 50257, dropout: float = 0.2):
        super().__init__()
        config = LlamaConfig(
            vocab_size=vocab_size,
            hidden_size=512,
            intermediate_size=1536,
            num_hidden_layers=4,
            num_attention_heads=8,
            max_position_embeddings=2048,
            rms_norm_eps=1e-6
        )
        self.llama = LlamaModel(config).to(dtype=TORCH_DTYPE)
        self.dropout = nn.Dropout(dropout)
        self.attn_pool = nn.Linear(512, 1, dtype=TORCH_DTYPE)
        self.classifier = nn.Sequential(
            nn.Linear(512, 128, dtype=TORCH_DTYPE),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2, dtype=TORCH_DTYPE)
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: Optional[torch.Tensor] = None):
        dtype = next(self.llama.parameters()).dtype
        mask_4d = create_bidirectional_mask(attention_mask, dtype)
        outputs = self.llama(input_ids=input_ids, attention_mask=mask_4d)
        seq_emb = outputs.last_hidden_state

        attn_scores = self.attn_pool(seq_emb).squeeze(-1)
        mask_float = attention_mask.to(dtype=attn_scores.dtype)
        attn_scores = attn_scores + (1.0 - mask_float) * -1e4
        weights = F.softmax(attn_scores, dim=-1).unsqueeze(-1)
        pooled = torch.sum(seq_emb * weights, dim=1)

        pooled = self.dropout(pooled)
        logits = self.classifier(pooled).float()

        loss = None
        if labels is not None and (labels >= 0).any():
            loss = F.cross_entropy(logits, labels, ignore_index=-100)
        return {"loss": loss, "logits": logits}


class DistillationLoss(nn.Module):
    def __init__(self, temperature: float = 2.0, alpha_kd: float = 0.5):
        super().__init__()
        self.t = temperature
        self.alpha = alpha_kd
        self.ce = nn.CrossEntropyLoss(ignore_index=-100)
        self.kl = nn.KLDivLoss(reduction="batchmean")

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        s_logits_f = student_logits.float()
        t_logits_f = teacher_logits.float()
        ce_loss = self.ce(s_logits_f, labels)
        s_log_p = F.log_softmax(s_logits_f / self.t, dim=-1)
        t_p = F.softmax(t_logits_f / self.t, dim=-1)
        kl_loss = self.kl(s_log_p, t_p) * (self.t ** 2)
        return (1.0 - self.alpha) * ce_loss + self.alpha * kl_loss


# ==============================================================================
# Exp 5: Hierarchical Chunk Attention Pooling Model
# ==============================================================================

class HierarchicalLLaMAForCJPE(nn.Module):
    """
    Hierarchical Long-Document CJPE Model:
    Encodes 4 chunks x 512 tokens with shared LLaMA backbone.
    Cross-Chunk Attention Pooling layer dynamically weights segments to form document embedding.
    """
    def __init__(self, llama_model: LlamaModel, hidden_size: int = 960, dropout: float = 0.2):
        super().__init__()
        self.llama = llama_model
        self.hidden_size = hidden_size
        dtype = next(llama_model.parameters()).dtype
        self.dropout = nn.Dropout(dropout)
        
        # Intra-chunk token pooling
        self.token_attn = nn.Linear(hidden_size, 1, dtype=dtype)
        
        # Cross-chunk document pooling
        self.chunk_attn_w = nn.Linear(hidden_size, 128, dtype=dtype)
        self.chunk_attn_v = nn.Linear(128, 1, bias=False, dtype=dtype)
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256, dtype=dtype),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2, dtype=dtype)
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: Optional[torch.Tensor] = None):
        # input_ids: [B, num_chunks, chunk_len] = [B, 4, 512]
        B, K, S = input_ids.shape
        flat_input_ids = input_ids.view(B * K, S)
        flat_mask = attention_mask.view(B * K, S)

        dtype = next(self.llama.parameters()).dtype
        mask_4d = create_bidirectional_mask(flat_mask, dtype)
        outputs = self.llama(input_ids=flat_input_ids, attention_mask=mask_4d)
        seq_emb = outputs.last_hidden_state  # [B*K, S, D]

        # Intra-chunk pooling
        t_scores = self.token_attn(seq_emb).squeeze(-1)  # [B*K, S]
        m_float = flat_mask.to(dtype=t_scores.dtype)
        t_scores = t_scores + (1.0 - m_float) * -1e4
        t_weights = F.softmax(t_scores, dim=-1).unsqueeze(-1)
        chunk_embs = torch.sum(seq_emb * t_weights, dim=1)  # [B*K, D]
        chunk_embs = chunk_embs.view(B, K, self.hidden_size)  # [B, K, D]

        # Cross-chunk attention pooling
        u = torch.tanh(self.chunk_attn_w(chunk_embs))        # [B, K, 128]
        c_scores = self.chunk_attn_v(u).squeeze(-1)          # [B, K]
        c_weights = F.softmax(c_scores, dim=-1).unsqueeze(-1) # [B, K, 1]
        doc_emb = torch.sum(chunk_embs * c_weights, dim=1)   # [B, D]

        doc_emb = self.dropout(doc_emb)
        logits = self.classifier(doc_emb).float()            # [B, 2]

        loss = None
        if labels is not None and (labels >= 0).any():
            loss = F.cross_entropy(logits, labels, ignore_index=-100)
        return {"loss": loss, "logits": logits}


# ==============================================================================
# Helper Functions: Training, Evaluation & Packaging
# ==============================================================================

def train_cjpe_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 2,
    lr: float = 3e-4,
    device: torch.device = device,
    model_name: str = "model"
) -> Dict[str, Any]:
    model.to(device=device, dtype=TORCH_DTYPE)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    num_trainable = sum(p.numel() for p in trainable_params)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n--- Training {model_name} ---")
    print(f"Trainable Parameters: {num_trainable:,} / {total_params:,} ({num_trainable / total_params * 100:.2f}%)")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    best_val_f1 = -1.0
    best_threshold = 0.5
    best_metrics = {}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        t0 = time.time()
        for step, batch in enumerate(train_loader):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(train_loader))
        val_res = evaluate_model(model, val_loader, device=device)
        print(f"Epoch {epoch}/{epochs} [{time.time() - t0:.1f}s] - Loss: {avg_loss:.4f} | Dev Macro-F1: {val_res['macro_f1']:.4f} (P: {val_res['macro_p']:.4f}, R: {val_res['macro_r']:.4f})")

        if val_res["macro_f1"] > best_val_f1:
            best_val_f1 = val_res["macro_f1"]
            best_threshold = val_res["best_threshold"]
            best_metrics = val_res

    print(f"Best Dev Macro-F1 for {model_name}: {best_val_f1:.4f} at threshold {best_threshold:.2f}")
    return {"best_f1": best_val_f1, "best_threshold": best_threshold, "metrics": best_metrics}


def evaluate_model(model: nn.Module, data_loader: DataLoader, device: torch.device = device) -> Dict[str, Any]:
    model.eval()
    all_preds_prob = []
    all_golds = []
    all_ids = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs["logits"]
            probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            
            all_preds_prob.extend(probs)
            all_golds.extend(batch["label"].numpy())
            all_ids.extend(batch["id"])

    all_preds_prob = np.array(all_preds_prob)
    all_golds = np.array(all_golds)

    # Search best threshold in range [0.35, 0.65] on dev set
    best_th = 0.50
    best_f1 = 0.0
    for th in np.arange(0.35, 0.65, 0.02):
        binary_pred = (all_preds_prob >= th).astype(int)
        f1 = f1_score(all_golds, binary_pred, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = th

    final_pred = (all_preds_prob >= best_th).astype(int)
    macro_f1 = f1_score(all_golds, final_pred, average="macro", zero_division=0)
    macro_p = precision_score(all_golds, final_pred, average="macro", zero_division=0)
    macro_r = recall_score(all_golds, final_pred, average="macro", zero_division=0)

    return {
        "macro_f1": float(macro_f1),
        "macro_p": float(macro_p),
        "macro_r": float(macro_r),
        "best_threshold": float(best_th),
        "probs": all_preds_prob,
        "ids": all_ids
    }


def predict_test_set(
    model: nn.Module,
    test_loader: DataLoader,
    threshold: float = 0.50,
    device: torch.device = device
) -> List[Dict[str, Any]]:
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = F.softmax(outputs["logits"], dim=-1)[:, 1].cpu().numpy()
            batch_ids = batch["id"]

            for cid, prob in zip(batch_ids, probs):
                pred_label = 1 if prob >= threshold else 0
                predictions.append({
                    "id": cid,
                    "pred": int(pred_label)
                })
    return predictions


def package_submission(predictions: List[Dict[str, Any]], exp_name: str, zip_path: str):
    """
    Saves prediction.json and packages into root of ZIP archive matching CodaBench specifications.
    """
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    json_path = os.path.join(OUTPUT_DIR, f"{exp_name}_prediction.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(json_path, arcname="prediction.json")

    print(f"Packaged {len(predictions)} predictions -> {zip_path}", flush=True)


# ==============================================================================
# Main Pipeline Execution
# ==============================================================================

def main():
    print("\n" + "=" * 80)
    print("STARTING PHASE 4 COURT JUDGMENT PREDICTION (CJPE) PIPELINE")
    print("=" * 80 + "\n")

    # 1. Load Data
    print("Loading Phase 4 datasets...")
    train_path = os.path.join(DATASET_SNAPSHOT_DIR, "Train", "train.json")
    dev_path = os.path.join(DATASET_SNAPSHOT_DIR, "Train", "dev.json")
    test_path = os.path.join(DATASET_SNAPSHOT_DIR, "Test", "test.json")

    with open(train_path, "r", encoding="utf-8") as f:
        raw_train = json.load(f)
    with open(dev_path, "r", encoding="utf-8") as f:
        raw_dev = json.load(f)
    with open(test_path, "r", encoding="utf-8") as f:
        raw_test = json.load(f)

    print(f"Loaded: Train={len(raw_train)}, Dev={len(raw_dev)}, Test={len(raw_test)}")

    # Deduplicate dev set to prevent evaluation mismatch
    seen_dev = set()
    dedup_dev = []
    for item in raw_dev:
        if item["id"] not in seen_dev:
            seen_dev.add(item["id"])
            dedup_dev.append(item)
    print(f"Deduplicated Dev Set: {len(dedup_dev)} unique cases")

    # Balanced stratified training subset: 5,000 cases (2,500 class 0, 2,500 class 1)
    train_0 = [x for x in raw_train if x["label"] == 0]
    train_1 = [x for x in raw_train if x["label"] == 1]
    random.shuffle(train_0)
    random.shuffle(train_1)
    
    n_sample_per_class = 2500
    strat_train = train_0[:n_sample_per_class] + train_1[:n_sample_per_class]
    random.shuffle(strat_train)
    print(f"Prepared Balanced Training Subset: {len(strat_train)} cases (50% Class 0, 50% Class 1)")

    # 2. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_LLAMA_CHECKPOINT)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Build Head-Tail datasets
    train_ht_dataset = CJPEHeadTailDataset(strat_train, tokenizer, max_length=1024)
    dev_ht_dataset = CJPEHeadTailDataset(dedup_dev, tokenizer, max_length=1024)
    test_ht_dataset = CJPEHeadTailDataset(raw_test, tokenizer, max_length=1024, is_test=True)

    batch_size = 4
    train_ht_loader = DataLoader(train_ht_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_head_tail)
    dev_ht_loader = DataLoader(dev_ht_dataset, batch_size=8, shuffle=False, collate_fn=collate_head_tail)
    test_ht_loader = DataLoader(test_ht_dataset, batch_size=8, shuffle=False, collate_fn=collate_head_tail)

    results_table = []

    # ==========================================================================
    # EXPERIMENT 1: Baseline Context-Aware Partial Fine-Tuning
    # ==========================================================================
    print("\n" + "=" * 80)
    print("EXPERIMENT 1: Baseline Context-Aware Partial Fine-Tuning (Top 4 Layers)")
    print("=" * 80)
    base_llama = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
    exp1_model = LLaMAForCJPE(base_llama, hidden_size=960)
    # Freeze bottom 8 layers, unfreeze top 4 layers
    for i in range(8):
        for p in exp1_model.llama.layers[i].parameters():
            p.requires_grad = False
    for p in exp1_model.llama.embed_tokens.parameters():
        p.requires_grad = False

    exp1_res = train_cjpe_model(
        exp1_model, train_ht_loader, dev_ht_loader, epochs=2, lr=1e-4, model_name="Exp 1: Baseline Top-4 FT"
    )
    exp1_preds = predict_test_set(exp1_model, test_ht_loader, threshold=exp1_res["best_threshold"])
    exp1_zip = os.path.join(SUBMISSIONS_DIR, "submission_exp1_baseline_ft.zip")
    package_submission(exp1_preds, "exp1_baseline_ft", exp1_zip)
    results_table.append({
        "Experiment": "Exp 1: Baseline Top-4 Layers FT",
        "Dev Macro-F1": exp1_res["best_f1"],
        "Precision": exp1_res["metrics"]["macro_p"],
        "Recall": exp1_res["metrics"]["macro_r"],
        "Threshold": exp1_res["best_threshold"],
        "Archive": "submission_exp1_baseline_ft.zip"
    })
    del exp1_model, base_llama
    torch.cuda.empty_cache()

    # ==========================================================================
    # EXPERIMENT 2: Compulsory LoRMA (Low-Rank Multiplicative Adaptation)
    # ==========================================================================
    print("\n" + "=" * 80)
    print("EXPERIMENT 2: Compulsory LoRMA (ACL Findings 2025, r=16, alpha=32)")
    print("=" * 80)
    base_llama = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
    exp2_model = LLaMAForCJPE(base_llama, hidden_size=960)
    # Freeze all base parameters
    for p in exp2_model.llama.parameters():
        p.requires_grad = False
    apply_lorma_to_model(exp2_model, r=16, alpha=32.0)

    exp2_res = train_cjpe_model(
        exp2_model, train_ht_loader, dev_ht_loader, epochs=2, lr=3e-4, model_name="Exp 2: Compulsory LoRMA"
    )
    # Save checkpoint to serve as Teacher for Knowledge Distillation (Exp 4)
    exp2_ckpt_path = os.path.join(CHECKPOINTS_DIR, "exp2_lorma_teacher.pt")
    torch.save(exp2_model.state_dict(), exp2_ckpt_path)
    print(f"Saved Exp 2 LoRMA teacher checkpoint -> {exp2_ckpt_path}")

    exp2_preds = predict_test_set(exp2_model, test_ht_loader, threshold=exp2_res["best_threshold"])
    exp2_zip = os.path.join(SUBMISSIONS_DIR, "submission_exp2_compulsory_lorma.zip")
    package_submission(exp2_preds, "exp2_lorma", exp2_zip)
    results_table.append({
        "Experiment": "Exp 2: Compulsory LoRMA (r=16, alpha=32)",
        "Dev Macro-F1": exp2_res["best_f1"],
        "Precision": exp2_res["metrics"]["macro_p"],
        "Recall": exp2_res["metrics"]["macro_r"],
        "Threshold": exp2_res["best_threshold"],
        "Archive": "submission_exp2_compulsory_lorma.zip"
    })
    del exp2_model, base_llama
    torch.cuda.empty_cache()

    # ==========================================================================
    # EXPERIMENT 3: Comparative Additive LoRA
    # ==========================================================================
    print("\n" + "=" * 80)
    print("EXPERIMENT 3: Comparative Additive LoRA (Hu et al. 2022, r=16, alpha=32)")
    print("=" * 80)
    base_llama = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
    exp3_model = LLaMAForCJPE(base_llama, hidden_size=960)
    for p in exp3_model.llama.parameters():
        p.requires_grad = False
    apply_lora_to_model(exp3_model, r=16, alpha=32.0)

    exp3_res = train_cjpe_model(
        exp3_model, train_ht_loader, dev_ht_loader, epochs=2, lr=3e-4, model_name="Exp 3: Additive LoRA"
    )
    exp3_preds = predict_test_set(exp3_model, test_ht_loader, threshold=exp3_res["best_threshold"])
    exp3_zip = os.path.join(SUBMISSIONS_DIR, "submission_exp3_additive_lora.zip")
    package_submission(exp3_preds, "exp3_lora", exp3_zip)
    results_table.append({
        "Experiment": "Exp 3: Comparative Additive LoRA (r=16, alpha=32)",
        "Dev Macro-F1": exp3_res["best_f1"],
        "Precision": exp3_res["metrics"]["macro_p"],
        "Recall": exp3_res["metrics"]["macro_r"],
        "Threshold": exp3_res["best_threshold"],
        "Archive": "submission_exp3_additive_lora.zip"
    })
    del exp3_model, base_llama
    torch.cuda.empty_cache()

    # ==========================================================================
    # EXPERIMENT 4: Mandatory Knowledge Distillation (Teacher -> 4-Layer Student)
    # ==========================================================================
    print("\n" + "=" * 80)
    print("EXPERIMENT 4: Mandatory Knowledge Distillation (Teacher -> 4-Layer Student)")
    print("=" * 80)
    # Teacher model (181M params)
    base_teacher = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
    teacher = LLaMAForCJPE(base_teacher, hidden_size=960).to(device)
    apply_lorma_to_model(teacher, r=16, alpha=32.0)
    
    # Load trained teacher weights from Exp 2
    exp2_ckpt_path = os.path.join(CHECKPOINTS_DIR, "exp2_lorma_teacher.pt")
    if os.path.exists(exp2_ckpt_path):
        teacher.load_state_dict(torch.load(exp2_ckpt_path, map_location=device))
        print(f"Loaded trained teacher weights from {exp2_ckpt_path}")
    else:
        print("Warning: Exp 2 teacher checkpoint not found, using base teacher weights.")

    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()

    # Compact Student model (39.5M params, 78% compression)
    student = CompactStudentLLaMAForCJPE(vocab_size=len(tokenizer), dropout=0.2).to(device=device, dtype=TORCH_DTYPE)
    kd_loss_fn = DistillationLoss(temperature=2.0, alpha_kd=0.5)

    optimizer_s = torch.optim.AdamW(student.parameters(), lr=4e-4, weight_decay=0.01)
    sched_s = get_cosine_schedule_with_warmup(optimizer_s, num_warmup_steps=100, num_training_steps=len(train_ht_loader) * 2)

    best_s_f1 = -1.0
    best_s_th = 0.5
    best_s_metrics = {}

    for epoch in range(1, 3):
        student.train()
        total_loss = 0.0
        t0 = time.time()
        for batch in train_ht_loader:
            optimizer_s.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            with torch.no_grad():
                t_logits = teacher(input_ids=input_ids, attention_mask=attention_mask)["logits"]
            s_logits = student(input_ids=input_ids, attention_mask=attention_mask)["logits"]

            loss = kd_loss_fn(s_logits, t_logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer_s.step()
            sched_s.step()
            total_loss += loss.item()

        val_s = evaluate_model(student, dev_ht_loader, device=device)
        print(f"Student Epoch {epoch} [{time.time() - t0:.1f}s] - Loss: {total_loss / len(train_ht_loader):.4f} | Dev Macro-F1: {val_s['macro_f1']:.4f}")
        if val_s["macro_f1"] > best_s_f1:
            best_s_f1 = val_s["macro_f1"]
            best_s_th = val_s["best_threshold"]
            best_s_metrics = val_s

    exp4_preds = predict_test_set(student, test_ht_loader, threshold=best_s_th)
    exp4_zip = os.path.join(SUBMISSIONS_DIR, "submission_exp4_knowledge_distillation.zip")
    package_submission(exp4_preds, "exp4_kd", exp4_zip)
    results_table.append({
        "Experiment": "Exp 4: Mandatory Knowledge Distillation",
        "Dev Macro-F1": best_s_f1,
        "Precision": best_s_metrics["macro_p"],
        "Recall": best_s_metrics["macro_r"],
        "Threshold": best_s_th,
        "Archive": "submission_exp4_knowledge_distillation.zip"
    })
    del teacher, student, base_teacher
    torch.cuda.empty_cache()

    # ==========================================================================
    # EXPERIMENT 5: Hierarchical Chunk Attention Pooling
    # ==========================================================================
    print("\n" + "=" * 80)
    print("EXPERIMENT 5: Hierarchical Chunk Attention Pooling (4 Chunks x 512 Tokens)")
    print("=" * 80)
    train_hier_dataset = CJPEHierarchicalDataset(strat_train, tokenizer, chunk_len=512)
    dev_hier_dataset = CJPEHierarchicalDataset(dedup_dev, tokenizer, chunk_len=512)
    test_hier_dataset = CJPEHierarchicalDataset(raw_test, tokenizer, chunk_len=512, is_test=True)

    train_hier_loader = DataLoader(train_hier_dataset, batch_size=2, shuffle=True, collate_fn=collate_hierarchical)
    dev_hier_loader = DataLoader(dev_hier_dataset, batch_size=4, shuffle=False, collate_fn=collate_hierarchical)
    test_hier_loader = DataLoader(test_hier_dataset, batch_size=4, shuffle=False, collate_fn=collate_hierarchical)

    base_llama = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
    exp5_model = HierarchicalLLaMAForCJPE(base_llama, hidden_size=960)
    for p in exp5_model.llama.parameters():
        p.requires_grad = False
    # Adapt attention layers
    for layer in exp5_model.llama.layers:
        layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, r=16, alpha=32.0)
        layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, r=16, alpha=32.0)

    exp5_res = train_cjpe_model(
        exp5_model, train_hier_loader, dev_hier_loader, epochs=2, lr=2e-4, model_name="Exp 5: Hierarchical Chunk Attention"
    )
    exp5_preds = predict_test_set(exp5_model, test_hier_loader, threshold=exp5_res["best_threshold"])
    exp5_zip = os.path.join(SUBMISSIONS_DIR, "submission_exp5_hierarchical_chunk_attention.zip")
    package_submission(exp5_preds, "exp5_hier", exp5_zip)
    results_table.append({
        "Experiment": "Exp 5: Hierarchical Chunk Attention",
        "Dev Macro-F1": exp5_res["best_f1"],
        "Precision": exp5_res["metrics"]["macro_p"],
        "Recall": exp5_res["metrics"]["macro_r"],
        "Threshold": exp5_res["best_threshold"],
        "Archive": "submission_exp5_hierarchical_chunk_attention.zip"
    })
    del exp5_model, base_llama
    torch.cuda.empty_cache()

    # ==========================================================================
    # EXPERIMENT 6: rsLoRA (Rank-Stabilized LoRA, r=32, alpha=16)
    # ==========================================================================
    print("\n" + "=" * 80)
    print("EXPERIMENT 6: rsLoRA (Rank-Stabilized LoRA, r=32, alpha=16)")
    print("=" * 80)
    base_llama = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
    exp6_model = LLaMAForCJPE(base_llama, hidden_size=960)
    for p in exp6_model.llama.parameters():
        p.requires_grad = False
    apply_rslora_to_model(exp6_model, r=32, alpha=16.0)

    exp6_res = train_cjpe_model(
        exp6_model, train_ht_loader, dev_ht_loader, epochs=2, lr=3e-4, model_name="Exp 6: rsLoRA"
    )
    exp6_preds = predict_test_set(exp6_model, test_ht_loader, threshold=exp6_res["best_threshold"])
    exp6_zip = os.path.join(SUBMISSIONS_DIR, "submission_exp6_rslora.zip")
    package_submission(exp6_preds, "exp6_rslora", exp6_zip)
    results_table.append({
        "Experiment": "Exp 6: rsLoRA (r=32, alpha=16)",
        "Dev Macro-F1": exp6_res["best_f1"],
        "Precision": exp6_res["metrics"]["macro_p"],
        "Recall": exp6_res["metrics"]["macro_r"],
        "Threshold": exp6_res["best_threshold"],
        "Archive": "submission_exp6_rslora.zip"
    })
    del exp6_model, base_llama
    torch.cuda.empty_cache()

    # ==========================================================================
    # Summary & Top Submission Selection
    # ==========================================================================
    print("\n" + "=" * 80)
    print("PHASE 4 BENCHMARK EXPERIMENT RESULTS SUMMARY")
    print("=" * 80)
    print(f"{'Experiment':<42} | {'Dev Macro-F1':<12} | {'Precision':<10} | {'Recall':<8} | {'Archive'}")
    print("-" * 105)
    for row in results_table:
        print(f"{row['Experiment']:<42} | {row['Dev Macro-F1']:<12.4f} | {row['Precision']:<10.4f} | {row['Recall']:<8.4f} | {row['Archive']}")

    # Find best model
    best_exp = max(results_table, key=lambda x: x["Dev Macro-F1"])
    print("\n" + "=" * 80)
    print(f"TOP MODEL: {best_exp['Experiment']} (Dev Macro-F1: {best_exp['Dev Macro-F1']:.4f})")
    print("=" * 80)

    top_zip_src = os.path.join(SUBMISSIONS_DIR, best_exp["Archive"])
    root_submission = "./submission.zip"
    shutil.copyfile(top_zip_src, root_submission)
    print(f"Copied top submission {best_exp['Archive']} to {root_submission} at repository root.")

    # ==========================================================================
    # Verification with eval_scripts/evaluate_phase4.py
    # ==========================================================================
    print("\n" + "=" * 80)
    print("VERIFYING SUBMISSIONS WITH EVAL_SCRIPTS/EVALUATE_PHASE4.PY")
    print("=" * 80)
    import subprocess
    test_truth_path = "cs781_phase4_output/local_eval/test_truth.json"
    for row in results_table:
        archive_path = os.path.join(SUBMISSIONS_DIR, row["Archive"])
        # Extract prediction.json to a temp path for evaluation
        with zipfile.ZipFile(archive_path, "r") as zf:
            pred_data = json.loads(zf.read("prediction.json").decode("utf-8"))
        
        temp_pred_path = os.path.join(OUTPUT_DIR, "temp_eval_pred.json")
        with open(temp_pred_path, "w", encoding="utf-8") as f:
            json.dump(pred_data, f)

        cmd = [
            sys.executable, "eval_scripts/evaluate_phase4.py",
            "--truth", test_truth_path,
            "--prediction", temp_pred_path
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            lines = res.stdout.strip().split("\n")
            print(f"[{row['Archive']}] Verified successfully:")
            for l in lines:
                print(f"    {l}")
        else:
            print(f"[{row['Archive']}] Verification ERROR: {res.stderr}")

    if os.path.exists(os.path.join(OUTPUT_DIR, "temp_eval_pred.json")):
        os.remove(os.path.join(OUTPUT_DIR, "temp_eval_pred.json"))

    # Save results json
    summary_path = os.path.join(OUTPUT_DIR, "phase4_experiment_results.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results_table, f, indent=2)
    print(f"\nResults summary saved to {summary_path}")


if __name__ == "__main__":
    main()


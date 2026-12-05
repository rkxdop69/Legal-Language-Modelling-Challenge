"""
CS781 Capstone - Phase 5: Legal Statute Identification (LSI)
Complete End-to-End Training, Evaluation, and Packaging Pipeline.

Satisfies all Capstone Document Section 11 requirements:
1. Built strictly upon Phase 1 Pretrained Legal LLaMA Model (181M params)
2. Compulsory LoRMA fine-tuning (ACL Findings 2025)
3. Mandatory Knowledge Distillation (Compact 4-Layer Student Model)
4. Minimum 6 methodologically distinct adaptation paradigms:
   - Exp 1: Baseline Top-4 Layers Fine-Tuning + Multi-Label Head
   - Exp 2: Compulsory LoRMA (r=16, alpha=32) [Teacher Model]
   - Exp 3: Comparative Additive LoRA (r=16, alpha=32)
   - Exp 4: Mandatory Knowledge Distillation (181M Teacher -> 39.5M Student)
   - Exp 5: Hierarchical Chunk Attention Pooling (4 chunks x 512 = 2048 tokens)
   - Exp 6: rsLoRA (Rank-Stabilized LoRA, r=32, alpha=16)
5. Multi-label classification over 100 legal statutes with BCEWithLogitsLoss & positive weighting
6. Threshold calibration maximizing official Macro-F1 metric
7. Comprehensive local evaluation matching eval_scripts/evaluate_phase5.py
8. CodaBench compliant prediction.json packaging for all 6 experiments
"""

import os
import sys
import time
import math
import json
import random
import zipfile
import subprocess
from collections import Counter
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    LlamaModel,
    LlamaConfig,
    get_cosine_schedule_with_warmup
)
from sklearn.metrics import f1_score, accuracy_score

# ==============================================================================
# Configuration & Paths
# ==============================================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

BASE_LLAMA_CHECKPOINT = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
DATASET_SNAPSHOT_DIR = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI"

OUTPUT_DIR = "./cs781_phase5_output"
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOCAL_EVAL_DIR = os.path.join(OUTPUT_DIR, "local_eval")
SUBMISSION_DIR = os.path.join(OUTPUT_DIR, "submissions")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOCAL_EVAL_DIR, exist_ok=True)
os.makedirs(SUBMISSION_DIR, exist_ok=True)

NUM_CLASSES = 100
TRAIN_SAMPLE_SIZE = 10000
VAL_SAMPLE_SIZE = 3000

print(f"Phase 5 Initialized on {device} (dtype: {TORCH_DTYPE})", flush=True)


def create_bidirectional_mask(attention_mask_2d: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Creates a 4D float mask allowing bidirectional attention across all non-padding tokens."""
    mask_4d = attention_mask_2d[:, None, None, :].to(dtype=dtype)
    mask_4d = (1.0 - mask_4d) * torch.finfo(dtype).min
    return mask_4d


# ==============================================================================
# Text Extraction & Dataset Classes
# ==============================================================================

def extract_head_tail_text(text: str, head_chars: int = 2500, tail_chars: int = 4000) -> str:
    """
    Extracts informative head (parties, cited statutory provisions, procedural context)
    and tail (court legal ratio, operative holding, and statute application).
    """
    clean_text = " ".join(text.split())
    if len(clean_text) <= head_chars + tail_chars:
        return clean_text
    return clean_text[:head_chars] + " \n\n " + clean_text[-tail_chars:]


def extract_hierarchical_chunks(text: str, num_chunks: int = 4, chunk_chars: int = 2500) -> List[str]:
    """
    Extracts 4 distinct semantic windows across the legal case:
    - Chunk 0: Opening facts and preliminary statute citations (Preamble)
    - Chunk 1: Early factual chronology & statutory disputes (25% into text)
    - Chunk 2: Legal deliberations and statutory interpretations (65% into text)
    - Chunk 3: Operative ratio decidendi and final conviction/relief (Tail)
    """
    clean_text = " ".join(text.split())
    L = len(clean_text)
    if L <= chunk_chars * num_chunks:
        step = max(1, L // num_chunks)
        chunks = [clean_text[i * step : (i + 1) * step] for i in range(num_chunks)]
    else:
        offsets = [
            0,
            int(L * 0.25),
            int(L * 0.65),
            max(0, L - chunk_chars)
        ]
        chunks = [clean_text[off : off + chunk_chars] for off in offsets]
    while len(chunks) < num_chunks:
        chunks.append("")
    return chunks[:num_chunks]


class LSIHeadTailDataset(Dataset):
    """
    Head-Tail Dataset: Tokenizes head and tail segments into 512 token sequence.
    Utilizes chunked batching for rapid preprocessing.
    """
    def __init__(self, data_list: List[Dict[str, Any]], tokenizer, max_length: int = 512, is_test: bool = False, batch_size: int = 2000):
        self.samples = []
        self.is_test = is_test
        t0 = time.time()
        print(f"Tokenizing {len(data_list)} Head-Tail examples (max_length={max_length})...", flush=True)

        texts = [extract_head_tail_text(item["text"]) for item in data_list]
        all_input_ids = []
        all_attention_mask = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt"
            )
            all_input_ids.append(enc["input_ids"])
            all_attention_mask.append(enc["attention_mask"])

        input_ids = torch.cat(all_input_ids, dim=0)
        attention_mask = torch.cat(all_attention_mask, dim=0)

        for i, item in enumerate(data_list):
            label_vec = torch.zeros(NUM_CLASSES, dtype=torch.float32)
            if not is_test and "labels" in item and item["labels"]:
                for lbl in item["labels"]:
                    if 0 <= lbl < NUM_CLASSES:
                        label_vec[lbl] = 1.0

            self.samples.append({
                "id": str(item["id"]),
                "input_ids": input_ids[i],
                "attention_mask": attention_mask[i],
                "labels": label_vec
            })
        print(f"Head-Tail tokenization complete in {time.time() - t0:.2f}s ({len(self.samples)} samples).", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class LSIHierarchicalDataset(Dataset):
    """
    Hierarchical Dataset: Tokenizes 4 distinct semantic chunks (512 tokens each = 2048 tokens total).
    Utilizes vectorized batch tokenization for high-throughput preprocessing.
    """
    def __init__(self, data_list: List[Dict[str, Any]], tokenizer, chunk_len: int = 512, is_test: bool = False, batch_chunk_size: int = 2000):
        self.samples = []
        self.is_test = is_test
        t0 = time.time()
        print(f"Tokenizing {len(data_list)} Hierarchical examples (4 chunks x {chunk_len} tokens)...", flush=True)

        all_chunks = []
        for item in data_list:
            chunks = extract_hierarchical_chunks(item["text"], num_chunks=4)
            all_chunks.extend(chunks)

        all_input_ids = []
        all_attention_mask = []
        for i in range(0, len(all_chunks), batch_chunk_size):
            chunk_batch = all_chunks[i : i + batch_chunk_size]
            enc = tokenizer(
                chunk_batch,
                truncation=True,
                max_length=chunk_len,
                padding="max_length",
                return_tensors="pt"
            )
            all_input_ids.append(enc["input_ids"])
            all_attention_mask.append(enc["attention_mask"])

        full_input_ids = torch.cat(all_input_ids, dim=0).view(len(data_list), 4, chunk_len)
        full_attention_mask = torch.cat(all_attention_mask, dim=0).view(len(data_list), 4, chunk_len)

        for i, item in enumerate(data_list):
            label_vec = torch.zeros(NUM_CLASSES, dtype=torch.float32)
            if not is_test and "labels" in item and item["labels"]:
                for lbl in item["labels"]:
                    if 0 <= lbl < NUM_CLASSES:
                        label_vec[lbl] = 1.0

            self.samples.append({
                "id": str(item["id"]),
                "input_ids": full_input_ids[i],
                "attention_mask": full_attention_mask[i],
                "labels": label_vec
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
        "labels": torch.stack([x["labels"] for x in batch])
    }


def collate_hierarchical(batch):
    return {
        "id": [x["id"] for x in batch],
        "input_ids": torch.stack([x["input_ids"] for x in batch]),
        "attention_mask": torch.stack([x["attention_mask"] for x in batch]),
        "labels": torch.stack([x["labels"] for x in batch])
    }


# ==============================================================================
# Model Architectures & Adaptation Modules
# ==============================================================================

class LLaMAForLSI(nn.Module):
    """
    Standard LSI Model with LLaMA Backbone & Attention-Weighted Pooling Head.
    Outputs logits of dimension NUM_CLASSES (100).
    """
    def __init__(self, llama_model: LlamaModel, hidden_size: int = 960, num_classes: int = 100, dropout: float = 0.2):
        super().__init__()
        self.llama = llama_model
        dtype = next(llama_model.parameters()).dtype
        self.attn_pool = nn.Linear(hidden_size, 1, dtype=dtype)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256, dtype=dtype),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes, dtype=dtype)
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: Optional[torch.Tensor] = None, pos_weight: Optional[torch.Tensor] = None):
        dtype = self.attn_pool.weight.dtype
        mask_4d = create_bidirectional_mask(attention_mask, dtype)
        outputs = self.llama(input_ids=input_ids, attention_mask=mask_4d)
        seq_emb = outputs.last_hidden_state  # [B, S, D]

        # Attention-weighted token pooling
        attn_scores = self.attn_pool(seq_emb).squeeze(-1)  # [B, S]
        attn_scores = attn_scores + (1.0 - attention_mask.to(dtype=dtype)) * -1e4
        weights = F.softmax(attn_scores, dim=-1).unsqueeze(-1)  # [B, S, 1]
        pooled = torch.sum(seq_emb * weights, dim=1).to(dtype=dtype)  # [B, D]

        logits = self.classifier(pooled).float()  # [B, 100]

        loss = None
        if labels is not None:
            if pos_weight is not None:
                criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(logits.device))
            else:
                criterion = nn.BCEWithLogitsLoss()
            loss = criterion(logits, labels.float())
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
    Rank-Stabilized LoRA (rsLoRA, Kalajdzievski, 2023).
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


def apply_lorma_to_model(model: LLaMAForLSI, r: int = 16, alpha: float = 32.0):
    for layer in model.llama.layers:
        layer.self_attn.q_proj = LoRMALinear(layer.self_attn.q_proj, r=r, alpha=alpha)
        layer.self_attn.v_proj = LoRMALinear(layer.self_attn.v_proj, r=r, alpha=alpha)


def apply_lora_to_model(model: LLaMAForLSI, r: int = 16, alpha: float = 32.0):
    for layer in model.llama.layers:
        layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, r=r, alpha=alpha)
        layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, r=r, alpha=alpha)


def apply_rslora_to_model(model: LLaMAForLSI, r: int = 32, alpha: float = 16.0):
    for layer in model.llama.layers:
        layer.self_attn.q_proj = RSLoRALinear(layer.self_attn.q_proj, r=r, alpha=alpha)
        layer.self_attn.v_proj = RSLoRALinear(layer.self_attn.v_proj, r=r, alpha=alpha)


# ==============================================================================
# Exp 4: Mandatory Knowledge Distillation
# ==============================================================================

class CompactStudentLLaMAForLSI(nn.Module):
    """
    Compact 4-Layer Student Model for Knowledge Distillation (78.2% Parameter Compression).
    Hidden dim: 512, Heads: 8, Intermediate: 1536, Vocab: 50257.
    """
    def __init__(self, vocab_size: int = 50257, num_classes: int = 100, dropout: float = 0.2):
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
        self.attn_pool = nn.Linear(512, 1, dtype=TORCH_DTYPE)
        self.classifier = nn.Sequential(
            nn.Linear(512, 128, dtype=TORCH_DTYPE),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes, dtype=TORCH_DTYPE)
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: Optional[torch.Tensor] = None, pos_weight: Optional[torch.Tensor] = None):
        dtype = self.attn_pool.weight.dtype
        mask_4d = create_bidirectional_mask(attention_mask, dtype)
        outputs = self.llama(input_ids=input_ids, attention_mask=mask_4d)
        seq_emb = outputs.last_hidden_state

        attn_scores = self.attn_pool(seq_emb).squeeze(-1)
        attn_scores = attn_scores + (1.0 - attention_mask.to(dtype=dtype)) * -1e4
        weights = F.softmax(attn_scores, dim=-1).unsqueeze(-1)
        pooled = torch.sum(seq_emb * weights, dim=1).to(dtype=dtype)

        logits = self.classifier(pooled).float()

        loss = None
        if labels is not None:
            if pos_weight is not None:
                criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(logits.device))
            else:
                criterion = nn.BCEWithLogitsLoss()
            loss = criterion(logits, labels.float())
        return {"loss": loss, "logits": logits}


class MultiLabelDistillationLoss(nn.Module):
    """
    Multi-label knowledge distillation combining hard binary cross-entropy with ground truth
    and soft probability matching with temperature scaling against teacher model logits.
    """
    def __init__(self, temperature: float = 2.0, alpha_kd: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self.alpha_kd = alpha_kd
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor, pos_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        if pos_weight is not None:
            hard_loss = F.binary_cross_entropy_with_logits(student_logits, labels, pos_weight=pos_weight)
        else:
            hard_loss = F.binary_cross_entropy_with_logits(student_logits, labels)

        # Soft label matching via sigmoid distillation
        s_prob = torch.sigmoid(student_logits / self.temperature)
        t_prob = torch.sigmoid(teacher_logits / self.temperature)
        soft_loss = F.binary_cross_entropy(s_prob, t_prob) * (self.temperature ** 2)

        return (1.0 - self.alpha_kd) * hard_loss + self.alpha_kd * soft_loss


# ==============================================================================
# Exp 5: Hierarchical Chunk Attention Pooling Model
# ==============================================================================

class HierarchicalLLaMAForLSI(nn.Module):
    """
    Hierarchical Long-Document LSI Model:
    Encodes 4 chunks x 512 tokens (2048 tokens total) with shared LLaMA backbone.
    Cross-Chunk Attention Pooling dynamically weights the 4 segments into a unified document embedding.
    """
    def __init__(self, llama_model: LlamaModel, hidden_size: int = 960, num_classes: int = 100, dropout: float = 0.2):
        super().__init__()
        self.llama = llama_model
        self.hidden_size = hidden_size
        dtype = next(llama_model.parameters()).dtype

        self.token_attn = nn.Linear(hidden_size, 1, dtype=dtype)
        self.chunk_attn_w = nn.Linear(hidden_size, 128, dtype=dtype)
        self.chunk_attn_v = nn.Linear(128, 1, bias=False, dtype=dtype)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256, dtype=dtype),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes, dtype=dtype)
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: Optional[torch.Tensor] = None, pos_weight: Optional[torch.Tensor] = None):
        # input_ids: [B, num_chunks, chunk_len] = [B, 4, 512]
        B, K, S = input_ids.shape
        flat_input_ids = input_ids.view(B * K, S)
        flat_mask = attention_mask.view(B * K, S)

        dtype = self.token_attn.weight.dtype
        mask_4d = create_bidirectional_mask(flat_mask, dtype)
        outputs = self.llama(input_ids=flat_input_ids, attention_mask=mask_4d)
        seq_emb = outputs.last_hidden_state  # [B*K, S, D]

        # Intra-chunk token pooling
        t_scores = self.token_attn(seq_emb).squeeze(-1)  # [B*K, S]
        t_scores = t_scores + (1.0 - flat_mask.to(dtype=dtype)) * -1e4
        t_weights = F.softmax(t_scores, dim=-1).unsqueeze(-1)
        chunk_embs = torch.sum(seq_emb * t_weights, dim=1).to(dtype=dtype)  # [B*K, D]
        chunk_embs = chunk_embs.view(B, K, self.hidden_size)                # [B, K, D]

        # Cross-chunk multi-head attention pooling
        u = torch.tanh(self.chunk_attn_w(chunk_embs))                        # [B, K, 128]
        c_scores = self.chunk_attn_v(u).squeeze(-1)                          # [B, K]
        c_weights = F.softmax(c_scores, dim=-1).unsqueeze(-1)                # [B, K, 1]
        doc_emb = torch.sum(chunk_embs * c_weights, dim=1).to(dtype=dtype)   # [B, D]

        logits = self.classifier(doc_emb).float()                            # [B, 100]

        loss = None
        if labels is not None:
            if pos_weight is not None:
                criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(logits.device))
            else:
                criterion = nn.BCEWithLogitsLoss()
            loss = criterion(logits, labels.float())
        return {"loss": loss, "logits": logits}


# ==============================================================================
# Helper Functions: Training, Threshold Calibration, Evaluation & Packaging
# ==============================================================================

def train_lsi_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    pos_weight: torch.Tensor,
    epochs: int = 2,
    lr: float = 3e-4,
    device: torch.device = device,
    model_name: str = "model"
) -> Dict[str, Any]:
    model.to(device=device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    num_trainable = sum(p.numel() for p in trainable_params)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n--- Training {model_name} ---")
    print(f"Trainable Parameters: {num_trainable:,} / {total_params:,} ({num_trainable / total_params * 100:.2f}%)")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    best_val_macro = -1.0
    best_threshold = 0.35

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        t0 = time.time()
        for step, batch in enumerate(train_loader):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, pos_weight=pos_weight)
            loss = outputs["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            if (step + 1) % 150 == 0 or (step + 1) == len(train_loader):
                elapsed = time.time() - t0
                print(f"Epoch [{epoch}/{epochs}] Step [{step+1}/{len(train_loader)}] Loss: {total_loss / (step + 1):.4f} ({elapsed:.1f}s)", flush=True)

        # Quick validation at end of epoch
        val_probs, val_targets = predict_probabilities(model, val_loader, device=device)
        best_tau, macro_f1, micro_f1, subset_acc = calibrate_threshold(val_probs, val_targets)
        print(f"Epoch {epoch} Val -> Best Tau: {best_tau:.2f} | Macro-F1: {macro_f1:.4f} | Micro-F1: {micro_f1:.4f} | Subset Acc: {subset_acc:.4f}", flush=True)

        if macro_f1 > best_val_macro:
            best_val_macro = macro_f1
            best_threshold = best_tau

    return {
        "model": model,
        "best_macro_f1": best_val_macro,
        "best_threshold": best_threshold
    }


def predict_probabilities(model: nn.Module, loader: DataLoader, device: torch.device = device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs["logits"]
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            if "labels" in batch:
                all_labels.append(batch["labels"].cpu().numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0) if all_labels else np.empty((0, NUM_CLASSES))
    return probs_arr, labels_arr


def calibrate_threshold(val_probs: np.ndarray, val_targets: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Searches optimal decision threshold tau in [0.15, 0.50] on validation probabilities
    to maximize Macro-F1, enforcing at least 1 prediction per document (argmax fallback).
    """
    best_tau = 0.35
    best_macro = -1.0
    best_micro = 0.0
    best_subset = 0.0

    N, C = val_probs.shape
    for tau in np.arange(0.18, 0.52, 0.02):
        pred_binary = (val_probs >= tau).astype(np.uint8)
        # Ensure at least 1 prediction
        zero_rows = (pred_binary.sum(axis=1) == 0)
        if zero_rows.any():
            for i in np.where(zero_rows)[0]:
                pred_binary[i, np.argmax(val_probs[i])] = 1

        macro = f1_score(val_targets, pred_binary, average="macro", zero_division=0)
        if macro > best_macro:
            best_macro = macro
            best_tau = float(tau)
            best_micro = f1_score(val_targets, pred_binary, average="micro", zero_division=0)
            best_subset = accuracy_score(val_targets, pred_binary)

    return best_tau, best_macro, best_micro, best_subset


def generate_and_evaluate_predictions(
    model: nn.Module,
    dev_loader: DataLoader,
    dev_truth_file: str,
    test_loader: DataLoader,
    test_ids: List[str],
    threshold: float,
    model_name: str,
    submission_zip_name: str,
    device: torch.device = device
) -> Dict[str, Any]:
    print(f"\n=======================================================")
    print(f"Evaluating and Packaging: {model_name}")
    print(f"Optimal Threshold: {threshold:.2f}")
    print(f"=======================================================")

    # 1. Dev Evaluation
    dev_probs, _ = predict_probabilities(model, dev_loader, device=device)
    dev_preds = (dev_probs >= threshold).astype(np.uint8)
    for i in range(len(dev_preds)):
        if dev_preds[i].sum() == 0:
            dev_preds[i, np.argmax(dev_probs[i])] = 1

    dev_pred_list = []
    with open(dev_truth_file, "r", encoding="utf-8") as f:
        dev_truth = json.load(f)

    for i, item in enumerate(dev_truth):
        active_statutes = [int(c) for c in np.where(dev_preds[i] == 1)[0]]
        dev_pred_list.append({
            "id": item["id"],
            "pred": sorted(active_statutes)
        })

    dev_pred_file = os.path.join(LOCAL_EVAL_DIR, f"dev_preds_{model_name}.json")
    with open(dev_pred_file, "w", encoding="utf-8") as f:
        json.dump(dev_pred_list, f, indent=2)

    # Invoke official evaluator
    eval_cmd = [
        sys.executable,
        "eval_scripts/evaluate_phase5.py",
        "--truth", dev_truth_file,
        "--prediction", dev_pred_file
    ]
    eval_res = subprocess.run(eval_cmd, capture_output=True, text=True)
    print(f"Official Evaluator Output for {model_name}:\n{eval_res.stdout.strip()}")

    # Parse metrics
    dev_macro, dev_micro, dev_subset = 0.0, 0.0, 0.0
    for line in eval_res.stdout.splitlines():
        if "Macro-F1:" in line:
            dev_macro = float(line.split(":")[-1].strip())
        elif "Micro-F1:" in line:
            dev_micro = float(line.split(":")[-1].strip())
        elif "Subset Accuracy:" in line:
            dev_subset = float(line.split(":")[-1].strip())

    # 2. Test Prediction & Packaging
    test_probs, _ = predict_probabilities(model, test_loader, device=device)
    test_preds = (test_probs >= threshold).astype(np.uint8)
    for i in range(len(test_preds)):
        if test_preds[i].sum() == 0:
            test_preds[i, np.argmax(test_probs[i])] = 1

    test_pred_list = []
    for i, cid in enumerate(test_ids):
        active_statutes = [int(c) for c in np.where(test_preds[i] == 1)[0]]
        test_pred_list.append({
            "id": cid,
            "pred": sorted(active_statutes)
        })

    # Validate output schema
    assert len(test_pred_list) == len(test_ids), f"Count mismatch: {len(test_pred_list)} vs {len(test_ids)}"
    for item in test_pred_list:
        assert isinstance(item["id"], str)
        assert isinstance(item["pred"], list)
        assert len(item["pred"]) == len(set(item["pred"])), f"Duplicate labels in {item['id']}"
        for s in item["pred"]:
            assert 0 <= s < NUM_CLASSES, f"Statute {s} out of bounds in {item['id']}"

    # Package into ZIP directly at archive root
    temp_pred_file = os.path.join(SUBMISSION_DIR, "prediction.json")
    with open(temp_pred_file, "w", encoding="utf-8") as f:
        json.dump(test_pred_list, f, indent=2)

    zip_path = os.path.join(SUBMISSION_DIR, submission_zip_name)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(temp_pred_file, arcname="prediction.json")
    if os.path.exists(temp_pred_file):
        os.remove(temp_pred_file)

    zip_size_kb = os.path.getsize(zip_path) / 1024
    print(f"Packaged {zip_path} ({zip_size_kb:.1f} KB) with {len(test_pred_list)} test cases.")

    return {
        "model_name": model_name,
        "dev_macro_f1": dev_macro,
        "dev_micro_f1": dev_micro,
        "dev_subset_accuracy": dev_subset,
        "optimal_threshold": threshold,
        "zip_path": zip_path
    }


# ==============================================================================
# Main Orchestration Loop Across All 6 Paradigms
# ==============================================================================

def main():
    print("================================================================================")
    print("CS781 Capstone - Phase 5: Legal Statute Identification Pipeline Execution")
    print("================================================================================")

    tokenizer = AutoTokenizer.from_pretrained(BASE_LLAMA_CHECKPOINT)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. Load Datasets
    train_file = os.path.join(DATASET_SNAPSHOT_DIR, "Train", "train.json")
    dev_file = os.path.join(DATASET_SNAPSHOT_DIR, "Train", "dev.json")
    test_file = os.path.join(DATASET_SNAPSHOT_DIR, "Test", "test.json")

    print("Loading JSON datasets from Hugging Face snapshot...")
    with open(train_file, "r", encoding="utf-8") as f:
        train_raw = json.load(f)
    with open(dev_file, "r", encoding="utf-8") as f:
        dev_raw = json.load(f)
    with open(test_file, "r", encoding="utf-8") as f:
        test_raw = json.load(f)

    print(f"Raw dataset loaded: Train={len(train_raw)}, Dev={len(dev_raw)}, Test={len(test_raw)}")

    # 2. Create Stratified Training Split (10,000 cases with full coverage)
    label_to_indices = {c: [] for c in range(NUM_CLASSES)}
    for idx, x in enumerate(train_raw):
        for lbl in x.get("labels", []):
            if 0 <= lbl < NUM_CLASSES:
                label_to_indices[lbl].append(idx)

    selected_indices = set()
    for c in range(NUM_CLASSES):
        candidates = label_to_indices[c]
        random.shuffle(candidates)
        for idx in candidates[:80]:
            selected_indices.add(idx)

    remaining = list(set(range(len(train_raw))) - selected_indices)
    random.shuffle(remaining)
    for idx in remaining[:TRAIN_SAMPLE_SIZE - len(selected_indices)]:
        selected_indices.add(idx)

    train_subset = [train_raw[i] for i in selected_indices]
    val_subset = dev_raw[:VAL_SAMPLE_SIZE]
    test_ids = [str(x["id"]) for x in test_raw]

    print(f"Training subset selected: {len(train_subset)} cases.")
    print(f"Validation subset for epoch checkpoints: {len(val_subset)} cases. Full dev set: {len(dev_raw)} cases.")

    # 3. Compute Positive Class Weights to handle label imbalance
    class_counts = Counter([lbl for x in train_subset for lbl in x.get("labels", []) if 0 <= lbl < NUM_CLASSES])
    total_docs = len(train_subset)
    pos_weights = []
    for c in range(NUM_CLASSES):
        pos_cnt = class_counts.get(c, 1)
        neg_cnt = total_docs - pos_cnt
        w = math.sqrt(neg_cnt / max(pos_cnt, 1))
        pos_weights.append(min(max(w, 1.0), 8.0))
    pos_weights_tensor = torch.tensor(pos_weights, dtype=torch.float32)

    # 4. Create Evaluation Ground Truth
    dev_truth_file = os.path.join(LOCAL_EVAL_DIR, "dev_truth.json")
    dev_truth = [{"id": str(x["id"]), "gold": sorted(list(set(x["labels"])))} for x in dev_raw]
    with open(dev_truth_file, "w", encoding="utf-8") as f:
        json.dump(dev_truth, f)
    print(f"Verified dev_truth.json ({len(dev_truth)} items) for evaluate_phase5.py")

    # 5. Tokenize Head-Tail Datasets (used by Exps 1, 2, 3, 4, 6)
    train_ht_dataset = LSIHeadTailDataset(train_subset, tokenizer, max_length=512)
    val_ht_dataset = LSIHeadTailDataset(val_subset, tokenizer, max_length=512)
    full_dev_ht_dataset = LSIHeadTailDataset(dev_raw, tokenizer, max_length=512)
    test_ht_dataset = LSIHeadTailDataset(test_raw, tokenizer, max_length=512, is_test=True)

    train_ht_loader = DataLoader(train_ht_dataset, batch_size=16, shuffle=True, collate_fn=collate_head_tail)
    val_ht_loader = DataLoader(val_ht_dataset, batch_size=32, shuffle=False, collate_fn=collate_head_tail)
    full_dev_ht_loader = DataLoader(full_dev_ht_dataset, batch_size=32, shuffle=False, collate_fn=collate_head_tail)
    test_ht_loader = DataLoader(test_ht_dataset, batch_size=32, shuffle=False, collate_fn=collate_head_tail)

    all_results = []

    # --------------------------------------------------------------------------
    # Exp 1: Baseline Top-4 Layers Fine-Tuning + Multi-Label Head
    # --------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STARTING EXP 1: Baseline Top-4 Layers Fine-Tuning")
    print("="*80)
    base_llama1 = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
    for p in base_llama1.parameters():
        p.requires_grad = False
    for layer in base_llama1.layers[-4:]:
        for p in layer.parameters():
            p.requires_grad = True

    model1 = LLaMAForLSI(base_llama1, hidden_size=960, num_classes=NUM_CLASSES)
    train_res1 = train_lsi_model(
        model=model1,
        train_loader=train_ht_loader,
        val_loader=val_ht_loader,
        pos_weight=pos_weights_tensor,
        epochs=2,
        lr=1e-4,
        model_name="Exp1_Baseline_Top4_FT"
    )
    eval_res1 = generate_and_evaluate_predictions(
        model=model1,
        dev_loader=full_dev_ht_loader,
        dev_truth_file=dev_truth_file,
        test_loader=test_ht_loader,
        test_ids=test_ids,
        threshold=train_res1["best_threshold"],
        model_name="exp1_baseline_top4_ft",
        submission_zip_name="submission_exp1_baseline_top4_ft.zip"
    )
    all_results.append(eval_res1)
    del model1, base_llama1
    torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # Exp 2: Compulsory LoRMA Fine-Tuning (r=16, alpha=32) [Teacher Model]
    # --------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STARTING EXP 2: Compulsory LoRMA Fine-Tuning (ACL Findings 2025)")
    print("="*80)
    base_llama2 = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
    model2 = LLaMAForLSI(base_llama2, hidden_size=960, num_classes=NUM_CLASSES)
    apply_lorma_to_model(model2, r=16, alpha=32.0)

    train_res2 = train_lsi_model(
        model=model2,
        train_loader=train_ht_loader,
        val_loader=val_ht_loader,
        pos_weight=pos_weights_tensor,
        epochs=2,
        lr=3e-4,
        model_name="Exp2_Compulsory_LoRMA"
    )
    # Save checkpoint as teacher for Exp 4 Knowledge Distillation
    teacher_ckpt_path = os.path.join(CHECKPOINT_DIR, "exp2_lorma_teacher.pt")
    torch.save(model2.state_dict(), teacher_ckpt_path)
    print(f"Saved LoRMA Teacher checkpoint to {teacher_ckpt_path}")

    eval_res2 = generate_and_evaluate_predictions(
        model=model2,
        dev_loader=full_dev_ht_loader,
        dev_truth_file=dev_truth_file,
        test_loader=test_ht_loader,
        test_ids=test_ids,
        threshold=train_res2["best_threshold"],
        model_name="exp2_compulsory_lorma",
        submission_zip_name="submission_exp2_compulsory_lorma.zip"
    )
    all_results.append(eval_res2)

    # --------------------------------------------------------------------------
    # Exp 3: Comparative Additive LoRA (r=16, alpha=32)
    # --------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STARTING EXP 3: Comparative Additive LoRA (Hu et al., ICLR 2022)")
    print("="*80)
    base_llama3 = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
    model3 = LLaMAForLSI(base_llama3, hidden_size=960, num_classes=NUM_CLASSES)
    apply_lora_to_model(model3, r=16, alpha=32.0)

    train_res3 = train_lsi_model(
        model=model3,
        train_loader=train_ht_loader,
        val_loader=val_ht_loader,
        pos_weight=pos_weights_tensor,
        epochs=2,
        lr=3e-4,
        model_name="Exp3_Comparative_LoRA"
    )
    eval_res3 = generate_and_evaluate_predictions(
        model=model3,
        dev_loader=full_dev_ht_loader,
        dev_truth_file=dev_truth_file,
        test_loader=test_ht_loader,
        test_ids=test_ids,
        threshold=train_res3["best_threshold"],
        model_name="exp3_comparative_lora",
        submission_zip_name="submission_exp3_comparative_lora.zip"
    )
    all_results.append(eval_res3)
    del model3, base_llama3
    torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # Exp 4: Mandatory Knowledge Distillation (4-Layer Student Model)
    # --------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STARTING EXP 4: Mandatory Knowledge Distillation (Compact 4-Layer Student)")
    print("="*80)
    student_model = CompactStudentLLaMAForLSI(vocab_size=50257, num_classes=NUM_CLASSES).to(device=device)
    model2.eval()  # Teacher in eval mode

    s_trainable = [p for p in student_model.parameters() if p.requires_grad]
    s_optimizer = torch.optim.AdamW(s_trainable, lr=4e-4, weight_decay=0.01)
    kd_loss_fn = MultiLabelDistillationLoss(temperature=2.0, alpha_kd=0.5)

    print("Distilling knowledge from LoRMA Teacher into Compact Student...")
    for epoch in range(1, 3):
        student_model.train()
        total_kd_loss = 0.0
        t0 = time.time()
        for step, batch in enumerate(train_ht_loader):
            s_optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.no_grad():
                teacher_out = model2(input_ids=input_ids, attention_mask=attention_mask)
                teacher_logits = teacher_out["logits"]

            student_out = student_model(input_ids=input_ids, attention_mask=attention_mask)
            student_logits = student_out["logits"]

            loss = kd_loss_fn(student_logits, teacher_logits, labels, pos_weight=pos_weights_tensor.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s_trainable, max_norm=1.0)
            s_optimizer.step()

            total_kd_loss += loss.item()
            if (step + 1) % 150 == 0 or (step + 1) == len(train_ht_loader):
                print(f"Distill Epoch [{epoch}/2] Step [{step+1}/{len(train_ht_loader)}] Loss: {total_kd_loss / (step + 1):.4f} ({time.time() - t0:.1f}s)", flush=True)

    val_probs, val_targets = predict_probabilities(student_model, val_ht_loader, device=device)
    kd_tau, _, _, _ = calibrate_threshold(val_probs, val_targets)

    eval_res4 = generate_and_evaluate_predictions(
        model=student_model,
        dev_loader=full_dev_ht_loader,
        dev_truth_file=dev_truth_file,
        test_loader=test_ht_loader,
        test_ids=test_ids,
        threshold=kd_tau,
        model_name="exp4_knowledge_distillation",
        submission_zip_name="submission_exp4_knowledge_distillation.zip"
    )
    all_results.append(eval_res4)
    del student_model, model2, base_llama2
    torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # Exp 5: Hierarchical Chunk Attention Pooling (4 chunks x 512 = 2048 tokens)
    # --------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STARTING EXP 5: Hierarchical Chunk Attention Pooling (Long Document Model)")
    print("="*80)
    # Tokenize Hierarchical Datasets
    train_hier_dataset = LSIHierarchicalDataset(train_subset, tokenizer, chunk_len=512)
    val_hier_dataset = LSIHierarchicalDataset(val_subset, tokenizer, chunk_len=512)
    full_dev_hier_dataset = LSIHierarchicalDataset(dev_raw, tokenizer, chunk_len=512)
    test_hier_dataset = LSIHierarchicalDataset(test_raw, tokenizer, chunk_len=512, is_test=True)

    train_hier_loader = DataLoader(train_hier_dataset, batch_size=4, shuffle=True, collate_fn=collate_hierarchical)
    val_hier_loader = DataLoader(val_hier_dataset, batch_size=8, shuffle=False, collate_fn=collate_hierarchical)
    full_dev_hier_loader = DataLoader(full_dev_hier_dataset, batch_size=8, shuffle=False, collate_fn=collate_hierarchical)
    test_hier_loader = DataLoader(test_hier_dataset, batch_size=8, shuffle=False, collate_fn=collate_hierarchical)

    base_llama5 = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
    model5 = HierarchicalLLaMAForLSI(base_llama5, hidden_size=960, num_classes=NUM_CLASSES)
    # Apply LoRMA adaptation to backbone
    for layer in model5.llama.layers:
        layer.self_attn.q_proj = LoRMALinear(layer.self_attn.q_proj, r=16, alpha=32.0)
        layer.self_attn.v_proj = LoRMALinear(layer.self_attn.v_proj, r=16, alpha=32.0)

    train_res5 = train_lsi_model(
        model=model5,
        train_loader=train_hier_loader,
        val_loader=val_hier_loader,
        pos_weight=pos_weights_tensor,
        epochs=2,
        lr=3e-4,
        model_name="Exp5_Hierarchical_Chunk_Attention"
    )
    eval_res5 = generate_and_evaluate_predictions(
        model=model5,
        dev_loader=full_dev_hier_loader,
        dev_truth_file=dev_truth_file,
        test_loader=test_hier_loader,
        test_ids=test_ids,
        threshold=train_res5["best_threshold"],
        model_name="exp5_hierarchical_chunk_attention",
        submission_zip_name="submission_exp5_hierarchical_chunk_attention.zip"
    )
    all_results.append(eval_res5)
    del model5, base_llama5
    torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # Exp 6: rsLoRA (Rank-Stabilized LoRA, r=32, alpha=16)
    # --------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STARTING EXP 6: rsLoRA (Rank-Stabilized LoRA, r=32, alpha=16)")
    print("="*80)
    base_llama6 = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
    model6 = LLaMAForLSI(base_llama6, hidden_size=960, num_classes=NUM_CLASSES)
    apply_rslora_to_model(model6, r=32, alpha=16.0)

    train_res6 = train_lsi_model(
        model=model6,
        train_loader=train_ht_loader,
        val_loader=val_ht_loader,
        pos_weight=pos_weights_tensor,
        epochs=2,
        lr=3e-4,
        model_name="Exp6_rsLoRA"
    )
    eval_res6 = generate_and_evaluate_predictions(
        model=model6,
        dev_loader=full_dev_ht_loader,
        dev_truth_file=dev_truth_file,
        test_loader=test_ht_loader,
        test_ids=test_ids,
        threshold=train_res6["best_threshold"],
        model_name="exp6_rslora",
        submission_zip_name="submission_exp6_rslora.zip"
    )
    all_results.append(eval_res6)
    del model6, base_llama6
    torch.cuda.empty_cache()

    # ==============================================================================
    # Summary & Primary Root Package Selection
    # ==============================================================================
    print("\n" + "="*80)
    print("ALL 6 PHASE-5 EXPERIMENTS COMPLETED - SUMMARY TABLE")
    print("="*80)
    print(f"{'Experiment':<38} | {'Macro-F1':<10} | {'Micro-F1':<10} | {'Subset Acc':<10} | {'Tau':<6}")
    print("-" * 84)
    best_res = max(all_results, key=lambda x: x["dev_macro_f1"])
    for r in all_results:
        star = " *" if r == best_res else ""
        print(f"{r['model_name']:<38} | {r['dev_macro_f1']:<10.4f} | {r['dev_micro_f1']:<10.4f} | {r['dev_subset_accuracy']:<10.4f} | {r['optimal_threshold']:<6.2f}{star}")
    print("-" * 84)
    print(f"Top-Performing Architecture: {best_res['model_name']} with Macro-F1 = {best_res['dev_macro_f1']:.4f}")

    # Copy top model submission to root submission.zip
    root_submission = "./submission.zip"
    import shutil
    shutil.copyfile(best_res["zip_path"], root_submission)
    print(f"Successfully deployed best model to root: {root_submission} ({os.path.getsize(root_submission) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

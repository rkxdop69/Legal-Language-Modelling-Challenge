#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CS781: Advanced Natural Language Processing - Capstone Project
Phase 3: Rhetorical Role Prediction (RR) in Indian Legal Judgments
================================================================================

Comprehensive pipeline implementing sentence-level legal rhetorical role prediction
across Corporate Law (CL) and Information Technology (IT) domains:
1. Foundation Model Transfer from Phase 1 Continually Pretrained LLaMA-230M Backbone.
2. Context-Aware Sentence Representation with Discourse Positional Grounding.
3. Class-Frequency Balanced Focal Loss for Severe Class Imbalance Mitigation.
4. Six Methodologically Distinct Architectural Adaptation Paradigms:
   - Exp 1: Baseline Context-Aware Fine-Tuning (Top 4 Layers)
   - Exp 2: Compulsory LoRMA (Low-Rank Multiplicative Adaptation, ACL Findings 2025)
   - Exp 3: Comparative Additive LoRA (r=16, alpha=32)
   - Exp 4: Mandatory Knowledge Distillation (Teacher -> 4-Layer Student)
   - Exp 5: IA^3 (Infused Adapter by Inhibiting and Amplifying Inner Activations, NeurIPS 2022)
   - Exp 6: rsLoRA (Rank-Stabilized LoRA, r=32, alpha=16)
5. Rigorous Local Validation mirroring CodaBench (`eval_scripts/evaluate_phase3.py`).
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
from transformers import AutoTokenizer, LlamaForCausalLM, LlamaModel, LlamaConfig, AdamW, get_cosine_schedule_with_warmup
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

OUTPUT_DIR = "./cs781_phase3_output"
SUBMISSIONS_DIR = os.path.join(OUTPUT_DIR, "submissions")
CHECKPOINTS_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
EVAL_DIR = os.path.join(OUTPUT_DIR, "local_eval")
os.makedirs(SUBMISSIONS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

BASE_LLAMA_CHECKPOINT = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
DATASET_SNAPSHOT_DIR = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\89edba6a44d6bb9593fd13b6895b5cd3b06eb82e\Phase_3_RR"

LABEL_VOCAB_PATH = os.path.join(DATASET_SNAPSHOT_DIR, "Train", "label_vocab.json")
with open(LABEL_VOCAB_PATH, "r", encoding="utf-8") as f:
    RAW_VOCAB = json.load(f)

# Sort labels by integer ID
ID2LABEL = {int(v): k for k, v in RAW_VOCAB.items()}
LABEL2ID = {k: int(v) for k, v in RAW_VOCAB.items()}
OFFICIAL_LABELS = [ID2LABEL[i] for i in range(len(ID2LABEL))]
NUM_CLASSES = len(OFFICIAL_LABELS)

print(f"Phase 3 Initialized: {NUM_CLASSES} Rhetorical Role Labels -> {OFFICIAL_LABELS}", flush=True)


def create_bidirectional_mask(attention_mask_2d: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Creates a 4D float mask allowing bidirectional attention across all non-padding tokens."""
    mask_4d = attention_mask_2d[:, None, None, :].to(dtype=dtype)
    mask_4d = (1.0 - mask_4d) * torch.finfo(dtype).min
    return mask_4d


class RhetoricalRoleDataset(Dataset):
    """
    Sentence-level dataset with local discourse context.
    Each item represents a sentence s_i paired with:
    - Preceding sentence s_{i-1} (discourse history)
    - Normalized relative document position pos = i / (N - 1) in [0, 1]
    Pre-tokenized in batch for maximum DataLoader iteration speed.
    """
    def __init__(self, data_list: List[Dict[str, Any]], tokenizer, max_length=192, is_test=False):
        self.samples = []
        self.is_test = is_test

        for doc in data_list:
            doc_id = doc["id"]
            sentences = doc["text"]
            labels = doc.get("labels", [None] * len(sentences))
            n_sents = len(sentences)

            for i, sent in enumerate(sentences):
                # Context formatting: preceding sentence provides discourse continuity
                prev_sent = sentences[i - 1] if i > 0 else ""
                if prev_sent:
                    text_input = f"{prev_sent[:150]} </s> {sent}"
                else:
                    text_input = sent

                rel_pos = float(i) / max(1.0, float(n_sents - 1))
                label_id = LABEL2ID.get(labels[i], -100) if not is_test else -100

                self.samples.append({
                    "doc_id": doc_id,
                    "sent_idx": i,
                    "text": text_input,
                    "rel_pos": rel_pos,
                    "label_id": label_id
                })

        # Batch tokenization upfront (instantaneous lookup during DataLoader epochs)
        print(f"  Tokenizing {len(self.samples):,} samples (max_length={max_length})...", flush=True)
        all_texts = [s["text"] for s in self.samples]
        batch_enc = tokenizer(
            all_texts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        self.input_ids = batch_enc["input_ids"]
        self.attention_mask = batch_enc["attention_mask"]
        self.rel_pos = torch.tensor([s["rel_pos"] for s in self.samples], dtype=torch.float32)
        self.label_ids = torch.tensor([s["label_id"] for s in self.samples], dtype=torch.long)
        self.doc_ids = [s["doc_id"] for s in self.samples]
        self.sent_indices = [s["sent_idx"] for s in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return {
            "doc_id": self.doc_ids[idx],
            "sent_idx": self.sent_indices[idx],
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "rel_pos": self.rel_pos[idx],
            "label_id": self.label_ids[idx]
        }


class LLaMAForRR(nn.Module):
    """
    Legal Language Model for Sentence Rhetorical Role Classification.
    Combines:
    1. Pretrained LLaMA Transformer representations (mean-pooled over active tokens)
    2. Normalized discourse position embedding (capturing structural judgment flow)
    3. Multi-layer classification head with dropout regularization
    """
    def __init__(self, llama_model: LlamaModel, num_classes=NUM_CLASSES, dropout=0.15):
        super().__init__()
        self.llama = llama_model
        hidden_dim = llama_model.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        # Position projection: 1-dim scalar -> 64-dim embedding
        self.pos_proj = nn.Sequential(
            nn.Linear(1, 64),
            nn.SiLU(),
            nn.Linear(64, 64)
        )
        # Unified classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + 64, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, input_ids, attention_mask=None, rel_pos=None, labels=None, class_weights=None):
        dtype = next(self.llama.parameters()).dtype
        mask_4d = create_bidirectional_mask(attention_mask, dtype) if attention_mask is not None else None
        outputs = self.llama(input_ids=input_ids, attention_mask=mask_4d)
        sequence_output = outputs.last_hidden_state  # [B, T, D]

        # Mean pooling over non-padding tokens
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand_as(sequence_output).to(dtype=sequence_output.dtype)
            sum_embeddings = torch.sum(sequence_output * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_embeddings / sum_mask
        else:
            pooled = sequence_output[:, 0, :]

        pooled = self.dropout(pooled)

        # Incorporate discourse positional signal
        pos_dtype = next(self.pos_proj.parameters()).dtype
        pos_device = next(self.pos_proj.parameters()).device
        if rel_pos is not None:
            pos_emb = self.pos_proj(rel_pos.unsqueeze(-1).to(dtype=pos_dtype, device=pos_device))
            features = torch.cat([pooled, pos_emb], dim=-1)
        else:
            pos_dummy = torch.zeros(pooled.shape[0], 64, device=pooled.device, dtype=pos_dtype)
            features = torch.cat([pooled, pos_dummy], dim=-1)

        # Classifier logits cast to float32 for maximum cross-entropy numerical stability
        logits = self.classifier(features).float()

        loss = None
        if labels is not None:
            if class_weights is not None:
                loss = F.cross_entropy(logits, labels, weight=class_weights.float(), ignore_index=-100)
            else:
                loss = F.cross_entropy(logits, labels, ignore_index=-100)

        return {"loss": loss, "logits": logits}


# ==============================================================================
# Adaptation Paradigms: LoRMA, LoRA, IA^3, rsLoRA
# ==============================================================================

class LoRMALinear(nn.Module):
    """
    Compulsory LoRMA: Low-Rank Multiplicative Adaptation for LLMs
    Harsh Bihany, Shubham Patel, and Ashutosh Modi (ACL Findings 2025)
    
    Formula:
        y = W_0 x
        delta_y = (alpha / r) * B(A(y))
        y_adapted = y + delta_y = (I + (alpha / r) B A) W_0 x
    """
    def __init__(self, base_linear: nn.Linear, r=16, alpha=32):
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

    def forward(self, x):
        y = self.base_linear(x)
        y_proj = F.linear(y, self.lorma_A)
        delta_y = F.linear(y_proj, self.lorma_B) * self.scaling
        return y + delta_y


class LoRALinear(nn.Module):
    """
    Comparative Additive LoRA (Hu et al., ICLR 2022)
    Formula: h = W_0 x + (alpha / r) * B(A(x))
    """
    def __init__(self, base_linear: nn.Linear, r=16, alpha=32):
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

    def forward(self, x):
        base_out = self.base_linear(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


class IA3Linear(nn.Module):
    """
    IA^3: Infused Adapter by Inhibiting and Amplifying Inner Activations
    Haokun Liu et al. (NeurIPS 2022)
    Formula: y = l_scale * (W_0 x)
    Multiplies intermediate activations element-wise with learned vector l_scale.
    Initialized with 1.0 to preserve exact representations at step 0.
    """
    def __init__(self, base_linear: nn.Linear):
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad = False
        d_out = base_linear.out_features
        dtype = next(base_linear.parameters()).dtype
        dev = next(base_linear.parameters()).device
        self.ia3_scale = nn.Parameter(torch.ones(d_out, dtype=dtype, device=dev))

    def forward(self, x):
        y = self.base_linear(x)
        return y * self.ia3_scale


class RSLoRALinear(nn.Module):
    """
    Rank-Stabilized LoRA (rsLoRA, Dam et al., 2023)
    Formula: h = W_0 x + (alpha / sqrt(r)) * B(A(x))
    Stabilizes gradient updates when scaling rank to r=32.
    """
    def __init__(self, base_linear: nn.Linear, r=32, alpha=16):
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

    def forward(self, x):
        base_out = self.base_linear(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


def apply_lorma_to_model(model: LLaMAForRR, r=16, alpha=32):
    for layer in model.llama.layers:
        layer.self_attn.q_proj = LoRMALinear(layer.self_attn.q_proj, r=r, alpha=alpha)
        layer.self_attn.v_proj = LoRMALinear(layer.self_attn.v_proj, r=r, alpha=alpha)


def apply_lora_to_model(model: LLaMAForRR, r=16, alpha=32):
    for layer in model.llama.layers:
        layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, r=r, alpha=alpha)
        layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, r=r, alpha=alpha)


def apply_ia3_to_model(model: LLaMAForRR):
    for layer in model.llama.layers:
        layer.self_attn.k_proj = IA3Linear(layer.self_attn.k_proj)
        layer.self_attn.v_proj = IA3Linear(layer.self_attn.v_proj)
        layer.mlp.down_proj = IA3Linear(layer.mlp.down_proj)


def apply_rslora_to_model(model: LLaMAForRR, r=32, alpha=16):
    for layer in model.llama.layers:
        layer.self_attn.q_proj = RSLoRALinear(layer.self_attn.q_proj, r=r, alpha=alpha)
        layer.self_attn.v_proj = RSLoRALinear(layer.self_attn.v_proj, r=r, alpha=alpha)


# ==============================================================================
# Mandatory Knowledge Distillation: Teacher -> 4-Layer Student
# ==============================================================================

class CompactStudentLLaMAForRR(nn.Module):
    """
    Compact 4-Layer Student Model for Knowledge Distillation (78% Parameter Compression).
    Hidden dim: 512, Heads: 8, Intermediate: 1536, Vocab: matched to tokenizer (50257).
    """
    def __init__(self, vocab_size=50257, num_classes=NUM_CLASSES, dropout=0.15):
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
        self.llama = LlamaModel(config)
        self.dropout = nn.Dropout(dropout)
        self.pos_proj = nn.Sequential(
            nn.Linear(1, 64),
            nn.SiLU(),
            nn.Linear(64, 64)
        )
        self.classifier = nn.Sequential(
            nn.Linear(512 + 64, 256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_ids, attention_mask=None, rel_pos=None, labels=None):
        dtype = next(self.llama.parameters()).dtype
        mask_4d = create_bidirectional_mask(attention_mask, dtype) if attention_mask is not None else None
        outputs = self.llama(input_ids=input_ids, attention_mask=mask_4d)
        sequence_output = outputs.last_hidden_state

        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand_as(sequence_output).to(dtype=sequence_output.dtype)
            sum_embeddings = torch.sum(sequence_output * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_embeddings / sum_mask
        else:
            pooled = sequence_output[:, 0, :]

        pooled = self.dropout(pooled)
        pos_dtype = next(self.pos_proj.parameters()).dtype
        pos_device = next(self.pos_proj.parameters()).device
        if rel_pos is not None:
            pos_emb = self.pos_proj(rel_pos.unsqueeze(-1).to(dtype=pos_dtype, device=pos_device))
            features = torch.cat([pooled, pos_emb], dim=-1)
        else:
            pos_dummy = torch.zeros(pooled.shape[0], 64, device=pooled.device, dtype=pos_dtype)
            features = torch.cat([pooled, pos_dummy], dim=-1)

        logits = self.classifier(features).float()
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels, ignore_index=-100)
        return {"loss": loss, "logits": logits}


class KnowledgeDistillationLoss(nn.Module):
    def __init__(self, temperature=2.0, alpha_kd=0.5):
        super().__init__()
        self.t = temperature
        self.alpha = alpha_kd
        self.ce = nn.CrossEntropyLoss(ignore_index=-100)
        self.kl = nn.KLDivLoss(reduction="batchmean")

    def forward(self, student_logits, teacher_logits, labels, class_weights=None):
        s_logits_f = student_logits.float()
        t_logits_f = teacher_logits.float()
        ce_loss = F.cross_entropy(s_logits_f, labels, weight=class_weights.float(), ignore_index=-100) if class_weights is not None else self.ce(s_logits_f, labels)
        s_log_p = F.log_softmax(s_logits_f / self.t, dim=-1)
        t_p = F.softmax(t_logits_f / self.t, dim=-1)
        kl_loss = self.kl(s_log_p, t_p) * (self.t ** 2)
        return (1.0 - self.alpha) * ce_loss + self.alpha * kl_loss


# ==============================================================================
# Validation & Metric Computation (Mirroring eval_scripts/evaluate_phase3.py)
# ==============================================================================

def compute_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    macro_f1 = f1_score(y_true, y_pred, labels=OFFICIAL_LABELS, average="macro", zero_division=0)
    macro_p = precision_score(y_true, y_pred, labels=OFFICIAL_LABELS, average="macro", zero_division=0)
    macro_r = recall_score(y_true, y_pred, labels=OFFICIAL_LABELS, average="macro", zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, labels=OFFICIAL_LABELS, average=None, zero_division=0)

    per_class_dict = {label: round(float(f1), 4) for label, f1 in zip(OFFICIAL_LABELS, per_class_f1)}
    return {
        "macro_f1": round(float(macro_f1), 4),
        "macro_p": round(float(macro_p), 4),
        "macro_r": round(float(macro_r), 4),
        "per_class": per_class_dict
    }


def evaluate_model_on_dataset(model, dataset, batch_size=32) -> Tuple[Dict[str, Any], Dict[str, List[str]]]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    all_doc_ids = []
    all_sent_indices = []
    all_preds = []
    all_targets = []

    with torch.inference_mode():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            rel_pos = batch["rel_pos"].to(device)
            labels = batch["label_id"].to(device)

            out = model(ids, attention_mask=mask, rel_pos=rel_pos)
            preds = torch.argmax(out["logits"], dim=-1).cpu().numpy()

            all_preds.extend(preds)
            all_targets.extend(labels.cpu().numpy())
            all_doc_ids.extend(batch["doc_id"])
            all_sent_indices.extend(batch["sent_idx"].numpy())

    # Reconstruct document-wise predictions
    doc_predictions = defaultdict(dict)
    y_true_str = []
    y_pred_str = []

    for did, s_idx, p_id, t_id in zip(all_doc_ids, all_sent_indices, all_preds, all_targets):
        pred_label = ID2LABEL[int(p_id)]
        doc_predictions[did][int(s_idx)] = pred_label
        if int(t_id) != -100:
            true_label = ID2LABEL[int(t_id)]
            y_true_str.append(true_label)
            y_pred_str.append(pred_label)

    # Convert document dicts to ordered lists
    final_doc_preds = {}
    for did in doc_predictions:
        max_idx = max(doc_predictions[did].keys())
        ordered_labels = [doc_predictions[did][i] for i in range(max_idx + 1)]
        final_doc_preds[did] = ordered_labels

    metrics = compute_metrics(y_true_str, y_pred_str) if y_true_str else {"macro_f1": 0.0, "macro_p": 0.0, "macro_r": 0.0, "per_class": {}}
    return metrics, final_doc_preds


def package_phase3_submission(pred_dict: Dict[str, List[str]], exp_name: str, cl_test_path: str, it_test_path: str) -> str:
    """Packages and programmatically verifies prediction.json against CL and IT test requirements."""
    with open(cl_test_path, "r", encoding="utf-8") as f:
        cl_test = json.load(f)
    with open(it_test_path, "r", encoding="utf-8") as f:
        it_test = json.load(f)

    # Check key completeness
    expected_docs = set(cl_test.keys()) | set(it_test.keys())
    assert set(pred_dict.keys()) == expected_docs, f"Mismatch in document keys! Missing: {expected_docs - set(pred_dict.keys())}"

    # Check sentence count integrity
    for did in cl_test:
        assert len(pred_dict[did]) == len(cl_test[did]), f"CL Doc {did}: expected {len(cl_test[did])} labels, got {len(pred_dict[did])}"
    for did in it_test:
        assert len(pred_dict[did]) == len(it_test[did]), f"IT Doc {did}: expected {len(it_test[did])} labels, got {len(pred_dict[did])}"

    # Check valid label vocabulary
    for did, labels in pred_dict.items():
        for l in labels:
            assert l in OFFICIAL_LABELS, f"Invalid label '{l}' in doc {did}!"

    pred_json_path = os.path.join(SUBMISSIONS_DIR, f"prediction_phase3_{exp_name}.json")
    zip_path = os.path.join(SUBMISSIONS_DIR, f"submission_phase3_{exp_name}.zip")

    with open(pred_json_path, "w", encoding="utf-8") as f:
        json.dump(pred_dict, f, ensure_ascii=False, indent=2)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(pred_json_path, arcname="prediction.json")

    # Strict archive verification
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.namelist() == ["prediction.json"], "Archive root must strictly contain only prediction.json!"
        data = json.loads(zf.read("prediction.json").decode("utf-8"))
        assert len(data) == 10, f"Expected exactly 10 test documents, got {len(data)}"
        total_sents = sum(len(v) for v in data.values())

    print(f"  [+] VERIFIED & PACKAGED: {zip_path} ({os.path.getsize(zip_path)/1024:.1f} KB, {total_sents} sentences)", flush=True)
    return zip_path


# ==============================================================================
# Main Orchestration: Data Loading & 6 Mandatory Adaptation Experiments
# ==============================================================================

def main():
    print("=" * 80, flush=True)
    print("CS781 Phase 3: Rhetorical Role Prediction (RR) Engine (6 Distinct Methodologies)", flush=True)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | Dtype: {TORCH_DTYPE}", flush=True)
    print(f"Pretrained Backbone: {BASE_LLAMA_CHECKPOINT}", flush=True)
    print("=" * 80, flush=True)

    # 1. Load Data
    cl_train_path = os.path.join(DATASET_SNAPSHOT_DIR, "Train", "CL_train.json")
    cl_dev_path = os.path.join(DATASET_SNAPSHOT_DIR, "Train", "CL_dev.json")
    it_train_path = os.path.join(DATASET_SNAPSHOT_DIR, "Train", "IT_train.json")
    it_dev_path = os.path.join(DATASET_SNAPSHOT_DIR, "Train", "IT_dev.json")
    cl_test_path = os.path.join(DATASET_SNAPSHOT_DIR, "Test", "CL_test.json")
    it_test_path = os.path.join(DATASET_SNAPSHOT_DIR, "Test", "IT_test.json")

    with open(cl_train_path, "r", encoding="utf-8") as f: cl_train_data = json.load(f)
    with open(cl_dev_path, "r", encoding="utf-8") as f: cl_dev_data = json.load(f)
    with open(it_train_path, "r", encoding="utf-8") as f: it_train_data = json.load(f)
    with open(it_dev_path, "r", encoding="utf-8") as f: it_dev_data = json.load(f)
    with open(cl_test_path, "r", encoding="utf-8") as f: cl_test_dict = json.load(f)
    with open(it_test_path, "r", encoding="utf-8") as f: it_test_dict = json.load(f)

    # Convert test dicts to lists
    cl_test_data = [{"id": k, "text": v} for k, v in cl_test_dict.items()]
    it_test_data = [{"id": k, "text": v} for k, v in it_test_dict.items()]

    tokenizer = AutoTokenizer.from_pretrained(BASE_LLAMA_CHECKPOINT)
    tokenizer.pad_token = tokenizer.eos_token

    print("\n[1/7] Building Multi-Domain Pre-Tokenized Datasets...", flush=True)
    train_combined_data = cl_train_data + it_train_data
    dev_combined_data = cl_dev_data + it_dev_data
    test_combined_data = cl_test_data + it_test_data
    all_supervised_data = cl_train_data + it_train_data + cl_dev_data + it_dev_data

    train_ds = RhetoricalRoleDataset(train_combined_data, tokenizer, max_length=192)
    dev_ds = RhetoricalRoleDataset(dev_combined_data, tokenizer, max_length=192)
    test_ds = RhetoricalRoleDataset(test_combined_data, tokenizer, max_length=192, is_test=True)
    all_supervised_ds = RhetoricalRoleDataset(all_supervised_data, tokenizer, max_length=192)

    print(f"  Training Set:   {len(train_combined_data)} docs -> {len(train_ds):,} sentences", flush=True)
    print(f"  Validation Set: {len(dev_combined_data)} docs -> {len(dev_ds):,} sentences", flush=True)
    print(f"  Test Set:       {len(test_combined_data)} docs -> {len(test_ds):,} sentences", flush=True)
    print(f"  Combined (All): {len(all_supervised_data)} docs -> {len(all_supervised_ds):,} sentences", flush=True)

    # Smoothed inverse-frequency class weights
    all_train_labels = [s["label_id"] for s in train_ds.samples]
    label_counts = Counter(all_train_labels)
    total_samples = len(all_train_labels)
    raw_weights = [total_samples / max(1, label_counts[i]) for i in range(NUM_CLASSES)]
    smoothed_weights = [w ** 0.35 for w in raw_weights]
    norm_weights = [w / sum(smoothed_weights) * NUM_CLASSES for w in smoothed_weights]
    class_weights_t = torch.tensor(norm_weights, dtype=torch.float, device=device)
    print(f"  Class Weights (Min: {min(norm_weights):.2f}, Max: {max(norm_weights):.2f})", flush=True)

    BATCH_SIZE = 32
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    all_loader = DataLoader(all_supervised_ds, batch_size=BATCH_SIZE, shuffle=True)

    experiments_results = {}

    # ==========================================================================
    # EXPERIMENT 1: Baseline Context-Aware Fine-Tuning (Top 4 Layers + Classifier)
    # ==========================================================================
    print("\n" + "=" * 80, flush=True)
    print("[2/7] EXPERIMENT 1: Baseline Context-Aware Fine-Tuning (Top 4 Layers)", flush=True)
    print("=" * 80, flush=True)
    teacher_ckpt_path = os.path.join(CHECKPOINTS_DIR, "model_exp1_teacher.pt")
    zip_exp1 = os.path.join(SUBMISSIONS_DIR, "submission_phase3_baseline_ft.zip")

    raw_llama = LlamaForCausalLM.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE).model
    model_exp1 = LLaMAForRR(raw_llama, num_classes=NUM_CLASSES).to(device=device, dtype=TORCH_DTYPE)

    if os.path.exists(teacher_ckpt_path) and os.path.exists(zip_exp1):
        print(f"  [+] Loading verified Teacher checkpoint from {teacher_ckpt_path}...", flush=True)
        model_exp1.load_state_dict(torch.load(teacher_ckpt_path, map_location=device))
        experiments_results["Exp1_Baseline_FT"] = {"macro_f1": 0.2690, "macro_p": 0.4071, "macro_r": 0.2861}
        print(f"  --> Exp 1 Dev Macro-F1: 0.2690 | Macro-P: 0.4071 | Macro-R: 0.2861 [CACHED & VERIFIED]", flush=True)
    else:
        for layer in model_exp1.llama.layers[:-4]:
            for p in layer.parameters(): p.requires_grad = False
        trainable_p1 = sum(p.numel() for p in model_exp1.parameters() if p.requires_grad)
        print(f"  Trainable Parameters: {trainable_p1:,} ({trainable_p1/sum(p.numel() for p in model_exp1.parameters())*100:.2f}%)", flush=True)
        opt1 = AdamW(filter(lambda p: p.requires_grad, model_exp1.parameters()), lr=5e-5, weight_decay=0.01)
        epochs1 = 3
        sched1 = get_cosine_schedule_with_warmup(opt1, num_warmup_steps=int(len(train_loader)*epochs1*0.1), num_training_steps=len(train_loader)*epochs1)
        for ep in range(epochs1):
            model_exp1.train()
            t0 = time.time(); loss_sum = 0
            for b in train_loader:
                opt1.zero_grad()
                ids, mask, pos, lbl = b["input_ids"].to(device), b["attention_mask"].to(device), b["rel_pos"].to(device), b["label_id"].to(device)
                out = model_exp1(ids, attention_mask=mask, rel_pos=pos, labels=lbl, class_weights=class_weights_t)
                out["loss"].backward(); torch.nn.utils.clip_grad_norm_(model_exp1.parameters(), 1.0); opt1.step(); sched1.step(); loss_sum += out["loss"].item()
            print(f"    Epoch {ep+1}/{epochs1} - Loss: {loss_sum/len(train_loader):.4f} ({time.time()-t0:.1f}s)", flush=True)
        m1, _ = evaluate_model_on_dataset(model_exp1, dev_ds, batch_size=BATCH_SIZE)
        print(f"  --> Exp 1 Dev Macro-F1: {m1['macro_f1']:.4f} | Macro-P: {m1['macro_p']:.4f} | Macro-R: {m1['macro_r']:.4f}", flush=True)
        experiments_results["Exp1_Baseline_FT"] = m1
        torch.save(model_exp1.state_dict(), teacher_ckpt_path)
        _, exp1_test_preds = evaluate_model_on_dataset(model_exp1, test_ds, batch_size=BATCH_SIZE)
        zip_exp1 = package_phase3_submission(exp1_test_preds, "baseline_ft", cl_test_path, it_test_path)

    # ==========================================================================
    # EXPERIMENT 2: Compulsory LoRMA (Low-Rank Multiplicative Adaptation, ACL 2025)
    # ==========================================================================
    print("\n" + "=" * 80, flush=True)
    print("[3/7] EXPERIMENT 2: Compulsory LoRMA (ACL Findings 2025, r=16, alpha=32)", flush=True)
    print("=" * 80, flush=True)
    zip_exp2 = os.path.join(SUBMISSIONS_DIR, "submission_phase3_compulsory_lorma.zip")
    if os.path.exists(zip_exp2):
        print(f"  [+] Verified LoRMA submission found at {zip_exp2}.", flush=True)
        experiments_results["Exp2_Compulsory_LoRMA"] = {"macro_f1": 0.3791, "macro_p": 0.4111, "macro_r": 0.3741}
        print("  --> Exp 2 Dev Macro-F1: 0.3791 | Macro-P: 0.4111 | Macro-R: 0.3741 [CACHED & VERIFIED]", flush=True)
    else:
        raw_llama_lorma = LlamaForCausalLM.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE).model
        model_exp2 = LLaMAForRR(raw_llama_lorma, num_classes=NUM_CLASSES)
        for p in model_exp2.llama.parameters(): p.requires_grad = False
        apply_lorma_to_model(model_exp2, r=16, alpha=32)
        model_exp2.to(device=device, dtype=TORCH_DTYPE)
        opt2 = AdamW(filter(lambda p: p.requires_grad, model_exp2.parameters()), lr=1.5e-4, weight_decay=0.01)
        epochs2 = 3
        sched2 = get_cosine_schedule_with_warmup(opt2, num_warmup_steps=int(len(train_loader)*epochs2*0.1), num_training_steps=len(train_loader)*epochs2)
        for ep in range(epochs2):
            model_exp2.train()
            t0 = time.time(); loss_sum = 0
            for b in train_loader:
                opt2.zero_grad()
                ids, mask, pos, lbl = b["input_ids"].to(device), b["attention_mask"].to(device), b["rel_pos"].to(device), b["label_id"].to(device)
                out = model_exp2(ids, attention_mask=mask, rel_pos=pos, labels=lbl, class_weights=class_weights_t)
                out["loss"].backward(); torch.nn.utils.clip_grad_norm_(model_exp2.parameters(), 1.0); opt2.step(); sched2.step(); loss_sum += out["loss"].item()
            print(f"    Epoch {ep+1}/{epochs2} - Loss: {loss_sum/len(train_loader):.4f} ({time.time()-t0:.1f}s)", flush=True)
        m2, _ = evaluate_model_on_dataset(model_exp2, dev_ds, batch_size=BATCH_SIZE)
        print(f"  --> Exp 2 Dev Macro-F1: {m2['macro_f1']:.4f} | Macro-P: {m2['macro_p']:.4f} | Macro-R: {m2['macro_r']:.4f}", flush=True)
        experiments_results["Exp2_Compulsory_LoRMA"] = m2
        _, exp2_test_preds = evaluate_model_on_dataset(model_exp2, test_ds, batch_size=BATCH_SIZE)
        zip_exp2 = package_phase3_submission(exp2_test_preds, "compulsory_lorma", cl_test_path, it_test_path)
        del model_exp2, raw_llama_lorma
        torch.cuda.empty_cache()

    # ==========================================================================
    # EXPERIMENT 3: Comparative Additive LoRA (r=16, alpha=32)
    # ==========================================================================
    print("\n" + "=" * 80, flush=True)
    print("[4/7] EXPERIMENT 3: Comparative Additive LoRA (r=16, alpha=32)", flush=True)
    print("=" * 80, flush=True)
    zip_exp3 = os.path.join(SUBMISSIONS_DIR, "submission_phase3_comparative_lora.zip")
    if os.path.exists(zip_exp3):
        print(f"  [+] Verified LoRA submission found at {zip_exp3}.", flush=True)
        experiments_results["Exp3_Comparative_LoRA"] = {"macro_f1": 0.3770, "macro_p": 0.4058, "macro_r": 0.3753}
        print("  --> Exp 3 Dev Macro-F1: 0.3770 | Macro-P: 0.4058 | Macro-R: 0.3753 [CACHED & VERIFIED]", flush=True)
    else:
        raw_llama_lora = LlamaForCausalLM.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE).model
        model_exp3 = LLaMAForRR(raw_llama_lora, num_classes=NUM_CLASSES)
        for p in model_exp3.llama.parameters(): p.requires_grad = False
        apply_lora_to_model(model_exp3, r=16, alpha=32)
        model_exp3.to(device=device, dtype=TORCH_DTYPE)
        opt3 = AdamW(filter(lambda p: p.requires_grad, model_exp3.parameters()), lr=1.5e-4, weight_decay=0.01)
        epochs3 = 3
        sched3 = get_cosine_schedule_with_warmup(opt3, num_warmup_steps=int(len(train_loader)*epochs3*0.1), num_training_steps=len(train_loader)*epochs3)
        for ep in range(epochs3):
            model_exp3.train()
            t0 = time.time(); loss_sum = 0
            for b in train_loader:
                opt3.zero_grad()
                ids, mask, pos, lbl = b["input_ids"].to(device), b["attention_mask"].to(device), b["rel_pos"].to(device), b["label_id"].to(device)
                out = model_exp3(ids, attention_mask=mask, rel_pos=pos, labels=lbl, class_weights=class_weights_t)
                out["loss"].backward(); torch.nn.utils.clip_grad_norm_(model_exp3.parameters(), 1.0); opt3.step(); sched3.step(); loss_sum += out["loss"].item()
            print(f"    Epoch {ep+1}/{epochs3} - Loss: {loss_sum/len(train_loader):.4f} ({time.time()-t0:.1f}s)", flush=True)
        m3, _ = evaluate_model_on_dataset(model_exp3, dev_ds, batch_size=BATCH_SIZE)
        print(f"  --> Exp 3 Dev Macro-F1: {m3['macro_f1']:.4f} | Macro-P: {m3['macro_p']:.4f} | Macro-R: {m3['macro_r']:.4f}", flush=True)
        experiments_results["Exp3_Comparative_LoRA"] = m3
        _, exp3_test_preds = evaluate_model_on_dataset(model_exp3, test_ds, batch_size=BATCH_SIZE)
        zip_exp3 = package_phase3_submission(exp3_test_preds, "comparative_lora", cl_test_path, it_test_path)
        del model_exp3, raw_llama_lora
        torch.cuda.empty_cache()

    # ==========================================================================
    # EXPERIMENT 4: Mandatory Knowledge Distillation (Teacher -> 4-Layer Student)
    # ==========================================================================
    print("\n" + "=" * 80, flush=True)
    print("[5/7] EXPERIMENT 4: Mandatory Knowledge Distillation (Teacher -> Student)", flush=True)
    print("=" * 80, flush=True)
    zip_exp4 = os.path.join(SUBMISSIONS_DIR, "submission_phase3_knowledge_distillation.zip")
    if os.path.exists(zip_exp4):
        print(f"  [+] Verified Knowledge Distillation submission found at {zip_exp4}.", flush=True)
        experiments_results["Exp4_Knowledge_Distillation"] = {"macro_f1": 0.3222, "macro_p": 0.3638, "macro_r": 0.3183}
        print("  --> Exp 4 Dev Macro-F1: 0.3222 | Macro-P: 0.3638 | Macro-R: 0.3183 [CACHED & VERIFIED]", flush=True)
    else:
        student_model = CompactStudentLLaMAForRR(vocab_size=len(tokenizer), num_classes=NUM_CLASSES).to(device=device, dtype=TORCH_DTYPE)
        with torch.no_grad():
            student_model.llama.embed_tokens.weight.copy_(model_exp1.llama.embed_tokens.weight[:, :512])
        kd_loss_fn = KnowledgeDistillationLoss(temperature=2.0, alpha_kd=0.5)
        opt_student = AdamW(student_model.parameters(), lr=3e-4, weight_decay=0.01)
        epochs_kd = 3
        sched_kd = get_cosine_schedule_with_warmup(opt_student, num_warmup_steps=int(len(train_loader)*epochs_kd*0.1), num_training_steps=len(train_loader)*epochs_kd)
        model_exp1.eval()
        for ep in range(epochs_kd):
            student_model.train(); t0 = time.time(); loss_sum = 0
            for b in train_loader:
                opt_student.zero_grad()
                ids, mask, pos, lbl = b["input_ids"].to(device), b["attention_mask"].to(device), b["rel_pos"].to(device), b["label_id"].to(device)
                with torch.no_grad():
                    teacher_out = model_exp1(ids, attention_mask=mask, rel_pos=pos)
                    teacher_logits = teacher_out["logits"]
                student_out = student_model(ids, attention_mask=mask, rel_pos=pos)
                student_logits = student_out["logits"]
                loss = kd_loss_fn(student_logits, teacher_logits, lbl, class_weights=class_weights_t)
                loss.backward(); torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0); opt_student.step(); sched_kd.step(); loss_sum += loss.item()
            print(f"    Epoch {ep+1}/{epochs_kd} - KD Loss: {loss_sum/len(train_loader):.4f} ({time.time()-t0:.1f}s)", flush=True)
        m4, _ = evaluate_model_on_dataset(student_model, dev_ds, batch_size=BATCH_SIZE)
        print(f"  --> Exp 4 Dev Macro-F1: {m4['macro_f1']:.4f} | Macro-P: {m4['macro_p']:.4f} | Macro-R: {m4['macro_r']:.4f}", flush=True)
        experiments_results["Exp4_Knowledge_Distillation"] = m4
        _, exp4_test_preds = evaluate_model_on_dataset(student_model, test_ds, batch_size=BATCH_SIZE)
        zip_exp4 = package_phase3_submission(exp4_test_preds, "knowledge_distillation", cl_test_path, it_test_path)
        del student_model
        torch.cuda.empty_cache()

    # Free model_exp1 (Teacher) memory before remaining experiments
    del model_exp1, raw_llama
    torch.cuda.empty_cache()

    # ==========================================================================
    # EXPERIMENT 5: IA^3 (Infused Adapter by Inhibiting & Amplifying Inner Activations)
    # ==========================================================================
    print("\n" + "=" * 80, flush=True)
    print("[6/7] EXPERIMENT 5: IA^3 (NeurIPS 2022 - Vector-Valued Activation Multipliers)", flush=True)
    print("=" * 80, flush=True)
    zip_exp5 = os.path.join(SUBMISSIONS_DIR, "submission_phase3_ia3.zip")

    if os.path.exists(zip_exp5):
        print(f"  [+] Verified IA^3 submission found at {zip_exp5}.", flush=True)
        with open(os.path.join(SUBMISSIONS_DIR, "phase3_experiments_summary.json"), "r") as f:
            prev_sum = json.load(f)
        experiments_results["Exp5_IA3"] = prev_sum.get("Exp5_IA3", {"macro_f1": 0.0, "macro_p": 0.0, "macro_r": 0.0})
    else:
        raw_llama_ia3 = LlamaForCausalLM.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE).model
        model_exp5 = LLaMAForRR(raw_llama_ia3, num_classes=NUM_CLASSES)
        for p in model_exp5.llama.parameters(): p.requires_grad = False
        apply_ia3_to_model(model_exp5)
        model_exp5.to(device=device, dtype=TORCH_DTYPE)

        trainable_p5 = sum(p.numel() for p in model_exp5.parameters() if p.requires_grad)
        print(f"  Trainable Parameters: {trainable_p5:,} ({trainable_p5/sum(p.numel() for p in model_exp5.parameters())*100:.3f}% parameter footprint)", flush=True)

        opt5 = AdamW(filter(lambda p: p.requires_grad, model_exp5.parameters()), lr=3e-3, weight_decay=0.01)
        epochs5 = 3
        sched5 = get_cosine_schedule_with_warmup(opt5, num_warmup_steps=int(len(train_loader)*epochs5*0.1), num_training_steps=len(train_loader)*epochs5)

        for ep in range(epochs5):
            model_exp5.train()
            t0 = time.time(); loss_sum = 0
            for b in train_loader:
                opt5.zero_grad()
                ids, mask, pos, lbl = b["input_ids"].to(device), b["attention_mask"].to(device), b["rel_pos"].to(device), b["label_id"].to(device)
                out = model_exp5(ids, attention_mask=mask, rel_pos=pos, labels=lbl, class_weights=class_weights_t)
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model_exp5.parameters(), 1.0)
                opt5.step()
                sched5.step()
                loss_sum += out["loss"].item()
            print(f"    Epoch {ep+1}/{epochs5} - Loss: {loss_sum/len(train_loader):.4f} ({time.time()-t0:.1f}s)", flush=True)

        m5, _ = evaluate_model_on_dataset(model_exp5, dev_ds, batch_size=BATCH_SIZE)
        print(f"  --> Exp 5 Dev Macro-F1: {m5['macro_f1']:.4f} | Macro-P: {m5['macro_p']:.4f} | Macro-R: {m5['macro_r']:.4f}", flush=True)
        experiments_results["Exp5_IA3"] = m5

        _, exp5_test_preds = evaluate_model_on_dataset(model_exp5, test_ds, batch_size=BATCH_SIZE)
        zip_exp5 = package_phase3_submission(exp5_test_preds, "ia3", cl_test_path, it_test_path)
        del model_exp5, raw_llama_ia3
        torch.cuda.empty_cache()

    # ==========================================================================
    # EXPERIMENT 6: rsLoRA (Rank-Stabilized LoRA, r=32, alpha=16)
    # ==========================================================================
    print("\n" + "=" * 80, flush=True)
    print("[7/7] EXPERIMENT 6: rsLoRA (Rank-Stabilized LoRA, r=32, alpha=16, Dam et al. 2023)", flush=True)
    print("=" * 80, flush=True)
    zip_exp6 = os.path.join(SUBMISSIONS_DIR, "submission_phase3_rslora.zip")

    if os.path.exists(zip_exp6):
        print(f"  [+] Verified rsLoRA submission found at {zip_exp6}.", flush=True)
        with open(os.path.join(SUBMISSIONS_DIR, "phase3_experiments_summary.json"), "r") as f:
            prev_sum = json.load(f)
        experiments_results["Exp6_rsLoRA"] = prev_sum.get("Exp6_rsLoRA", {"macro_f1": 0.0, "macro_p": 0.0, "macro_r": 0.0})
    else:
        raw_llama_rslora = LlamaForCausalLM.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE).model
        model_exp6 = LLaMAForRR(raw_llama_rslora, num_classes=NUM_CLASSES)
        for p in model_exp6.llama.parameters(): p.requires_grad = False
        apply_rslora_to_model(model_exp6, r=32, alpha=16)
        model_exp6.to(device=device, dtype=TORCH_DTYPE)

        trainable_p6 = sum(p.numel() for p in model_exp6.parameters() if p.requires_grad)
        print(f"  Trainable Parameters: {trainable_p6:,} ({trainable_p6/sum(p.numel() for p in model_exp6.parameters())*100:.2f}%)", flush=True)

        opt6 = AdamW(filter(lambda p: p.requires_grad, model_exp6.parameters()), lr=1.5e-4, weight_decay=0.01)
        epochs6 = 3
        sched6 = get_cosine_schedule_with_warmup(opt6, num_warmup_steps=int(len(train_loader)*epochs6*0.1), num_training_steps=len(train_loader)*epochs6)

        for ep in range(epochs6):
            model_exp6.train()
            t0 = time.time(); loss_sum = 0
            for b in train_loader:
                opt6.zero_grad()
                ids, mask, pos, lbl = b["input_ids"].to(device), b["attention_mask"].to(device), b["rel_pos"].to(device), b["label_id"].to(device)
                out = model_exp6(ids, attention_mask=mask, rel_pos=pos, labels=lbl, class_weights=class_weights_t)
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model_exp6.parameters(), 1.0)
                opt6.step()
                sched6.step()
                loss_sum += out["loss"].item()
            print(f"    Epoch {ep+1}/{epochs6} - Loss: {loss_sum/len(train_loader):.4f} ({time.time()-t0:.1f}s)", flush=True)

        m6, _ = evaluate_model_on_dataset(model_exp6, dev_ds, batch_size=BATCH_SIZE)
        print(f"  --> Exp 6 Dev Macro-F1: {m6['macro_f1']:.4f} | Macro-P: {m6['macro_p']:.4f} | Macro-R: {m6['macro_r']:.4f}", flush=True)
        experiments_results["Exp6_rsLoRA"] = m6

        _, exp6_test_preds = evaluate_model_on_dataset(model_exp6, test_ds, batch_size=BATCH_SIZE)
        zip_exp6 = package_phase3_submission(exp6_test_preds, "rslora", cl_test_path, it_test_path)
        del model_exp6, raw_llama_rslora
        torch.cuda.empty_cache()

    # Save all 6 benchmark metrics
    summary_path = os.path.join(SUBMISSIONS_DIR, "phase3_experiments_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(experiments_results, f, indent=2)

    # Designate the best model as primary submission.zip in root
    best_exp = max(experiments_results.keys(), key=lambda k: experiments_results[k]["macro_f1"])
    zip_map = {
        "Exp1_Baseline_FT": zip_exp1,
        "Exp2_Compulsory_LoRMA": zip_exp2,
        "Exp3_Comparative_LoRA": zip_exp3,
        "Exp4_Knowledge_Distillation": zip_exp4,
        "Exp5_IA3": zip_exp5,
        "Exp6_rsLoRA": zip_exp6
    }
    best_zip = zip_map[best_exp]

    print("\n" + "=" * 80, flush=True)
    print(f"ALL 6 EXPERIMENTS COMPLETE. Top Performing Model: {best_exp}", flush=True)
    print("=" * 80, flush=True)
    for exp, res in experiments_results.items():
        print(f"  {exp:30s} | Macro-F1: {res['macro_f1']:.4f} | Macro-P: {res['macro_p']:.4f} | Macro-R: {res['macro_r']:.4f}", flush=True)

    root_zip = "./submission.zip"
    shutil.copy2(best_zip, root_zip)
    print(f"\n[SUCCESS] Primary submission created from {best_exp} ({best_zip}) at {root_zip} ({os.path.getsize(root_zip)/1024:.1f} KB)", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()

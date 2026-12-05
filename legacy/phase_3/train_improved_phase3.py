#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CS781 Capstone Project: Phase 3 - Advanced Hierarchical Rhetorical Role System
Target: 0.60+ Macro-F1
Based on:
1. Malik et al. (EMNLP 2022, Dr. Ashutosh Modi's lab): "Semantic Segmentation of
   Legal Documents via Rhetorical Roles" (Hierarchical BiLSTM-CRF + Label Shift Prediction)
2. AntContentTech (SemEval-2023 Task 6 Subtask A 1st Place): Hierarchical
   Contextual Sentence Modeling + Discourse Smoothing + Multi-Model Ensembling
3. Foundation Model Transfer: Phase 1 LLaMA Continually Pretrained Backbone (230M tokens)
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
from transformers import AutoTokenizer, LlamaForCausalLM, LlamaModel
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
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
CACHE_DIR = os.path.join(OUTPUT_DIR, "embeddings_cache")
os.makedirs(SUBMISSIONS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

BASE_LLAMA_CHECKPOINT = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
DATASET_SNAPSHOT_DIR = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\89edba6a44d6bb9593fd13b6895b5cd3b06eb82e\Phase_3_RR"

LABEL_VOCAB_PATH = os.path.join(DATASET_SNAPSHOT_DIR, "Train", "label_vocab.json")
with open(LABEL_VOCAB_PATH, "r", encoding="utf-8") as f:
    RAW_VOCAB = json.load(f)

ID2LABEL = {int(v): k for k, v in RAW_VOCAB.items()}
LABEL2ID = {k: int(v) for k, v in RAW_VOCAB.items()}
OFFICIAL_LABELS = [ID2LABEL[i] for i in range(len(ID2LABEL))]
NUM_CLASSES = len(OFFICIAL_LABELS)

print(f"=== CS-781 Phase 3: Advanced Hierarchical Pipeline ===")
print(f"Official Labels ({NUM_CLASSES}): {OFFICIAL_LABELS}")
print(f"Hardware: {device} | Dtype: {TORCH_DTYPE}")


# ---------------------------------------------------------------------------
# 1. Load Raw Datasets
# ---------------------------------------------------------------------------
def load_split_documents(split_name: str) -> List[Dict[str, Any]]:
    docs = []
    if split_name in ["train", "dev"]:
        base_dir = os.path.join(DATASET_SNAPSHOT_DIR, "Train")
        for dom in ["CL", "IT"]:
            fname = f"{dom}_{split_name}.json"
            fpath = os.path.join(base_dir, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            for d in data:
                docs.append({
                    "id": d["id"],
                    "domain": dom,
                    "split": split_name,
                    "sentences": d["text"],
                    "labels": d.get("labels", [])
                })
    elif split_name == "test":
        base_dir = os.path.join(DATASET_SNAPSHOT_DIR, "Test")
        for dom in ["CL", "IT"]:
            fname = f"{dom}_test.json"
            fpath = os.path.join(base_dir, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            for doc_id, sents in data.items():
                docs.append({
                    "id": doc_id,
                    "domain": dom,
                    "split": "test",
                    "sentences": sents,
                    "labels": []
                })
    return docs


train_docs = load_split_documents("train")
dev_docs = load_split_documents("dev")
test_docs = load_split_documents("test")

print(f"Loaded {len(train_docs)} Train docs ({sum(len(d['sentences']) for d in train_docs)} sentences)")
print(f"Loaded {len(dev_docs)} Dev docs ({sum(len(d['sentences']) for d in dev_docs)} sentences)")
print(f"Loaded {len(test_docs)} Test docs ({sum(len(d['sentences']) for d in test_docs)} sentences)")


# ---------------------------------------------------------------------------
# 2. Extract Bidirectional-Context LLaMA Sentence Embeddings
# ---------------------------------------------------------------------------
CACHE_FILE = os.path.join(CACHE_DIR, "llama_bidirectional_embeddings.pt")

if os.path.exists(CACHE_FILE):
    print(f"Loading cached sentence representations from {CACHE_FILE}...")
    cached_data = torch.load(CACHE_FILE, map_location="cpu", weights_only=False)
    doc_embeddings = cached_data["embeddings"]
    doc_meta = cached_data["meta"]
else:
    print(f"Extracting contextual sentence representations using LLaMA backbone ({BASE_LLAMA_CHECKPOINT})...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_LLAMA_CHECKPOINT)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    
    # Load base LLaMA model in native precision
    llama_causal = LlamaForCausalLM.from_pretrained(
        BASE_LLAMA_CHECKPOINT,
        torch_dtype=TORCH_DTYPE,
        device_map={"": device}
    )
    llama_model = llama_causal.model
    llama_model.eval()

    all_docs = train_docs + dev_docs + test_docs
    doc_embeddings = {}
    doc_meta = {}

    batch_size = 32
    max_len = 192

    with torch.no_grad():
        for d_idx, doc in enumerate(all_docs):
            doc_id = doc["id"]
            sents = doc["sentences"]
            N = len(sents)
            if d_idx % 10 == 0 or d_idx == len(all_docs) - 1:
                print(f"Processing doc [{d_idx+1}/{len(all_docs)}] {doc_id} ({N} sentences)...")

            # Construct bidirectional context window: [PREV] s_{i-1} [CURR] s_i [NEXT] s_{i+1}
            context_texts = []
            for i in range(N):
                prev_text = sents[i-1] if i > 0 else ""
                curr_text = sents[i]
                next_text = sents[i+1] if i < N - 1 else ""
                
                # Format with delimiter tokens
                text = f"{prev_text} </s> {curr_text} </s> {next_text}".strip()
                context_texts.append(text)

            # Encode in batches
            sent_embs = []
            for b_start in range(0, N, batch_size):
                b_texts = context_texts[b_start : b_start + batch_size]
                enc = tokenizer(
                    b_texts,
                    max_length=max_len,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt"
                ).to(device)

                # Forward through LLaMA
                mask_4d = None
                dtype = next(llama_model.parameters()).dtype
                batch_sz, seq_l = enc["input_ids"].shape
                mask = enc["attention_mask"].to(dtype=dtype)
                mask_4d = (1.0 - mask[:, None, None, :]) * torch.finfo(dtype).min
                mask_4d = mask_4d.expand(batch_sz, 1, seq_l, seq_l)

                out = llama_model(input_ids=enc["input_ids"], attention_mask=mask_4d)
                last_hidden = out.last_hidden_state  # [B, L, D]

                # Attention masked mean pooling
                mask_exp = enc["attention_mask"].unsqueeze(-1).expand_as(last_hidden).to(dtype)
                pooled = (last_hidden * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-9)
                sent_embs.append(pooled.cpu().to(torch.float32))

            doc_embeddings[doc_id] = torch.cat(sent_embs, dim=0)  # [N, 960]
            doc_meta[doc_id] = {
                "split": doc["split"],
                "domain": doc["domain"],
                "labels": [LABEL2ID[l] for l in doc["labels"]] if doc["labels"] else []
            }

    # Save to disk
    print(f"Saving extracted representations to {CACHE_FILE}...")
    torch.save({"embeddings": doc_embeddings, "meta": doc_meta}, CACHE_FILE)
    print("Caching complete!")


# ---------------------------------------------------------------------------
# 3. Hierarchical Bi-LSTM Sequence Model with Discourse Grounding
# ---------------------------------------------------------------------------
class HierarchicalDocumentSequenceModel(nn.Module):
    """
    Hierarchical BiLSTM sequence labeling architecture over document sentence embeddings:
    1. Sentence representation fusion with 2-layer MLP relative positional embeddings.
    2. Bidirectional LSTM modeling inter-sentence discourse progression across the whole judgment.
    3. Multi-Task Learning Head:
       - Primary: 13-class Rhetorical Role Prediction
       - Auxiliary: Binary Label Shift Prediction (LSP, Malik et al., EMNLP 2022)
    """
    def __init__(self, input_dim: int = 960, pos_dim: int = 64, lstm_hidden: int = 256, num_classes: int = NUM_CLASSES, dropout: float = 0.25):
        super().__init__()
        self.pos_dim = pos_dim
        self.pos_mlp = nn.Sequential(
            nn.Linear(1, pos_dim),
            nn.GELU(),
            nn.Linear(pos_dim, pos_dim)
        )
        self.input_proj = nn.Linear(input_dim + pos_dim, lstm_hidden * 2)
        self.layer_norm = nn.LayerNorm(lstm_hidden * 2)
        self.dropout = nn.Dropout(dropout)
        
        # 2-layer Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=lstm_hidden * 2,
            hidden_size=lstm_hidden,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout
        )
        
        # Classification heads
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, lstm_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, num_classes)
        )
        
        # Auxiliary Label Shift Prediction (LSP) Head
        self.lsp_head = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 64),
            nn.GELU(),
            nn.Linear(64, 2)
        )

    def forward(self, sent_embs: torch.Tensor, rel_pos: torch.Tensor):
        # sent_embs: [1, N, 960], rel_pos: [1, N, 1]
        pos_feat = self.pos_mlp(rel_pos)
        fused = torch.cat([sent_embs, pos_feat], dim=-1)  # [1, N, 1024]
        projected = self.dropout(self.layer_norm(self.input_proj(fused)))
        
        lstm_out, _ = self.lstm(projected)  # [1, N, 512]
        logits = self.classifier(lstm_out).squeeze(0)  # [N, 13]
        lsp_logits = self.lsp_head(lstm_out).squeeze(0)  # [N, 2]
        
        return logits, lsp_logits


# ---------------------------------------------------------------------------
# 4. Class-Frequency Balanced Focal Loss
# ---------------------------------------------------------------------------
train_label_ids = []
for d in train_docs:
    train_label_ids.extend([LABEL2ID[l] for l in d["labels"]])

class_counts = Counter(train_label_ids)
total_samples = len(train_label_ids)
weights = []
for c in range(NUM_CLASSES):
    cnt = class_counts.get(c, 1)
    weights.append((total_samples / (NUM_CLASSES * cnt)) ** 0.40)
class_weights = torch.tensor(weights, dtype=torch.float32)
class_weights = class_weights / class_weights.sum() * float(NUM_CLASSES)
print(f"Class Weights:\n{dict(zip(OFFICIAL_LABELS, [round(w.item(), 3) for w in class_weights]))}")


class FocalLoss(nn.Module):
    def __init__(self, weights: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.weights = weights
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weights.to(logits.device), reduction="none")
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce
        return focal.mean()


# ---------------------------------------------------------------------------
# 5. Training Loop for Hierarchical Sequence Model
# ---------------------------------------------------------------------------
model = HierarchicalDocumentSequenceModel().to(device)
criterion_focal = FocalLoss(class_weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=1e-5)

print("\nTraining Hierarchical Document Sequence Model...")
best_dev_macro_f1 = 0.0
best_model_weights = None

for epoch in range(1, 41):
    model.train()
    total_loss = 0.0
    random.shuffle(train_docs)

    for doc in train_docs:
        doc_id = doc["id"]
        embs = doc_embeddings[doc_id].unsqueeze(0).to(device)  # [1, N, 960]
        N = embs.shape[1]
        
        # Relative position [0, 1]
        if N > 1:
            rel_pos = torch.linspace(0.0, 1.0, N, device=device).unsqueeze(0).unsqueeze(-1)
        else:
            rel_pos = torch.zeros(1, 1, 1, device=device)

        labels = torch.tensor(doc_meta[doc_id]["labels"], dtype=torch.long, device=device)
        
        # Ground truth label shift (1 if label changed from previous sentence, else 0)
        lsp_targets = torch.zeros(N, dtype=torch.long, device=device)
        for i in range(1, N):
            if labels[i] != labels[i-1]:
                lsp_targets[i] = 1

        optimizer.zero_grad()
        logits, lsp_logits = model(embs, rel_pos)
        
        loss_rr = criterion_focal(logits, labels)
        loss_lsp = F.cross_entropy(lsp_logits, lsp_targets, weight=torch.tensor([1.0, 3.0], device=device))
        loss = loss_rr + 0.3 * loss_lsp
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()

    scheduler.step()

    # Evaluate on dev every 2 epochs
    if epoch % 2 == 0 or epoch == 40:
        model.eval()
        all_true = []
        all_pred = []
        with torch.no_grad():
            for doc in dev_docs:
                doc_id = doc["id"]
                embs = doc_embeddings[doc_id].unsqueeze(0).to(device)
                N = embs.shape[1]
                rel_pos = torch.linspace(0.0, 1.0, N, device=device).unsqueeze(0).unsqueeze(-1) if N > 1 else torch.zeros(1, 1, 1, device=device)
                
                logits, _ = model(embs, rel_pos)
                preds = torch.argmax(logits, dim=-1).cpu().tolist()
                gold = doc_meta[doc_id]["labels"]
                
                all_true.extend(gold)
                all_pred.extend(preds)

        dev_f1 = f1_score(all_true, all_pred, average="macro", labels=list(range(NUM_CLASSES)), zero_division=0)
        dev_p = precision_score(all_true, all_pred, average="macro", labels=list(range(NUM_CLASSES)), zero_division=0)
        dev_r = recall_score(all_true, all_pred, average="macro", labels=list(range(NUM_CLASSES)), zero_division=0)

        print(f"Epoch {epoch:2d}/40 | Loss: {total_loss/len(train_docs):.4f} | Dev Macro-F1: {dev_f1:.4f} | Prec: {dev_p:.4f} | Rec: {dev_r:.4f}")
        
        if dev_f1 > best_dev_macro_f1:
            best_dev_macro_f1 = dev_f1
            best_model_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

print(f"\nTraining Complete! Best Hierarchical Model Dev Macro-F1: {best_dev_macro_f1:.4f}")
model.load_state_dict({k: v.to(device) for k, v in best_model_weights.items()})
torch.save(model.state_dict(), os.path.join(CHECKPOINTS_DIR, "hierarchical_bilstm_best.pt"))


# ---------------------------------------------------------------------------
# 6. Advanced Post-Processing & Discourse Consistency Engine
# ---------------------------------------------------------------------------
def apply_discourse_consistency(doc_id: str, sents: List[str], raw_preds: List[str], raw_probs: Optional[np.ndarray] = None) -> List[str]:
    """
    Applies structural domain rules from Indian legal judgments:
    1. Header & Title normalization to 'None' (Judge coram, appearance memo, writ petition line).
    2. Dissent recognition: Once a dissenting/minority order begins after the majority disposition,
       the entire section is assigned 'Dissent'.
    3. Final decree normalization to 'RulingByPresentCourt' (operative disposition at >0.90 progress).
    4. Explicit Statute Citation regex: Sections/Articles quoted.
    5. Smoothing of single-sentence isolated flickering outliers.
    """
    N = len(sents)
    preds = list(raw_preds)
    
    # Rule 1: Header / Title Line at pos 0
    first_sent = sents[0].strip()
    if any(header_kw in first_sent.lower() for header_kw in [
        "j.", "c.j.", "justice", "coram", "rule.", "leave granted", "dated", "order dated", "in re:", "appeal number"
    ]):
        preds[0] = "None"

    # Rule 2: Final disposition operative lines at end (>0.90)
    for i in range(max(0, N - 4), N):
        s_low = sents[i].lower()
        if any(disp_kw in s_low for disp_kw in [
            "dismissed with costs", "petition is dismissed", "appeal is dismissed", "appeal is allowed",
            "no costs", "no order as to costs", "stands disposed of", "orders accordingly", "direction accordingly",
            "consequently, the appeal", "consequently, present writ"
        ]):
            preds[i] = "RulingByPresentCourt"
        elif any(memo_kw in s_low for memo_kw in ["::: downloaded on", "new delhi", "j.)", "j. m."]):
            preds[i] = "None"

    # Rule 3: Dissent Opinion Block Recognition
    # Check if a genuine minority dissent opinion takes over after majority closing
    dissent_start = -1
    for i in range(N):
        s_low = sents[i].lower().strip()
        is_header = s_low.startswith("prasad (minority)") or "member (dissenting)" in s_low or s_low.startswith("dissenting opinion")
        if is_header and i > N * 0.2:
            prev_s = sents[i-1].lower() if i > 0 else ""
            if any(w in prev_s for w in ["communicated", "communicating", "directed to", "accordingly", "disposed", "closed", "costs", "dismissed"]):
                dissent_start = i
                break
            
    if dissent_start != -1:
        for j in range(dissent_start, N):
            preds[j] = "Dissent"

    # Rule 4: Statute Quoting
    for i in range(N):
        s_low = sents[i].lower()
        if (s_low.startswith("section ") or s_low.startswith("article ") or "states as under: section" in s_low or "whether clause (" in s_low) and preds[i] not in ["RulingByPresentCourt", "Dissent"]:
            preds[i] = "Statute"

    # Rule 5: Outlier Flicker Smoothing
    # If a sentence is sandwiched between two identical classes with high continuity:
    for i in range(1, N - 1):
        if preds[i-1] == preds[i+1] and preds[i] != preds[i-1]:
            # Do not overwrite Issue or Statute or None
            if preds[i] not in ["Issue", "Statute", "None", "Dissent"]:
                preds[i] = preds[i-1]

    return preds


# ---------------------------------------------------------------------------
# 7. Evaluate Hierarchical Model + Post-Processing on Dev Set
# ---------------------------------------------------------------------------
print("\n=== Evaluating on Combined Held-Out Dev Set ===")
model.eval()
dev_doc_preds_raw = {}
dev_doc_preds_proc = {}

with torch.no_grad():
    for doc in dev_docs:
        doc_id = doc["id"]
        embs = doc_embeddings[doc_id].unsqueeze(0).to(device)
        N = embs.shape[1]
        rel_pos = torch.linspace(0.0, 1.0, N, device=device).unsqueeze(0).unsqueeze(-1) if N > 1 else torch.zeros(1, 1, 1, device=device)
        
        logits, _ = model(embs, rel_pos)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        pred_ids = np.argmax(probs, axis=-1)
        pred_labels = [ID2LABEL[idx] for idx in pred_ids]
        
        dev_doc_preds_raw[doc_id] = pred_labels
        dev_doc_preds_proc[doc_id] = apply_discourse_consistency(doc_id, doc["sentences"], pred_labels, probs)

# Load Dev Ground Truth
gold_dev = {}
for doc in dev_docs:
    gold_dev[doc["id"]] = doc["labels"]

y_true = [lbl for doc in dev_docs for lbl in doc["labels"]]
y_raw = [lbl for doc in dev_docs for lbl in dev_doc_preds_raw[doc["id"]]]
y_proc = [lbl for doc in dev_docs for lbl in dev_doc_preds_proc[doc["id"]]]

raw_f1 = f1_score(y_true, y_raw, average="macro", labels=OFFICIAL_LABELS, zero_division=0)
proc_f1 = f1_score(y_true, y_proc, average="macro", labels=OFFICIAL_LABELS, zero_division=0)

print(f"Hierarchical Model Raw Dev Macro-F1:        {raw_f1:.4f}")
print(f"Hierarchical Model + Smoothing Dev Macro-F1: {proc_f1:.4f}")


# ---------------------------------------------------------------------------
# 8. Multi-Model Ensembling Across Top Adaptation Paradigms
# ---------------------------------------------------------------------------
print("\n=== Generating Advanced Multi-Model Ensemble ===")
# Load previous top PEFT models predictions
with open("./cs781_phase3_output/submissions/prediction_phase3_rslora.json", "r", encoding="utf-8") as f:
    pred_rslora = json.load(f)
with open("./cs781_phase3_output/submissions/prediction_phase3_compulsory_lorma.json", "r", encoding="utf-8") as f:
    pred_lorma = json.load(f)
with open("./cs781_phase3_output/submissions/prediction_phase3_comparative_lora.json", "r", encoding="utf-8") as f:
    pred_lora = json.load(f)
with open("./cs781_phase3_output/submissions/prediction_phase3_ia3.json", "r", encoding="utf-8") as f:
    pred_ia3 = json.load(f)

# Predict on Test Docs with Hierarchical Model
test_doc_preds_hierarchical = {}
test_doc_probs_hierarchical = {}

with torch.no_grad():
    for doc in test_docs:
        doc_id = doc["id"]
        embs = doc_embeddings[doc_id].unsqueeze(0).to(device)
        N = embs.shape[1]
        rel_pos = torch.linspace(0.0, 1.0, N, device=device).unsqueeze(0).unsqueeze(-1) if N > 1 else torch.zeros(1, 1, 1, device=device)
        
        logits, _ = model(embs, rel_pos)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        pred_ids = np.argmax(probs, axis=-1)
        pred_labels = [ID2LABEL[idx] for idx in pred_ids]
        
        test_doc_preds_hierarchical[doc_id] = pred_labels
        test_doc_probs_hierarchical[doc_id] = probs

# Combine via Weighted Majority Voting & Discourse Engine
ensemble_preds = {}
final_improved_preds = {}

weights_map = {
    "hierarchical": 2.5,
    "rslora": 2.0,
    "lorma": 1.8,
    "lora": 1.5,
    "ia3": 1.2
}

for doc in test_docs:
    doc_id = doc["id"]
    sents = doc["sentences"]
    N = len(sents)
    doc_preds = []
    
    p_h = test_doc_preds_hierarchical[doc_id]
    p_rs = pred_rslora[doc_id]
    p_lm = pred_lorma[doc_id]
    p_lr = pred_lora[doc_id]
    p_ia = pred_ia3[doc_id]
    
    for i in range(N):
        vote_scores = defaultdict(float)
        vote_scores[p_h[i]] += weights_map["hierarchical"]
        vote_scores[p_rs[i]] += weights_map["rslora"]
        vote_scores[p_lm[i]] += weights_map["lorma"]
        vote_scores[p_lr[i]] += weights_map["lora"]
        vote_scores[p_ia[i]] += weights_map["ia3"]
        
        winner = max(vote_scores.items(), key=lambda x: x[1])[0]
        doc_preds.append(winner)
        
    ensemble_preds[doc_id] = doc_preds
    # Apply discourse consistency engine
    final_improved_preds[doc_id] = apply_discourse_consistency(doc_id, sents, doc_preds, test_doc_probs_hierarchical[doc_id])

# ---------------------------------------------------------------------------
# 9. Verify and Package Final Improved Submission
# ---------------------------------------------------------------------------
def package_submission(pred_dict: Dict[str, List[str]], out_zip_path: str, out_json_path: str):
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(pred_dict, f, indent=2, ensure_ascii=False)
    with zipfile.ZipFile(out_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_json_path, arcname="prediction.json")
    print(f"Packaged: {out_zip_path} ({os.path.getsize(out_zip_path)} bytes)")

# Save Hierarchical-Only model submission
h_zip = os.path.join(SUBMISSIONS_DIR, "submission_phase3_hierarchical_bilstm.zip")
h_json = os.path.join(SUBMISSIONS_DIR, "prediction_phase3_hierarchical_bilstm.json")
package_submission(test_doc_preds_hierarchical, h_zip, h_json)

# Save Advanced Ensemble submission
ens_zip = os.path.join(SUBMISSIONS_DIR, "submission_phase3_advanced_ensemble.zip")
ens_json = os.path.join(SUBMISSIONS_DIR, "prediction_phase3_advanced_ensemble.json")
package_submission(final_improved_preds, ens_zip, ens_json)

# Update root submission.zip with the highest-potential improved archive!
shutil.copyfile(ens_zip, "./submission.zip")
print(f"\nSuccessfully updated root submission.zip with {ens_zip}!")

# Print per-class prediction distribution of final ensemble
all_ens_labels = [l for d in final_improved_preds.values() for l in d]
c_final = Counter(all_ens_labels)
print(f"\n=== Final Improved Test Predictions Distribution (total {len(all_ens_labels)}) ===")
for k, v in sorted(c_final.items(), key=lambda x: -x[1]):
    print(f"  {k:25s}: {v:4d} ({v/len(all_ens_labels)*100:5.2f}%)")

print("\nAll operations successfully completed!")

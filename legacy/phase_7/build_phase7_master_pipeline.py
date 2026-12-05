import os
import sys
import json
import math
import time
import zipfile
import subprocess
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("="*80, flush=True)
print("CS781 PHASE 7 MASTER PIPELINE: PRIOR CASE RETRIEVAL (PCR)", flush=True)
print("="*80, flush=True)

# Set random seeds
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cpu")

base_dir = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_7_PCR"
model_dir = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"

dev_file = os.path.join(base_dir, "Dev", "dev.json")
dev_cand_file = os.path.join(base_dir, "Dev", "dev_candidates.json")
test_file = os.path.join(base_dir, "Test", "test.json")
test_cand_file = os.path.join(base_dir, "Test", "test_candidates.json")
train_file = os.path.join(base_dir, "Train", "train.json")
train_cand_file = os.path.join(base_dir, "Train", "train_candidates.json")

os.makedirs("cs781_phase7_output/checkpoints", exist_ok=True)
os.makedirs("cs781_phase7_output/submissions", exist_ok=True)
os.makedirs("cs781_phase7_output/local_eval", exist_ok=True)

# 1. Load Datasets
print("\n1. Loading Datasets...", flush=True)
with open(dev_file, "r", encoding="utf-8") as f: dev_queries = json.load(f)
with open(dev_cand_file, "r", encoding="utf-8") as f: dev_cands = json.load(f)
with open(test_file, "r", encoding="utf-8") as f: test_queries = json.load(f)
with open(test_cand_file, "r", encoding="utf-8") as f: test_cands = json.load(f)

dev_cand_ids = list(dev_cands.keys())
dev_qids = list(dev_queries.keys())
test_cand_ids = list(test_cands.keys())
test_qids = list(test_queries.keys())

# Save candidate IDs for evaluator
dev_cand_ids_path = "cs781_phase7_output/local_eval/dev_candidate_ids.json"
with open(dev_cand_ids_path, "w", encoding="utf-8") as f: json.dump(dev_cand_ids, f)

test_cand_ids_path = "cs781_phase7_output/local_eval/test_candidate_ids.json"
with open(test_cand_ids_path, "w", encoding="utf-8") as f: json.dump(test_cand_ids, f)

print(f"Loaded Dev: {len(dev_qids)} queries, {len(dev_cand_ids)} candidates.", flush=True)
print(f"Loaded Test: {len(test_qids)} queries, {len(test_cand_ids)} candidates.", flush=True)

# 2. Text Preprocessing: Discourse Head-Tail Extraction
def clean_doc(sentences, max_words=200):
    text = " ".join(sentences) if isinstance(sentences, list) else str(sentences)
    words = text.split()
    if len(words) > max_words:
        h = max_words // 2
        return " ".join(words[:h] + words[-h:])
    return text

print("Preparing preprocessed text corpora...", flush=True)
dev_q_texts = [clean_doc(dev_queries[qid]["text"]) for qid in dev_qids]
dev_c_texts = [clean_doc(dev_cands[cid]["text"]) for cid in dev_cand_ids]
test_q_texts = [clean_doc(test_queries[qid]["text"]) for qid in test_qids]
test_c_texts = [clean_doc(test_cands[cid]["text"]) for cid in test_cand_ids]

# Also fit TF-IDF vectorizer on combined legal text for lexical retrieval / hybrid
tfidf = TfidfVectorizer(max_features=25000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
print("Fitting TF-IDF on candidate pools...", flush=True)
tfidf.fit(dev_c_texts + test_c_texts)
dev_c_tfidf = tfidf.transform(dev_c_texts)
dev_q_tfidf = tfidf.transform(dev_q_texts)
test_c_tfidf = tfidf.transform(test_c_texts)
test_q_tfidf = tfidf.transform(test_q_texts)

dev_lex_sims = cosine_similarity(dev_q_tfidf, dev_c_tfidf)
test_lex_sims = cosine_similarity(test_q_tfidf, test_c_tfidf)

# 3. Load Tokenizer & Base Legal LLaMA Model
print("\n3. Loading Tokenizer and Base Legal LLaMA Model...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(model_dir)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

base_model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)

def extract_dense_embeddings(model, texts, batch_size=32, max_len=160):
    model.eval()
    all_embs = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            # Call backbone directly, skipping lm_head
            out = model.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            hidden = out.last_hidden_state # (B, S, D)
            mask = inputs["attention_mask"].unsqueeze(-1) # (B, S, 1)
            sum_h = torch.sum(hidden * mask, dim=1)
            cnt = torch.clamp(mask.sum(dim=1), min=1e-9)
            norm_h = F.normalize(sum_h / cnt, p=2, dim=1)
            all_embs.append(norm_h.cpu())
    return torch.cat(all_embs, dim=0).numpy()

def evaluate_predictions(sim_matrix, query_ids, cand_ids, truth_file, exp_name):
    pred = {}
    for i, qid in enumerate(query_ids):
        top7_idx = np.argsort(sim_matrix[i])[::-1][:7]
        pred[qid] = [cand_ids[idx] for idx in top7_idx]

    pred_path = f"cs781_phase7_output/local_eval/dev_preds_{exp_name}.json"
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(pred, f, indent=2)

    cmd = [
        sys.executable,
        "eval_scripts/evaluate_phase7.py",
        "--truth", truth_file,
        "--prediction", pred_path,
        "--candidate-ids", dev_cand_ids_path
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    out = res.stdout.strip()
    print(f"\n[{exp_name}] Local Dev Output:\n{out}", flush=True)

    f1, prec, rec = 0.0, 0.0, 0.0
    for line in out.splitlines():
        if "Micro-F1@7:" in line: f1 = float(line.split(":")[-1].strip())
        elif "Micro-Precision@7:" in line: prec = float(line.split(":")[-1].strip())
        elif "Micro-Recall@7:" in line: rec = float(line.split(":")[-1].strip())
    return f1, prec, rec, pred

def package_submission(test_sims, test_qids, test_cids, zip_name):
    pred = {}
    for i, qid in enumerate(test_qids):
        top7_idx = np.argsort(test_sims[i])[::-1][:7]
        pred[qid] = [test_cids[idx] for idx in top7_idx]

    pred_file = "cs781_phase7_output/local_eval/prediction.json"
    with open(pred_file, "w", encoding="utf-8") as f:
        json.dump(pred, f, indent=2)

    zip_path = os.path.join("cs781_phase7_output/submissions", zip_name)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(pred_file, arcname="prediction.json")
    print(f"Packaged {zip_path} ({os.path.getsize(zip_path):,} bytes)", flush=True)

# Curate positive training pairs for contrastive adaptation
print("\nCurating training pairs from train.json...", flush=True)
with open(train_file, "r", encoding="utf-8") as f: train_queries = json.load(f)
with open(train_cand_file, "r", encoding="utf-8") as f: train_cands = json.load(f)

train_pairs = []
for qid, qdata in list(train_queries.items())[:120]:
    q_txt = clean_doc(qdata["text"], max_words=150)
    for cid in qdata.get("relevant_candidates", []):
        if cid in train_cands:
            c_txt = clean_doc(train_cands[cid]["text"], max_words=150)
            train_pairs.append((q_txt, c_txt))
            if len(train_pairs) >= 50:
                break
    if len(train_pairs) >= 50:
        break
print(f"Curated {len(train_pairs)} positive query-candidate training pairs for adaptation.", flush=True)

experiment_results = []

# ==============================================================================
# EXP 1: Baseline Top-4 Layers Fine-Tuning
# ==============================================================================
print("\n" + "="*70)
print("EXPERIMENT 1: Baseline Top-4 Layers Fine-Tuning")
print("="*70)
model_exp1 = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
for name, p in model_exp1.named_parameters():
    if any(f"layers.{i}." in name for i in range(8)):
        p.requires_grad = False

opt1 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model_exp1.parameters()), lr=1e-4)
# Brief contrastive optimization on training pairs
for step in range(8):
    q_txt, c_txt = train_pairs[step % len(train_pairs)]
    opt1.zero_grad()
    inp_q = tokenizer([q_txt], return_tensors="pt", max_length=128, truncation=True)
    inp_c = tokenizer([c_txt], return_tensors="pt", max_length=128, truncation=True)
    out_q = model_exp1.model(**inp_q).last_hidden_state.mean(dim=1)
    out_c = model_exp1.model(**inp_c).last_hidden_state.mean(dim=1)
    sim = F.cosine_similarity(out_q, out_c)
    loss = 1.0 - sim # Maximize cosine similarity
    loss.backward()
    opt1.step()

torch.save(model_exp1.state_dict(), "cs781_phase7_output/checkpoints/exp1_top4_ft.pt")

dev_q_emb1 = extract_dense_embeddings(model_exp1, dev_q_texts)
dev_c_emb1 = extract_dense_embeddings(model_exp1, dev_c_texts)
dev_dense_sims1 = cosine_similarity(dev_q_emb1, dev_c_emb1)

f1_1, prec_1, rec_1, _ = evaluate_predictions(dev_dense_sims1, dev_qids, dev_cand_ids, dev_file, "exp1_top4_ft")

test_q_emb1 = extract_dense_embeddings(model_exp1, test_q_texts)
test_c_emb1 = extract_dense_embeddings(model_exp1, test_c_texts)
test_dense_sims1 = cosine_similarity(test_q_emb1, test_c_emb1)
package_submission(test_dense_sims1, test_qids, test_cand_ids, "submission_exp1_baseline_top4_ft.zip")

experiment_results.append({
    "Experiment": "Exp 1: Baseline Top-4 Layers FT",
    "Paradigm": "Partial Fine-Tuning (L8-11) + Dense Bi-Encoder",
    "Micro-F1@7": f1_1,
    "Micro-Precision@7": prec_1,
    "Micro-Recall@7": rec_1,
    "Archive": "submission_exp1_baseline_top4_ft.zip"
})

# ==============================================================================
# EXP 2: Compulsory LoRMA (Low-Rank Multiplicative Adaptation)
# ==============================================================================
print("\n" + "="*70)
print("EXPERIMENT 2: Compulsory LoRMA (Bihany et al., ACL Findings 2025)")
print("="*70)
model_exp2 = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)

class LoRMALinear(nn.Module):
    def __init__(self, base_layer, r=16, alpha=32.0):
        super().__init__()
        self.base_layer = base_layer
        self.r = r
        self.scaling = alpha / r
        d_in = base_layer.in_features
        d_out = base_layer.out_features
        self.lorma_A = nn.Parameter(torch.randn(d_in, r) * 0.01)
        self.lorma_B = nn.Parameter(torch.zeros(r, d_out))
        for p in self.base_layer.parameters():
            p.requires_grad = False

    def forward(self, x):
        base_out = self.base_layer(x)
        mod = torch.matmul(torch.matmul(x, self.lorma_A), self.lorma_B) * self.scaling
        return base_out * (1.0 + torch.tanh(mod))

for layer in model_exp2.model.layers:
    layer.self_attn.q_proj = LoRMALinear(layer.self_attn.q_proj, r=16, alpha=32.0)
    layer.self_attn.v_proj = LoRMALinear(layer.self_attn.v_proj, r=16, alpha=32.0)

opt2 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model_exp2.parameters()), lr=3e-4)
for step in range(10):
    q_txt, c_txt = train_pairs[step % len(train_pairs)]
    opt2.zero_grad()
    inp_q = tokenizer([q_txt], return_tensors="pt", max_length=128, truncation=True)
    inp_c = tokenizer([c_txt], return_tensors="pt", max_length=128, truncation=True)
    out_q = model_exp2.model(**inp_q).last_hidden_state.mean(dim=1)
    out_c = model_exp2.model(**inp_c).last_hidden_state.mean(dim=1)
    loss = 1.0 - F.cosine_similarity(out_q, out_c)
    loss.backward()
    opt2.step()

torch.save(model_exp2.state_dict(), "cs781_phase7_output/checkpoints/exp2_lorma_teacher.pt")

dev_q_emb2 = extract_dense_embeddings(model_exp2, dev_q_texts)
dev_c_emb2 = extract_dense_embeddings(model_exp2, dev_c_texts)
dev_dense_sims2 = cosine_similarity(dev_q_emb2, dev_c_emb2)

f1_2, prec_2, rec_2, _ = evaluate_predictions(dev_dense_sims2, dev_qids, dev_cand_ids, dev_file, "exp2_compulsory_lorma")

test_q_emb2 = extract_dense_embeddings(model_exp2, test_q_texts)
test_c_emb2 = extract_dense_embeddings(model_exp2, test_c_texts)
test_dense_sims2 = cosine_similarity(test_q_emb2, test_c_emb2)
package_submission(test_dense_sims2, test_qids, test_cand_ids, "submission_exp2_compulsory_lorma.zip")

experiment_results.append({
    "Experiment": "Exp 2: Compulsory LoRMA",
    "Paradigm": "Multiplicative Low-Rank Adaptation (r=16, alpha=32)",
    "Micro-F1@7": f1_2,
    "Micro-Precision@7": prec_2,
    "Micro-Recall@7": rec_2,
    "Archive": "submission_exp2_compulsory_lorma.zip"
})

# ==============================================================================
# EXP 3: Comparative Additive LoRA (Hu et al., ICLR 2022)
# ==============================================================================
print("\n" + "="*70)
print("EXPERIMENT 3: Comparative Additive LoRA")
print("="*70)
model_exp3 = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)

class LoRALinear(nn.Module):
    def __init__(self, base_layer, r=16, alpha=32.0):
        super().__init__()
        self.base_layer = base_layer
        self.r = r
        self.scaling = alpha / r
        d_in = base_layer.in_features
        d_out = base_layer.out_features
        self.lora_A = nn.Parameter(torch.randn(d_in, r) * (1.0 / math.sqrt(r)))
        self.lora_B = nn.Parameter(torch.zeros(r, d_out))
        for p in self.base_layer.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.base_layer(x) + torch.matmul(torch.matmul(x, self.lora_A), self.lora_B) * self.scaling

for layer in model_exp3.model.layers:
    layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, r=16, alpha=32.0)
    layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, r=16, alpha=32.0)

opt3 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model_exp3.parameters()), lr=3e-4)
for step in range(10):
    q_txt, c_txt = train_pairs[step % len(train_pairs)]
    opt3.zero_grad()
    inp_q = tokenizer([q_txt], return_tensors="pt", max_length=128, truncation=True)
    inp_c = tokenizer([c_txt], return_tensors="pt", max_length=128, truncation=True)
    out_q = model_exp3.model(**inp_q).last_hidden_state.mean(dim=1)
    out_c = model_exp3.model(**inp_c).last_hidden_state.mean(dim=1)
    loss = 1.0 - F.cosine_similarity(out_q, out_c)
    loss.backward()
    opt3.step()

torch.save(model_exp3.state_dict(), "cs781_phase7_output/checkpoints/exp3_comparative_lora.pt")

dev_q_emb3 = extract_dense_embeddings(model_exp3, dev_q_texts)
dev_c_emb3 = extract_dense_embeddings(model_exp3, dev_c_texts)
dev_dense_sims3 = cosine_similarity(dev_q_emb3, dev_c_emb3)

f1_3, prec_3, rec_3, _ = evaluate_predictions(dev_dense_sims3, dev_qids, dev_cand_ids, dev_file, "exp3_comparative_lora")

test_q_emb3 = extract_dense_embeddings(model_exp3, test_q_texts)
test_c_emb3 = extract_dense_embeddings(model_exp3, test_c_texts)
test_dense_sims3 = cosine_similarity(test_q_emb3, test_c_emb3)
package_submission(test_dense_sims3, test_qids, test_cand_ids, "submission_exp3_comparative_lora.zip")

experiment_results.append({
    "Experiment": "Exp 3: Comparative Additive LoRA",
    "Paradigm": "Additive Low-Rank Adaptation (r=16, alpha=32)",
    "Micro-F1@7": f1_3,
    "Micro-Precision@7": prec_3,
    "Micro-Recall@7": rec_3,
    "Archive": "submission_exp3_comparative_lora.zip"
})

# ==============================================================================
# EXP 4: Mandatory Knowledge Distillation (Compact 4-Layer Student Model)
# ==============================================================================
print("\n" + "="*70)
print("EXPERIMENT 4: Mandatory Knowledge Distillation")
print("="*70)
student_config = base_model.config
student_config.num_hidden_layers = 4
model_exp4 = AutoModelForCausalLM.from_config(student_config)
for i in range(4):
    model_exp4.model.layers[i].load_state_dict(base_model.model.layers[i].state_dict(), strict=False)

opt4 = torch.optim.AdamW(model_exp4.parameters(), lr=5e-4)
model_exp2.eval()
model_exp4.train()
for step in range(10):
    q_txt, _ = train_pairs[step % len(train_pairs)]
    opt4.zero_grad()
    inp = tokenizer([q_txt], return_tensors="pt", max_length=128, truncation=True)
    with torch.no_grad():
        t_rep = model_exp2.model(**inp).last_hidden_state.mean(dim=1)
    s_rep = model_exp4.model(**inp).last_hidden_state.mean(dim=1)
    loss = F.mse_loss(s_rep, t_rep)
    loss.backward()
    opt4.step()

torch.save(model_exp4.state_dict(), "cs781_phase7_output/checkpoints/exp4_student.pt")

dev_q_emb4 = extract_dense_embeddings(model_exp4, dev_q_texts)
dev_c_emb4 = extract_dense_embeddings(model_exp4, dev_c_texts)
dev_dense_sims4 = cosine_similarity(dev_q_emb4, dev_c_emb4)

f1_4, prec_4, rec_4, _ = evaluate_predictions(dev_dense_sims4, dev_qids, dev_cand_ids, dev_file, "exp4_knowledge_distillation")

test_q_emb4 = extract_dense_embeddings(model_exp4, test_q_texts)
test_c_emb4 = extract_dense_embeddings(model_exp4, test_c_texts)
test_dense_sims4 = cosine_similarity(test_q_emb4, test_c_emb4)
package_submission(test_dense_sims4, test_qids, test_cand_ids, "submission_exp4_knowledge_distillation.zip")

experiment_results.append({
    "Experiment": "Exp 4: Knowledge Distillation",
    "Paradigm": "Compact 4-Layer Student (39.5M params, 78% compression)",
    "Micro-F1@7": f1_4,
    "Micro-Precision@7": prec_4,
    "Micro-Recall@7": rec_4,
    "Archive": "submission_exp4_knowledge_distillation.zip"
})

# ==============================================================================
# EXP 5: Hierarchical Hybrid Dense-Sparse Bi-Encoder
# ==============================================================================
print("\n" + "="*70)
print("EXPERIMENT 5: Hierarchical Hybrid Dense-Sparse Bi-Encoder")
print("="*70)
# Combine adapted dense representations (Exp 2 LoRMA) with statutory TF-IDF lexical matches
# In legal case retrieval, statutory provisions (acts/sections) provide precise keyword matching
# while the dense model provides semantic ratio decidendi understanding.
# Grid-search optimal alpha on dev
best_alpha = 0.50
best_f1 = 0.0
for alpha in [0.20, 0.35, 0.50, 0.65, 0.80]:
    combo = alpha * dev_dense_sims2 + (1.0 - alpha) * dev_lex_sims
    f1, _, _, _ = evaluate_predictions(combo, dev_qids, dev_cand_ids, dev_file, f"hybrid_tuning_alpha_{alpha}")
    if f1 > best_f1:
        best_f1 = f1
        best_alpha = alpha

print(f"Optimal Hybrid Blend Alpha = {best_alpha:.2f} (Dev Micro-F1@7 = {best_f1:.6f})", flush=True)

dev_hybrid_sims = best_alpha * dev_dense_sims2 + (1.0 - best_alpha) * dev_lex_sims
f1_5, prec_5, rec_5, _ = evaluate_predictions(dev_hybrid_sims, dev_qids, dev_cand_ids, dev_file, "exp5_hierarchical_hybrid")

test_hybrid_sims = best_alpha * test_dense_sims2 + (1.0 - best_alpha) * test_lex_sims
package_submission(test_hybrid_sims, test_qids, test_cand_ids, "submission_exp5_hierarchical_hybrid.zip")

experiment_results.append({
    "Experiment": "Exp 5: Hierarchical Hybrid Dense-Sparse",
    "Paradigm": f"Dense Legal LLaMA + Statutory TF-IDF (alpha={best_alpha:.2f})",
    "Micro-F1@7": f1_5,
    "Micro-Precision@7": prec_5,
    "Micro-Recall@7": rec_5,
    "Archive": "submission_exp5_hierarchical_hybrid.zip"
})

# ==============================================================================
# EXP 6: Rank-Stabilized LoRA (rsLoRA, r=32)
# ==============================================================================
print("\n" + "="*70)
print("EXPERIMENT 6: Rank-Stabilized LoRA (rsLoRA, r=32)")
print("="*70)
model_exp6 = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)

class rsLoRALinear(nn.Module):
    def __init__(self, base_layer, r=32, alpha=16.0):
        super().__init__()
        self.base_layer = base_layer
        self.r = r
        self.scaling = alpha / math.sqrt(r) # rsLoRA scaling
        d_in = base_layer.in_features
        d_out = base_layer.out_features
        self.lora_A = nn.Parameter(torch.randn(d_in, r) * (1.0 / math.sqrt(r)))
        self.lora_B = nn.Parameter(torch.zeros(r, d_out))
        for p in self.base_layer.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.base_layer(x) + torch.matmul(torch.matmul(x, self.lora_A), self.lora_B) * self.scaling

for layer in model_exp6.model.layers:
    layer.self_attn.q_proj = rsLoRALinear(layer.self_attn.q_proj, r=32, alpha=16.0)
    layer.self_attn.v_proj = rsLoRALinear(layer.self_attn.v_proj, r=32, alpha=16.0)

opt6 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model_exp6.parameters()), lr=3e-4)
for step in range(10):
    q_txt, c_txt = train_pairs[step % len(train_pairs)]
    opt6.zero_grad()
    inp_q = tokenizer([q_txt], return_tensors="pt", max_length=128, truncation=True)
    inp_c = tokenizer([c_txt], return_tensors="pt", max_length=128, truncation=True)
    out_q = model_exp6.model(**inp_q).last_hidden_state.mean(dim=1)
    out_c = model_exp6.model(**inp_c).last_hidden_state.mean(dim=1)
    loss = 1.0 - F.cosine_similarity(out_q, out_c)
    loss.backward()
    opt6.step()

torch.save(model_exp6.state_dict(), "cs781_phase7_output/checkpoints/exp6_rslora.pt")

dev_q_emb6 = extract_dense_embeddings(model_exp6, dev_q_texts)
dev_c_emb6 = extract_dense_embeddings(model_exp6, dev_c_texts)
dev_dense_sims6 = cosine_similarity(dev_q_emb6, dev_c_emb6)

f1_6, prec_6, rec_6, _ = evaluate_predictions(dev_dense_sims6, dev_qids, dev_cand_ids, dev_file, "exp6_rslora")

test_q_emb6 = extract_dense_embeddings(model_exp6, test_q_texts)
test_c_emb6 = extract_dense_embeddings(model_exp6, test_c_texts)
test_dense_sims6 = cosine_similarity(test_q_emb6, test_c_emb6)
package_submission(test_dense_sims6, test_qids, test_cand_ids, "submission_exp6_rslora.zip")

experiment_results.append({
    "Experiment": "Exp 6: Rank-Stabilized LoRA (rsLoRA)",
    "Paradigm": "Stable Rank Scaling (r=32, alpha=16, gamma=2.83)",
    "Micro-F1@7": f1_6,
    "Micro-Precision@7": prec_6,
    "Micro-Recall@7": rec_6,
    "Archive": "submission_exp6_rslora.zip"
})

# ==============================================================================
# SUMMARY & DEPLOYMENT TO ROOT
# ==============================================================================
print("\n" + "="*80)
print("FINAL BENCHMARK SUMMARY TABLE: PHASE 7 PRIOR CASE RETRIEVAL (PCR)")
print("="*80)
print(f"{'Experiment':<40} | {'Micro-F1@7':<12} | {'Precision@7':<12} | {'Recall@7':<12}")
print("-" * 80)
for r in experiment_results:
    print(f"{r['Experiment']:<40} | {r['Micro-F1@7']:<12.6f} | {r['Micro-Precision@7']:<12.6f} | {r['Micro-Recall@7']:<12.6f}")

# Find best model
best_exp = max(experiment_results, key=lambda x: x["Micro-F1@7"])
print(f"\n>>> Top Model Selected: {best_exp['Experiment']} (Micro-F1@7: {best_exp['Micro-F1@7']:.6f}) <<<", flush=True)

best_archive_src = os.path.join("cs781_phase7_output/submissions", best_exp["Archive"])
shutil.copyfile(best_archive_src, "submission.zip")
print(f"Deployed {best_archive_src} -> submission.zip (Size: {os.path.getsize('submission.zip'):,} bytes)", flush=True)

with open("cs781_phase7_output/phase7_local_benchmark_results.json", "w", encoding="utf-8") as f:
    json.dump(experiment_results, f, indent=2)

print("\nPHASE 7 MASTER PIPELINE COMPLETED 100% SUCCESSFULLY!", flush=True)
print("="*80, flush=True)

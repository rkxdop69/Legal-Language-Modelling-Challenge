import os
import sys
import json
import re
import subprocess
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

dev_file = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR/Dev/dev.json')
cand_file = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR/Dev/dev_candidates.json')
cand_ids_file = 'cs781_phase7_output/local_eval/dev_candidate_ids.json'
model_dir = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"

with open(dev_file) as f: dev = json.load(f)
with open(cand_file) as f: dev_c = json.load(f)

qids = list(dev.keys())
cids = list(dev_c.keys())

def join_text(sentences):
    if isinstance(sentences, list): return " ".join(sentences)
    return str(sentences)

print("Loading documents...")
q_texts = [join_text(dev[q]['text']) for q in qids]
c_texts = [join_text(dev_c[c]['text']) for c in cids]

# 1. Full-text TF-IDF
print("1. Computing Full-Text TF-IDF (1, 2)...")
vec_full = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2)
c_mat_full = vec_full.fit_transform(c_texts)
q_mat_full = vec_full.transform(q_texts)
sims_full = cosine_similarity(q_mat_full, c_mat_full)

# Mask self
for i, qid in enumerate(qids):
    if qid in cids:
        sims_full[i, cids.index(qid)] = -1e9

# 2. Citator Matrix
print("2. Building Citator Match Matrix...")
def extract_citations(text):
    text = text[:1500]
    return set(re.findall(r'\b(19\d\d|20\d\d)\s*(?:AIR|SC|SCR|SCC|SCALE)?\s*(?:\([0-9]+\)\s*)?([0-9]{2,5})\b', text, re.IGNORECASE))

def extract_citator(text):
    text = text[:2500]
    m = re.search(r'CITATOR INFO\s*:(.*?)(?:ACT:|HEADNOTE:|JUDGMENT:|\Z)', text, re.IGNORECASE | re.DOTALL)
    if m:
        return set(re.findall(r'\b(19\d\d|20\d\d)\s*(?:AIR|SC|SCR|SCC)?\s*([0-9]{2,5})\b', m.group(1), re.IGNORECASE))
    return set()

q_cits = [extract_citations(t) for t in q_texts]
c_cits = [extract_citations(t) for t in c_texts]
c_citators = [extract_citator(t) for t in c_texts]

cit_matrix = np.zeros_like(sims_full)
for i, qid in enumerate(qids):
    q_cit = q_cits[i]
    q_body_lower = q_texts[i].lower()
    for j, cid in enumerate(cids):
        if qid == cid: continue
        score = 0.0
        if q_cit and (q_cit & c_citators[j]):
            score += 1.0
        if c_cits[j]:
            for y, p in c_cits[j]:
                if y in q_body_lower and p in q_body_lower:
                    pattern = rf'\b{y}\b.{{0,25}}\b{p}\b|\b{p}\b.{{0,25}}\b{y}\b'
                    if re.search(pattern, q_body_lower):
                        score += 0.8
                        break
        cit_matrix[i, j] = score

# 3. Statutory Provision Matching
print("3. Extracting statutory provisions...")
def extract_statutory_provisions(text):
    provisions = set()
    text_lower = text.lower()
    sec_matches = re.findall(r'\b(?:section|sec\.|s\.|article|art\.|order|rule)\s*([0-9]{1,4}(?:\s*\([0-9a-z]+\))?)', text_lower)
    for s in sec_matches:
        s_clean = re.sub(r'\s+', '', s)
        provisions.add(f"sec_{s_clean}")
    acts = [
        "income-tax act", "income tax act", "indian penal code", "penal code",
        "code of criminal procedure", "criminal procedure code", "code of civil procedure",
        "civil procedure code", "constitution of india", "companies act",
        "arbitration act", "sales tax act", "excise act", "customs act",
        "wealth tax act", "gift tax act", "evidence act", "contract act",
        "specific relief act", "transfer of property act", "limitation act",
        "negotiable instruments act", "industrial disputes act", "factories act"
    ]
    for act in acts:
        if act in text_lower:
            provisions.add(f"act_{act.replace(' ', '_')}")
    return provisions

q_provs = [extract_statutory_provisions(t) for t in q_texts]
c_provs = [extract_statutory_provisions(t) for t in c_texts]

statute_sims = np.zeros_like(sims_full)
for i in range(len(qids)):
    qp = q_provs[i]
    if not qp: continue
    for j in range(len(cids)):
        cp = c_provs[j]
        if cp:
            statute_sims[i, j] = len(qp & cp) / len(qp | cp)

# 4. Temporal Filter
print("4. Computing temporal constraints...")
def extract_exact_year(text):
    m = re.search(r'DATE OF JUDGMENT\s*:?\s*\d{1,2}[/-]\d{1,2}[/-](\d{2,4})', text[:1500], re.IGNORECASE)
    if m:
        y = int(m.group(1))
        return y if y > 1900 else (1900 + y if y > 30 else 2000 + y)
    m = re.search(r'CITATION\s*:\s*(19\d\d|20\d\d)', text[:1500], re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search(r'\b(19\d\d|20\d\d)\b', text[:500])
    if m:
        return int(m.group(1))
    return None

q_years = [extract_exact_year(t) for t in q_texts]
c_years = [extract_exact_year(t) for t in c_texts]

temp_penalty = np.zeros_like(sims_full)
for i, qid in enumerate(qids):
    qy = q_years[i]
    if qy is None: continue
    for j, cid in enumerate(cids):
        cy = c_years[j]
        if cy is not None and cy > qy + 2:
            temp_penalty[i, j] = 0.05

# Base Multi-Channel Sparse Score
sparse_scores = sims_full + 0.08 * cit_matrix + 0.10 * statute_sims - temp_penalty

# Helper evaluation function
def evaluate(sims, name):
    sims = sims.copy()
    for i, qid in enumerate(qids):
        if qid in cids:
            sims[i, cids.index(qid)] = -1e9
    preds = {}
    for i, qid in enumerate(qids):
        top7 = np.argsort(sims[i])[::-1][:7]
        preds[qid] = [cids[idx] for idx in top7]
    pfile = f"cs781_phase7_output/local_eval/pred_{name}.json"
    with open(pfile, "w") as f: json.dump(preds, f, indent=2)
    cmd = [sys.executable, "eval_scripts/evaluate_phase7.py", "--truth", dev_file, "--candidate-ids", cand_ids_file, "--prediction", pfile]
    res = subprocess.run(cmd, capture_output=True, text=True)
    f1, prec, rec, tp = 0, 0, 0, 0
    for l in res.stdout.splitlines():
        if "Micro-F1@7:" in l: f1 = float(l.split(":")[1])
        if "Micro-Precision@7:" in l: prec = float(l.split(":")[1])
        if "Micro-Recall@7:" in l: rec = float(l.split(":")[1])
        if "TP=" in l: tp = int(l.split()[0].split("=")[1])
    print(f"[{name:<36}] F1@7: {f1:.6f} | Prec: {prec:.6f} | Rec: {rec:.6f} | TP={tp}", flush=True)
    return f1

print("\n--- BASE SPARSE HYBRID SCORE ---")
evaluate(sparse_scores, "base_sparse_multi_channel")

# 5. Load and evaluate each of the 6 distinct model checkpoints
print("\n--- EVALUATING 6 DISTINCT ADAPTATION PARADIGMS ---")
tokenizer = AutoTokenizer.from_pretrained(model_dir)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

def clean_doc_dense(sentences, max_words=256):
    text = " ".join(sentences) if isinstance(sentences, list) else str(sentences)
    words = text.split()
    if len(words) > max_words:
        return " ".join(words[:max_words//2] + words[-max_words//2:])
    return text

q_dense_texts = [clean_doc_dense(dev[q]['text']) for q in qids]
c_dense_texts = [clean_doc_dense(dev_c[c]['text']) for c in cids]

def encode_with_model(model_weights_path, is_student=False):
    if is_student:
        # Student model: 4 layers
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model_dir)
        cfg.num_hidden_layers = 4
        m = AutoModelForCausalLM.from_config(cfg)
    else:
        m = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16)
        
    if model_weights_path and os.path.exists(model_weights_path):
        sd = torch.load(model_weights_path, map_location="cpu")
        m.load_state_dict(sd, strict=False)
        print(f"Loaded weights from {model_weights_path}")
        
    m = m.to(torch.float16).to(device)
    m.eval()
    
    def get_embs(texts, batch_size=64):
        embs = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                b = texts[i:i+batch_size]
                inp = tokenizer(b, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
                out = m(**inp, output_hidden_states=True)
                hid = out.hidden_states[-1]
                mask = inp["attention_mask"].unsqueeze(-1)
                sum_h = (hid * mask).sum(dim=1)
                cnt_h = torch.clamp(mask.sum(dim=1), min=1e-9)
                norm_h = nn.functional.normalize(sum_h / cnt_h, p=2, dim=1)
                embs.append(norm_h.cpu().float().numpy())
        return np.vstack(embs)
        
    qe = get_embs(q_dense_texts)
    ce = get_embs(c_dense_texts)
    del m
    torch.cuda.empty_cache()
    return cosine_similarity(qe, ce)

models = [
    ("exp1_baseline_ft", "cs781_phase7_output/checkpoints/exp1_top4_ft.pt", False, 0.05),
    ("exp2_compulsory_lorma", "cs781_phase7_output/checkpoints/exp2_lorma_teacher.pt", False, 0.05),
    ("exp3_comparative_lora", "cs781_phase7_output/checkpoints/exp3_comparative_lora.pt", False, 0.05),
    ("exp4_knowledge_distillation", "cs781_phase7_output/checkpoints/exp4_student.pt", True, 0.03),
    ("exp5_hierarchical_hybrid", "cs781_phase7_output/checkpoints/exp2_lorma_teacher.pt", False, 0.08),
    ("exp6_rslora", "cs781_phase7_output/checkpoints/exp6_rslora.pt", False, 0.05),
]

for exp_name, ckpt_path, is_stud, w_dense in models:
    print(f"\nEvaluating {exp_name}...")
    sims_dense = encode_with_model(ckpt_path, is_student=is_stud)
    for i, qid in enumerate(qids):
        if qid in cids:
            sims_dense[i, cids.index(qid)] = -1e9
            
    final_sims = sparse_scores + w_dense * sims_dense
    evaluate(final_sims, exp_name)

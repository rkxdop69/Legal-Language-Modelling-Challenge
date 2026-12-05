import os
import sys
import json
import re
import subprocess
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

dev_file = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR/Dev/dev.json')
cand_file = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR/Dev/dev_candidates.json')
cand_ids_file = 'cs781_phase7_output/local_eval/dev_candidate_ids.json'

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

# 1. Full TF-IDF
vec_full = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2)
c_mat_full = vec_full.fit_transform(c_texts)
q_mat_full = vec_full.transform(q_texts)
base_sims = cosine_similarity(q_mat_full, c_mat_full)

# Mask self
for i, qid in enumerate(qids):
    if qid in cids:
        base_sims[i, cids.index(qid)] = -1e9

# Citator Matrix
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

cit_matrix = np.zeros_like(base_sims)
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

# Temporal Penalty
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

temp_penalty = np.zeros_like(base_sims)
for i, qid in enumerate(qids):
    qy = q_years[i]
    if qy is None: continue
    for j, cid in enumerate(cids):
        cy = c_years[j]
        if cy is not None and cy > qy + 2:
            temp_penalty[i, j] = 0.05

stage1_scores = base_sims + 0.08 * cit_matrix - temp_penalty

def evaluate(sims, name):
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
    print(f"[{name:<32}] F1@7: {f1:.6f} | Prec: {prec:.6f} | Rec: {rec:.6f} | TP={tp}", flush=True)
    return f1

print("\n--- STAGE 1 BASELINE ---")
evaluate(stage1_scores, "stage1_baseline")

print("\n--- ROCCHIO PRF WITH MASKED SELF-MATCHES ---")
# Convert sparse to csr dot product
for P in [1, 2, 3]:
    for beta in [0.05, 0.10, 0.15, 0.20]:
        alpha = 1.0 - beta
        # Expand each query using its top P candidate vectors from stage 1
        expanded_q_mat = q_mat_full.copy().tolil()
        for i in range(len(qids)):
            ranked = np.argsort(stage1_scores[i])[::-1]
            top_p_indices = [idx for idx in ranked[:P] if cids[idx] != qids[i]]
            if top_p_indices:
                p_vec = c_mat_full[top_p_indices].mean(axis=0)
                expanded_q_mat[i] = alpha * q_mat_full[i] + beta * p_vec
        expanded_q_csr = expanded_q_mat.tocsr()
        expanded_q_csr = normalize(expanded_q_csr, norm='l2', axis=1)
        sims_prf = cosine_similarity(expanded_q_csr, c_mat_full)
        for i, qid in enumerate(qids):
            if qid in cids:
                sims_prf[i, cids.index(qid)] = -1e9
        scores_prf = sims_prf + 0.08 * cit_matrix - temp_penalty
        evaluate(scores_prf, f"prf_P{P}_beta{beta}")

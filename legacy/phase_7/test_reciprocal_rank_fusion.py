import os
import sys
import json
import re
import subprocess
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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

# Channel 1: Full-text Word TF-IDF (1, 2)
print("1. Channel 1: Full-Text TF-IDF (1, 2)...")
vec_full = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2)
c_mat_full = vec_full.fit_transform(c_texts)
q_mat_full = vec_full.transform(q_texts)
sims_full = cosine_similarity(q_mat_full, c_mat_full)

# Channel 2: Headnote TF-IDF (1, 2)
print("2. Channel 2: Headnote TF-IDF (1, 2)...")
def extract_headnote(text):
    m = re.search(r'HEADNOTE\s*:(.*?)(?:JUDGMENT:|\Z)', text[:4000], re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    return " ".join(text.split()[:500])

q_heads = [extract_headnote(t) for t in q_texts]
c_heads = [extract_headnote(t) for t in c_texts]

vec_head = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2)
c_mat_head = vec_head.fit_transform(c_heads)
q_mat_head = vec_head.transform(q_heads)
sims_head = cosine_similarity(q_mat_head, c_mat_head)

# Channel 3: Statutory Provisions Jaccard
print("3. Channel 3: Statutory Provisions...")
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

sims_statute = np.zeros_like(sims_full)
for i in range(len(qids)):
    qp = q_provs[i]
    if not qp: continue
    for j in range(len(cids)):
        cp = c_provs[j]
        if cp:
            sims_statute[i, j] = len(qp & cp) / len(qp | cp)

# Channel 4: Citations & Citators
print("4. Channel 4: Citation / Citator Matching...")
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

temp_penalty = np.zeros_like(sims_full)
for i, qid in enumerate(qids):
    qy = q_years[i]
    if qy is None: continue
    for j, cid in enumerate(cids):
        cy = c_years[j]
        if cy is not None and cy > qy + 2:
            temp_penalty[i, j] = 0.05

# Self-Masking on all raw channel similarities
for i, qid in enumerate(qids):
    if qid in cids:
        idx = cids.index(qid)
        sims_full[i, idx] = -1e9
        sims_head[i, idx] = -1e9
        sims_statute[i, idx] = -1e9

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

print("\n--- LINEAR FUSION WITH STATUTES & CITATOR & TEMPORAL ---")
best_score = 0
best_cfg = None

for w_full in [0.80, 0.85, 0.90]:
    for w_stat in [0.05, 0.08, 0.10]:
        for w_cit in [0.06, 0.08, 0.10]:
            combo = w_full * sims_full + w_stat * sims_statute + w_cit * cit_matrix - temp_penalty
            score = evaluate(combo, f"lin_f{w_full}_s{w_stat}_c{w_cit}")
            if score > best_score:
                best_score = score
                best_cfg = (w_full, w_stat, w_cit)

print(f"\nBest Linear Fusion Score: {best_score:.6f} with config {best_cfg}")

print("\n--- RECIPROCAL RANK FUSION (RRF) ---")
# Compute ranks for each matrix
def get_rank_matrix(sims):
    ranks = np.zeros_like(sims)
    for i in range(len(qids)):
        order = np.argsort(sims[i])[::-1]
        ranks[i, order] = np.arange(len(cids)) + 1
    return ranks

rank_full = get_rank_matrix(sims_full)
rank_head = get_rank_matrix(sims_head)
rank_stat = get_rank_matrix(sims_statute)

for k in [10, 20, 40, 60]:
    rrf_scores = (1.0 / (k + rank_full)) + 0.3 * (1.0 / (k + rank_head)) + 0.2 * (1.0 / (k + rank_stat)) + 0.1 * cit_matrix - temp_penalty
    evaluate(rrf_scores, f"rrf_k_{k}")

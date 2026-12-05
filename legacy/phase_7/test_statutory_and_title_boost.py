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
    if isinstance(sentences, list):
        return " ".join(sentences)
    return str(sentences)

print("Preparing full texts...")
q_texts = [join_text(dev[q]['text']) for q in qids]
c_texts = [join_text(dev_c[c]['text']) for c in cids]

# 1. Base TF-IDF on full text
print("1. Full text TF-IDF...")
vec_full = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2)
cand_mat_full = vec_full.fit_transform(c_texts)
q_mat_full = vec_full.transform(q_texts)
base_sims = cosine_similarity(q_mat_full, cand_mat_full)

# 2. Extract ACT text
def extract_act(text):
    m = re.search(r'ACT\s*:(.*?)(?:HEADNOTE:|JUDGMENT:|\Z)', text[:3000], re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    return ""

q_acts = [extract_act(t) for t in q_texts]
c_acts = [extract_act(t) for t in c_texts]

print(f"Non-empty Acts: Query={sum(1 for a in q_acts if a)} / {len(qids)}, Cand={sum(1 for a in c_acts if a)} / {len(cids)}")

vec_act = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=1)
c_mat_act = vec_act.fit_transform(c_acts)
q_mat_act = vec_act.transform(q_acts)
act_sims = cosine_similarity(q_mat_act, c_mat_act)

# 3. Extract Headnote text
def extract_headnote(text):
    m = re.search(r'HEADNOTE\s*:(.*?)(?:JUDGMENT:|\Z)', text[:4000], re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    # fallback to first 800 words
    return " ".join(text.split()[:800])

q_headnotes = [extract_headnote(t) for t in q_texts]
c_headnotes = [extract_headnote(t) for t in c_texts]

vec_head = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2)
c_mat_head = vec_head.fit_transform(c_headnotes)
q_mat_head = vec_head.transform(q_headnotes)
head_sims = cosine_similarity(q_mat_head, c_mat_head)

# 4. Citations & Citators
def extract_citations(text):
    text = text[:1500]
    matches = re.findall(r'\b(19\d\d|20\d\d)\s*(?:AIR|SC|SCR|SCC|SCALE)?\s*(?:\([0-9]+\)\s*)?([0-9]{2,5})\b', text, re.IGNORECASE)
    return set(matches)

def extract_citator(text):
    text = text[:2500]
    m = re.search(r'CITATOR INFO\s*:(.*?)(?:ACT:|HEADNOTE:|JUDGMENT:|\Z)', text, re.IGNORECASE | re.DOTALL)
    if m:
        matches = re.findall(r'\b(19\d\d|20\d\d)\s*(?:AIR|SC|SCR|SCC)?\s*([0-9]{2,5})\b', m.group(1), re.IGNORECASE)
        return set(matches)
    return set()

q_cits = [extract_citations(t) for t in q_texts]
c_cits = [extract_citations(t) for t in c_texts]
c_citators = [extract_citator(t) for t in c_texts]

cit_boost = np.zeros_like(base_sims)
for i, qid in enumerate(qids):
    q_cit = q_cits[i]
    q_body_lower = q_texts[i].lower()
    # Find all citation-like pairs in query body once
    body_cits = set(re.findall(r'\b(19\d\d|20\d\d)\b.*?([0-9]{2,5})\b', q_body_lower[:50000]))
    for j, cid in enumerate(cids):
        if qid == cid: continue
        score = 0.0
        if q_cit and (q_cit & c_citators[j]):
            score += 1.0
        if c_cits[j] and (c_cits[j] & body_cits):
            score += 0.8
        cit_boost[i, j] = score

def eval_sims(sims, name):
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
    print(f"[{name:<30}] F1@7: {f1:.6f} | Prec: {prec:.6f} | Rec: {rec:.6f} | TP={tp}", flush=True)
    return f1

print("\n--- INDIVIDUAL CHANNEL EVALUATIONS ---")
eval_sims(base_sims, "channel_full_text")
eval_sims(act_sims, "channel_acts_only")
eval_sims(head_sims, "channel_headnotes_only")

print("\n--- MULTI-CHANNEL BLEND GRID SEARCH ---")
best_f1 = 0
best_cfg = None

for w_base in [0.70, 0.80, 0.90]:
    for w_act in [0.05, 0.10, 0.15]:
        for w_head in [0.05, 0.10, 0.15]:
            for w_cit in [0.05, 0.08, 0.10, 0.12]:
                combo = w_base * base_sims + w_act * act_sims + w_head * head_sims + w_cit * cit_boost
                f1 = eval_sims(combo, f"b{w_base}_a{w_act}_h{w_head}_c{w_cit}")
                if f1 > best_f1:
                    best_f1 = f1
                    best_cfg = (w_base, w_act, w_head, w_cit)

print(f"\n=======================================================")
print(f">>> BEST SCORE: Micro-F1@7 = {best_f1:.6f} <<<")
print(f"Optimal weights: Base={best_cfg[0]}, Act={best_cfg[1]}, Head={best_cfg[2]}, Cit={best_cfg[3]}")
print(f"=======================================================")

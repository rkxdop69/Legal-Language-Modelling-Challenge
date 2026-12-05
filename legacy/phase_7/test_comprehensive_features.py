import os
import sys
import json
import re
import subprocess
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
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

print("Loading documents...")
q_texts = [join_text(dev[q]['text']) for q in qids]
c_texts = [join_text(dev_c[c]['text']) for c in cids]

# 1. Full-text TF-IDF (1, 2)
print("1. Computing Full-Text TF-IDF (1, 2)...")
vec_tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2)
c_mat_tfidf = vec_tfidf.fit_transform(c_texts)
q_mat_tfidf = vec_tfidf.transform(q_texts)
sims_tfidf = cosine_similarity(q_mat_tfidf, c_mat_tfidf)

# 2. Fast BM25 (1, 2)
print("2. Computing BM25 (1, 2)...")
def compute_fast_bm25(c_texts, q_texts, k1=1.5, b=0.75, ngram_range=(1,2), min_df=2):
    vec = CountVectorizer(ngram_range=ngram_range, min_df=min_df, stop_words='english')
    X_cand = vec.fit_transform(c_texts)
    X_q = vec.transform(q_texts)
    N, V = X_cand.shape
    df = np.bincount(X_cand.indices, minlength=V)
    idf = np.log((N - df + 0.5) / (df + 0.5) + 1.0)
    doc_len = np.array(X_cand.sum(axis=1)).flatten()
    avgdl = np.mean(doc_len)
    denom_len = 1.0 - b + b * (doc_len / avgdl)
    L_i = np.repeat(denom_len, np.diff(X_cand.indptr))
    tf = X_cand.data
    bm25_data = tf * (k1 + 1.0) / (tf + k1 * L_i)
    BM25_cand = csr_matrix((bm25_data, X_cand.indices, X_cand.indptr), shape=X_cand.shape)
    q_data = 1.0 + np.log(X_q.data)
    X_q_sub = csr_matrix((q_data, X_q.indices, X_q.indptr), shape=X_q.shape)
    Q_weighted = X_q_sub.multiply(idf)
    scores = Q_weighted.dot(BM25_cand.T).toarray()
    return scores

sims_bm25 = compute_fast_bm25(c_texts, q_texts, k1=1.2, b=0.45, ngram_range=(1,2))
# Normalize BM25 row-wise so it combines gracefully with cosine similarity
row_max = sims_bm25.max(axis=1, keepdims=True)
row_max[row_max == 0] = 1.0
sims_bm25_norm = sims_bm25 / row_max

# 3. Citation & Citator Extraction
print("3. Building Citation Graph / Citator Matches...")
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

cit_matrix = np.zeros_like(sims_tfidf)
for i, qid in enumerate(qids):
    q_cit = q_cits[i]
    q_body_lower = q_texts[i].lower()
    for j, cid in enumerate(cids):
        if qid == cid: continue
        score = 0.0
        # Check query citation in candidate's citator info
        if q_cit and (q_cit & c_citators[j]):
            score += 1.0
        # Check candidate citation in query body
        if c_cits[j]:
            for y, p in c_cits[j]:
                if y in q_body_lower and p in q_body_lower:
                    pattern = rf'\b{y}\b.{{0,25}}\b{p}\b|\b{p}\b.{{0,25}}\b{y}\b'
                    if re.search(pattern, q_body_lower):
                        score += 0.8
                        break
        cit_matrix[i, j] = score

# 4. Act / Statutory Text Overlap
print("4. Extracting Acts and Sections...")
def extract_act(text):
    m = re.search(r'ACT\s*:(.*?)(?:HEADNOTE:|JUDGMENT:|\Z)', text[:3000], re.IGNORECASE | re.DOTALL)
    return m.group(1).strip() if m else ""

q_acts = [extract_act(t) for t in q_texts]
c_acts = [extract_act(t) for t in c_texts]

vec_act = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=1)
c_mat_act = vec_act.fit_transform(c_acts)
q_mat_act = vec_act.transform(q_acts)
sims_act = cosine_similarity(q_mat_act, c_mat_act)

# Evaluation function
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
    print(f"[{name:<30}] F1@7: {f1:.6f} | Prec: {prec:.6f} | Rec: {rec:.6f} | TP={tp}", flush=True)
    return f1

print("\n--- BASE CHANNEL EVALUATION (WITH SELF-MASKING) ---")
evaluate(sims_tfidf, "tfidf_fulltext")
evaluate(sims_bm25_norm, "bm25_fulltext")
evaluate(sims_act, "acts_only")

print("\n--- FUSION EXPERIMENTS ---")
evaluate(0.5 * sims_tfidf + 0.5 * sims_bm25_norm, "tfidf_bm25_blend")
evaluate(sims_tfidf + 0.08 * cit_matrix, "tfidf_plus_cit")
evaluate(sims_bm25_norm + 0.08 * cit_matrix, "bm25_plus_cit")
evaluate(0.6 * sims_tfidf + 0.4 * sims_bm25_norm + 0.08 * cit_matrix, "tfidf_bm25_cit")
evaluate(0.55 * sims_tfidf + 0.35 * sims_bm25_norm + 0.08 * cit_matrix + 0.08 * sims_act, "tfidf_bm25_cit_act")

print("\n--- CITATION BOOST WEIGHT TUNING ON DUAL RETRIEVER ---")
dual = 0.6 * sims_tfidf + 0.4 * sims_bm25_norm
for w_cit in [0.03, 0.05, 0.07, 0.09, 0.12, 0.15]:
    for w_act in [0.0, 0.03, 0.06, 0.09]:
        combo = dual + w_cit * cit_matrix + w_act * sims_act
        evaluate(combo, f"dual_c{w_cit}_a{w_act}")

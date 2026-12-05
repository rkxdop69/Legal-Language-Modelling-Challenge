import os
import sys
import json
import re
import subprocess
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

data_dir = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR')
dev_file = os.path.join(data_dir, 'Dev/dev.json')
dev_cand_file = os.path.join(data_dir, 'Dev/dev_candidates.json')
cand_ids_file = 'cs781_phase7_output/local_eval/dev_candidate_ids.json'

with open(dev_file, 'r', encoding='utf-8') as f:
    dev = json.load(f)

with open(dev_cand_file, 'r', encoding='utf-8') as f:
    dev_cands = json.load(f)

dev_qids = list(dev.keys())
dev_cand_ids = list(dev_cands.keys())

def join_text(sentences):
    if isinstance(sentences, list):
        return " ".join(sentences)
    return str(sentences)

print("Joining full texts...")
dev_q_texts = [join_text(dev[qid]["text"]) for qid in dev_qids]
dev_c_texts = [join_text(dev_cands[cid]["text"]) for cid in dev_cand_ids]

def evaluate_scores(scores, name):
    preds = {}
    for i, qid in enumerate(dev_qids):
        top7 = np.argsort(scores[i])[::-1][:7]
        preds[qid] = [dev_cand_ids[idx] for idx in top7]
    pfile = f"cs781_phase7_output/local_eval/pred_{name}.json"
    with open(pfile, "w", encoding="utf-8") as f:
        json.dump(preds, f, indent=2)
    cmd = [sys.executable, "eval_scripts/evaluate_phase7.py", "--truth", dev_file, "--candidate-ids", cand_ids_file, "--prediction", pfile]
    res = subprocess.run(cmd, capture_output=True, text=True)
    f1, prec, rec = 0, 0, 0
    tp = 0
    for line in res.stdout.splitlines():
        if "Micro-F1@7:" in line: f1 = float(line.split(":")[1].strip())
        if "Micro-Precision@7:" in line: prec = float(line.split(":")[1].strip())
        if "Micro-Recall@7:" in line: rec = float(line.split(":")[1].strip())
        if "TP=" in line:
            parts = line.split()
            tp = int(parts[0].split("=")[1])
    print(f"[{name:<25}] F1@7: {f1:.6f} | Prec: {prec:.6f} | Rec: {rec:.6f} | TP={tp}", flush=True)
    return f1, scores

def compute_fast_bm25(c_texts, q_texts, k1=1.5, b=0.75, ngram_range=(1,1), min_df=2, max_df=0.95):
    vec = CountVectorizer(ngram_range=ngram_range, min_df=min_df, max_df=max_df, stop_words='english')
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
    
    # Query weighting
    # Sublinear term frequency for queries: 1 + log(tf)
    q_data = 1.0 + np.log(X_q.data)
    X_q_sub = csr_matrix((q_data, X_q.indices, X_q.indptr), shape=X_q.shape)
    Q_weighted = X_q_sub.multiply(idf)
    
    scores = Q_weighted.dot(BM25_cand.T).toarray()
    return scores

print("\n--- GRID SEARCH: Fast Vectorized BM25 (Unigrams) ---")
best_bm25_f1 = 0
best_bm25_scores = None
for b_val in [0.25, 0.40, 0.50, 0.60, 0.75]:
    for k1_val in [1.0, 1.2, 1.5, 2.0]:
        scores = compute_fast_bm25(dev_c_texts, dev_q_texts, k1=k1_val, b=b_val, ngram_range=(1,1))
        f1, _ = evaluate_scores(scores, f"bm25_k1_{k1_val}_b_{b_val}")
        if f1 > best_bm25_f1:
            best_bm25_f1 = f1
            best_bm25_scores = scores

print("\n--- GRID SEARCH: Fast Vectorized BM25 (Unigrams + Bigrams) ---")
for b_val in [0.35, 0.50, 0.65]:
    for k1_val in [1.2, 1.5, 2.0]:
        scores = compute_fast_bm25(dev_c_texts, dev_q_texts, k1=k1_val, b=b_val, ngram_range=(1,2))
        f1, _ = evaluate_scores(scores, f"bm25_bi_k1_{k1_val}_b_{b_val}")
        if f1 > best_bm25_f1:
            best_bm25_f1 = f1
            best_bm25_scores = scores

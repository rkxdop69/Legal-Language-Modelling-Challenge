import os
import sys
import json
import re
import subprocess
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix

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

q_texts = [join_text(dev[q]['text']) for q in qids]
c_texts = [join_text(dev_c[c]['text']) for c in cids]

def evaluate(sims, name):
    # Mask self
    sims = sims.copy()
    for i, qid in enumerate(qids):
        if qid in cids:
            c_idx = cids.index(qid)
            sims[i, c_idx] = -1e9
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
    return f1, sims

# 1. Word TF-IDF (1, 2)
print("1. Computing Word TF-IDF...")
vec_word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2)
c_mat_word = vec_word.fit_transform(c_texts)
q_mat_word = vec_word.transform(q_texts)
sim_word = cosine_similarity(q_mat_word, c_mat_word)
evaluate(sim_word, "word_tfidf_1_2")

# 2. Word TF-IDF (1, 1)
print("2. Computing Word TF-IDF (1, 1)...")
vec_w1 = TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True, stop_words='english', min_df=2)
c_mat_w1 = vec_w1.fit_transform(c_texts)
q_mat_w1 = vec_w1.transform(q_texts)
sim_w1 = cosine_similarity(q_mat_w1, c_mat_w1)
evaluate(sim_w1, "word_tfidf_1_1")

# 3. Char-WB TF-IDF (3, 5) - captures section markers, citations, statutory code numbers!
print("3. Computing Char-WB TF-IDF...")
vec_char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True, min_df=5, max_features=150000)
c_mat_char = vec_char.fit_transform(c_texts)
q_mat_char = vec_char.transform(q_texts)
sim_char = cosine_similarity(q_mat_char, c_mat_char)
evaluate(sim_char, "char_wb_3_5")

# 4. Legal Headnote TF-IDF
print("4. Computing Headnote TF-IDF...")
def get_head(text, max_words=700):
    return " ".join(text.split()[:max_words])
q_heads = [get_head(t) for t in q_texts]
c_heads = [get_head(t) for t in c_texts]
vec_head = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=1)
c_mat_head = vec_head.fit_transform(c_heads)
q_mat_head = vec_head.transform(q_heads)
sim_head = cosine_similarity(q_mat_head, c_mat_head)
evaluate(sim_head, "headnote_tfidf")

# 5. Fast Normalized BM25
print("5. Computing Fast Normalized BM25...")
def compute_norm_bm25(c_texts, q_texts, k1=1.5, b=0.75):
    vec = CountVectorizer(ngram_range=(1, 1), stop_words='english', min_df=2)
    X_c = vec.fit_transform(c_texts)
    X_q = vec.transform(q_texts)
    N, V = X_c.shape
    df = np.bincount(X_c.indices, minlength=V)
    idf = np.log((N - df + 0.5) / (df + 0.5) + 1.0)
    doc_len = np.array(X_c.sum(axis=1)).flatten()
    avgdl = np.mean(doc_len)
    denom = 1.0 - b + b * (doc_len / avgdl)
    L_i = np.repeat(denom, np.diff(X_c.indptr))
    tf = X_c.data
    bm25_data = tf * (k1 + 1.0) / (tf + k1 * L_i)
    BM25_c = csr_matrix((bm25_data, X_c.indices, X_c.indptr), shape=X_c.shape)
    q_data = 1.0 + np.log(X_q.data)
    X_q_sub = csr_matrix((q_data, X_q.indices, X_q.indptr), shape=X_q.shape)
    Q_w = X_q_sub.multiply(idf)
    scores = Q_w.dot(BM25_c.T).toarray()
    # Normalize by query and doc L2 norms for cosine-like stability
    q_norm = np.linalg.norm(scores, axis=1, keepdims=True)
    q_norm[q_norm == 0] = 1e-9
    return scores / q_norm

sim_bm25 = compute_norm_bm25(c_texts, q_texts)
evaluate(sim_bm25, "normalized_bm25")

# 6. Grid Search Blends
print("\n--- GRID SEARCH: BLENDING FEATURES ---")
best_f1 = 0
best_weights = None
for w_word in [0.4, 0.5, 0.6, 0.7]:
    for w_char in [0.1, 0.2, 0.3, 0.4]:
        for w_head in [0.05, 0.1, 0.15, 0.2]:
            w_bm = max(0, 1.0 - (w_word + w_char + w_head))
            blend = w_word * sim_word + w_char * sim_char + w_head * sim_head + w_bm * sim_bm25
            f1, _ = evaluate(blend, f"blend_w{w_word}_c{w_char}_h{w_head}_b{w_bm:.2f}")
            if f1 > best_f1:
                best_f1 = f1
                best_weights = (w_word, w_char, w_head, w_bm)

print(f"\n>>> BEST BLEND: F1@7 = {best_f1:.6f} with weights: {best_weights} <<<")

import os
import sys
import json
import subprocess
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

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

dev_q_full = [join_text(dev[qid]["text"]) for qid in dev_qids]
dev_c_full = [join_text(dev_cands[cid]["text"]) for cid in dev_cand_ids]

def evaluate_sims(sim_matrix, exp_name):
    preds = {}
    for i, qid in enumerate(dev_qids):
        top7 = np.argsort(sim_matrix[i])[::-1][:7]
        preds[qid] = [dev_cand_ids[idx] for idx in top7]
    pfile = f"cs781_phase7_output/local_eval/pred_{exp_name}.json"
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
        if "TP=" in line: tp = int(line.split()[0].split("=")[1])
    print(f"[{exp_name:<30}] Micro-F1@7: {f1:.6f} | Prec: {prec:.6f} | Rec: {rec:.6f} | TP={tp}", flush=True)
    return f1

print("Fitting baseline TF-IDF (1, 2)...")
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2)
cand_mat = vec.fit_transform(dev_c_full)
q_mat = vec.transform(dev_q_full)

initial_sims = cosine_similarity(q_mat, cand_mat)
evaluate_sims(initial_sims, "initial_tfidf_baseline")

print("\n--- ROCCHIO PSEUDO-RELEVANCE FEEDBACK (PRF) ---")
# Test P (top candidates to expand from) and beta (expansion weight)
# q_exp = alpha * q + beta * mean(top_P_cands)
cand_mat_dense = cand_mat.toarray()
q_mat_dense = q_mat.toarray()

for P in [1, 2, 3, 4, 5]:
    for beta in [0.1, 0.2, 0.3, 0.4, 0.5]:
        alpha = 1.0 - beta
        q_exp = np.zeros_like(q_mat_dense)
        for i in range(len(dev_qids)):
            top_cand_indices = np.argsort(initial_sims[i])[::-1][:P]
            feedback = np.mean(cand_mat_dense[top_cand_indices], axis=0)
            q_exp[i] = alpha * q_mat_dense[i] + beta * feedback
        q_exp = normalize(q_exp, norm='l2', axis=1)
        prf_sims = np.dot(q_exp, cand_mat_dense.T)
        evaluate_sims(prf_sims, f"prf_P_{P}_beta_{beta}")

import os
import sys
import json
import re
import subprocess
import numpy as np
from rank_bm25 import BM25Okapi, BM25Plus, BM25L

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

# Standard english + legal boilerplate stopwords that appear in almost all judgments
LEGAL_STOPWORDS = {
    'the', 'of', 'and', 'in', 'to', 'a', 'is', 'that', 'for', 'it', 'as', 'was', 'with', 'be', 'by', 'on', 'not', 'he',
    'this', 'at', 'from', 'or', 'which', 'an', 'his', 'but', 'are', 'were', 'had', 'have', 'has', 'they', 'their', 'we',
    'been', 'one', 'all', 'would', 'there', 'their', 'what', 'so', 'up', 'out', 'if', 'about', 'who', 'get', 'which', 'go',
    'me', 'when', 'make', 'can', 'like', 'time', 'no', 'just', 'him', 'know', 'take', 'people', 'into', 'year', 'your',
    'good', 'some', 'could', 'them', 'see', 'other', 'than', 'then', 'now', 'look', 'only', 'come', 'its', 'over', 'think',
    'also', 'back', 'after', 'use', 'two', 'how', 'our', 'work', 'first', 'well', 'way', 'even', 'new', 'want', 'because',
    'any', 'these', 'give', 'day', 'most', 'us',
    # Legal markup/boilerplate
    'name', 'org', 'appellant', 'respondent', 'petition', 'petitioner', 'appeal', 'court', 'case', 'judgment', 'date',
    'bench', 'citation', 'citator', 'info', 'held', 'act', 'section', 'order', 'learned', 'counsel', 'appearing', 'herein'
}

def tokenize(text):
    if isinstance(text, list):
        text = " ".join(text)
    # Extract alpha-numeric words and section markers
    words = re.findall(r'\b[a-zA-Z0-9_\-\.\/]{2,}\b', text.lower())
    return [w for w in words if w not in LEGAL_STOPWORDS and not w.isdigit()]

print("Tokenizing corpus...")
dev_cand_tokens = [tokenize(dev_cands[cid]["text"]) for cid in dev_cand_ids]
dev_q_tokens = [tokenize(dev[qid]["text"]) for qid in dev_qids]

print(f"Candidate corpus tokenized. Avg tokens/doc = {np.mean([len(t) for t in dev_cand_tokens]):.1f}")
print(f"Query corpus tokenized. Avg tokens/query = {np.mean([len(t) for t in dev_q_tokens]):.1f}")

def run_eval(sim_matrix, exp_name):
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
    for line in res.stdout.splitlines():
        if "Micro-F1@7:" in line: f1 = float(line.split(":")[1].strip())
        if "Micro-Precision@7:" in line: prec = float(line.split(":")[1].strip())
        if "Micro-Recall@7:" in line: rec = float(line.split(":")[1].strip())
    print(f"[{exp_name}] F1@7: {f1:.6f} | Prec: {prec:.6f} | Rec: {rec:.6f}", flush=True)
    return f1

print("\n--- BM25 Variants & b parameter tuning ---")
for b_val in [0.25, 0.4, 0.5, 0.6, 0.75]:
    for k1_val in [1.2, 1.5, 1.8]:
        bm25 = BM25Okapi(dev_cand_tokens, k1=k1_val, b=b_val)
        scores = np.zeros((len(dev_qids), len(dev_cand_ids)), dtype=np.float32)
        for i, q_toks in enumerate(dev_q_tokens):
            scores[i] = bm25.get_scores(q_toks)
        run_eval(scores, f"bm25_k1_{k1_val}_b_{b_val}")

print("\n--- Testing BM25Plus & BM25L ---")
for delta_val in [0.5, 1.0]:
    bm25_plus = BM25Plus(dev_cand_tokens, delta=delta_val)
    scores = np.zeros((len(dev_qids), len(dev_cand_ids)), dtype=np.float32)
    for i, q_toks in enumerate(dev_q_tokens):
        scores[i] = bm25_plus.get_scores(q_toks)
    run_eval(scores, f"bm25_plus_delta_{delta_val}")

    bm25_l = BM25L(dev_cand_tokens, delta=delta_val)
    scores = np.zeros((len(dev_qids), len(dev_cand_ids)), dtype=np.float32)
    for i, q_toks in enumerate(dev_q_tokens):
        scores[i] = bm25_l.get_scores(q_toks)
    run_eval(scores, f"bm25_l_delta_{delta_val}")

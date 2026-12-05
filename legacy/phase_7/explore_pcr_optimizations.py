import os
import sys
import json
import re
import subprocess
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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

print("--- BASELINE TF-IDF (1, 2) ---")
vec_word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2)
c_mat_word = vec_word.fit_transform(dev_c_full)
q_mat_word = vec_word.transform(dev_q_full)
sim_word = cosine_similarity(q_mat_word, c_mat_word)
evaluate_sims(sim_word, "word_unigram_bigram")

print("\n--- TEST 1: NGRAM RANGE (1, 3) ---")
vec_word3 = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, stop_words='english', min_df=2, max_features=150000)
c_mat_word3 = vec_word3.fit_transform(dev_c_full)
q_mat_word3 = vec_word3.transform(dev_q_full)
sim_word3 = cosine_similarity(q_mat_word3, c_mat_word3)
evaluate_sims(sim_word3, "word_1_to_3_ngram")

print("\n--- TEST 2: MIN_DF AND MAX_DF TUNING ---")
for min_df in [1, 2, 3]:
    for max_df in [0.70, 0.85, 0.95, 1.0]:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=min_df, max_df=max_df)
        c_m = vec.fit_transform(dev_c_full)
        q_m = vec.transform(dev_q_full)
        s = cosine_similarity(q_m, c_m)
        evaluate_sims(s, f"mindf_{min_df}_maxdf_{max_df}")

print("\n--- TEST 3: LEGAL SECTION EXTRACTOR & DUAL-CHANNEL WEIGHTING ---")
# Extract headnotes/preambles (first 500 words) vs body
def extract_head(text, max_words=600):
    words = text.split()
    return " ".join(words[:max_words])

dev_q_head = [extract_head(t) for t in dev_q_full]
dev_c_head = [extract_head(t) for t in dev_c_full]

vec_head = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=1)
c_mat_head = vec_head.fit_transform(dev_c_head)
q_mat_head = vec_head.transform(dev_q_head)
sim_head = cosine_similarity(q_mat_head, c_mat_head)
evaluate_sims(sim_head, "head_only_tfidf")

for w_head in [0.1, 0.2, 0.3, 0.4, 0.5]:
    sim_combo = w_head * sim_head + (1.0 - w_head) * sim_word
    evaluate_sims(sim_combo, f"combo_head_{w_head}_body_{1.0-w_head:.1f}")

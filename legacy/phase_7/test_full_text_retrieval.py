import os
import sys
import json
import subprocess
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

data_dir = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR')
dev_file = os.path.join(data_dir, 'Dev/dev.json')
dev_cand_file = os.path.join(data_dir, 'Dev/dev_candidates.json')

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

print("Preparing full texts...")
dev_q_full = [join_text(dev[qid]["text"]) for qid in dev_qids]
dev_c_full = [join_text(dev_cands[cid]["text"]) for cid in dev_cand_ids]

print(f"Average query words: {np.mean([len(t.split()) for t in dev_q_full]):.1f}")
print(f"Average candidate words: {np.mean([len(t.split()) for t in dev_c_full]):.1f}")

# Let's test TF-IDF with different feature sizes and n-grams on FULL TEXT
for max_feat in [50000, 100000, None]:
    for ngram in [(1, 1), (1, 2)]:
        print(f"\n--- Testing TF-IDF max_features={max_feat}, ngram={ngram} ---")
        vec = TfidfVectorizer(
            max_features=max_feat,
            ngram_range=ngram,
            sublinear_tf=True,
            stop_words='english',
            min_df=2
        )
        cand_mat = vec.fit_transform(dev_c_full)
        q_mat = vec.transform(dev_q_full)
        sims = cosine_similarity(q_mat, cand_mat)
        
        # Build predictions
        preds = {}
        for i, qid in enumerate(dev_qids):
            top7_idx = np.argsort(sims[i])[::-1][:7]
            preds[qid] = [dev_cand_ids[idx] for idx in top7_idx]
            
        pred_file = f"cs781_phase7_output/local_eval/pred_test_tfidf_{max_feat}_{ngram[1]}.json"
        with open(pred_file, "w", encoding="utf-8") as f:
            json.dump(preds, f, indent=2)
            
        cmd = [sys.executable, "eval_scripts/evaluate_phase7.py", "--truth_path", dev_file, "--prediction_path", pred_file]
        res = subprocess.run(cmd, capture_output=True, text=True)
        for line in res.stdout.splitlines():
            if "Micro-F1@7:" in line or "Micro-Precision@7:" in line or "Micro-Recall@7:" in line or "TP=" in line:
                print(line)

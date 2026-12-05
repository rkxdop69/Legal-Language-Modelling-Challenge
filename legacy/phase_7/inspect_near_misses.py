import os
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

dev_file = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR/Dev/dev.json')
cand_file = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR/Dev/dev_candidates.json')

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

vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2)
cand_mat = vec.fit_transform(c_texts)
q_mat = vec.transform(q_texts)
sims = cosine_similarity(q_mat, cand_mat)

# Mask self
for i, qid in enumerate(qids):
    if qid in cids:
        c_idx = cids.index(qid)
        sims[i, c_idx] = -1e9

# Count ranks of ALL gold candidates!
gold_ranks = []
near_misses = 0 # ranks 7 to 14 (0-indexed)

for i, qid in enumerate(qids):
    gold = set(dev[qid].get("relevant_candidates", []))
    ranked_indices = np.argsort(sims[i])[::-1]
    for r, idx in enumerate(ranked_indices):
        cid = cids[idx]
        if cid in gold:
            gold_ranks.append(r)
            if 7 <= r < 15:
                near_misses += 1

gold_ranks = np.array(gold_ranks)
print(f"Total gold instances in pool: {len(gold_ranks)}")
print(f"Gold in Top 7 (TP): {np.sum(gold_ranks < 7)}")
print(f"Gold in Ranks 8 to 15 (Near misses): {near_misses}")
print(f"Gold in Top 15: {np.sum(gold_ranks < 15)}")
print(f"Gold in Top 25: {np.sum(gold_ranks < 25)}")
print(f"Median rank of gold: {np.median(gold_ranks):.1f}")

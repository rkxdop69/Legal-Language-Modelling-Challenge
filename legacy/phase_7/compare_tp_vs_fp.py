import os
import json
import re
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

for i, qid in enumerate(qids):
    if qid in cids:
        c_idx = cids.index(qid)
        sims[i, c_idx] = -1e9

# Find 3 examples where a false candidate is at rank 5 or 6, and a true candidate is at rank 7, 8, or 9
count = 0
for i, qid in enumerate(qids):
    gold = set(dev[qid].get("relevant_candidates", []))
    ranked_indices = np.argsort(sims[i])[::-1]
    top7_cids = [cids[idx] for idx in ranked_indices[:7]]
    fps = [c for c in top7_cids if c not in gold]
    near_tps = [cids[idx] for idx in ranked_indices[7:12] if cids[idx] in gold]
    
    if fps and near_tps and count < 3:
        count += 1
        fp_cid = fps[-1]
        near_tp_cid = near_tps[0]
        fp_rank = top7_cids.index(fp_cid)
        near_tp_rank = list(ranked_indices).index(cids.index(near_tp_cid))
        
        print(f"\n=================================================================")
        print(f"QUERY {qid}: FP at rank {fp_rank} ({fp_cid}), Near TP at rank {near_tp_rank} ({near_tp_cid})")
        print(f"QUERY Header:\n{q_texts[i][:300]}...")
        print(f"\nFALSE POSITIVE ({fp_cid}) Header:\n{c_texts[cids.index(fp_cid)][:300]}...")
        print(f"\nTRUE POSITIVE ({near_tp_cid}) Header:\n{c_texts[cids.index(near_tp_cid)][:300]}...")
        
        # Check what words are shared between query and true positive vs false positive
        q_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', q_texts[i].lower()))
        fp_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', c_texts[cids.index(fp_cid)].lower()))
        tp_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', c_texts[cids.index(near_tp_cid)].lower()))
        
        print(f"\nShared with FP: {len(q_words & fp_words)} words")
        print(f"Shared with TP: {len(q_words & tp_words)} words")
        print(f"Words in Query & TP but NOT in FP: {list((q_words & tp_words) - fp_words)[:15]}")

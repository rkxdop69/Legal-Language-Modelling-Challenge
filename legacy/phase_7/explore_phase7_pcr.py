import json
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

base_dir = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_7_PCR"

dev_file = os.path.join(base_dir, "Dev", "dev.json")
dev_cand_file = os.path.join(base_dir, "Dev", "dev_candidates.json")

with open(dev_file, "r", encoding="utf-8") as f:
    dev_queries = json.load(f)

with open(dev_cand_file, "r", encoding="utf-8") as f:
    dev_cands = json.load(f)

print(f"Dev queries: {len(dev_queries)}, Dev candidates: {len(dev_cands)}")

# Preprocess helper
def clean_case_text(sentences):
    if isinstance(sentences, list):
        return " ".join(sentences)
    return str(sentences)

cand_ids = list(dev_cands.keys())
cand_texts = [clean_case_text(dev_cands[cid]["text"]) for cid in cand_ids]

query_ids = list(dev_queries.keys())
query_texts = [clean_case_text(dev_queries[qid]["text"]) for qid in query_ids]

print("Fitting TF-IDF on candidates and queries...")
tfidf = TfidfVectorizer(max_features=25000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
cand_mat = tfidf.fit_transform(cand_texts)
query_mat = tfidf.transform(query_texts)

sims = cosine_similarity(query_mat, cand_mat)

K = 7
tp = fp = fn = 0
pred = {}

for i, qid in enumerate(query_ids):
    gold = set(dev_queries[qid]["relevant_candidates"])
    # Top 7 indices
    top7_idx = np.argsort(sims[i])[::-1][:K]
    top7_cids = [cand_ids[idx] for idx in top7_idx]
    pred[qid] = top7_cids
    
    p_set = set(top7_cids)
    tp += len(gold & p_set)
    fp += len(p_set - gold)
    fn += len(gold - p_set)

prec = tp / (tp + fp) if (tp + fp) else 0.0
rec = tp / (tp + fn) if (tp + fn) else 0.0
f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

print(f"TF-IDF Baseline on Dev (118 queries):")
print(f"  Micro-F1@7:        {f1:.6f}")
print(f"  Micro-Precision@7: {prec:.6f}")
print(f"  Micro-Recall@7:    {rec:.6f}")
print(f"  TP={tp}, FP={fp}, FN={fn}")

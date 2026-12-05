import os
import json
import numpy as np

dev_file = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR/Dev/dev.json')
pred_file = 'cs781_phase7_output/local_eval/pred_test_tfidf_None_2.json'

with open(dev_file, 'r', encoding='utf-8') as f:
    dev = json.load(f)

with open(pred_file, 'r', encoding='utf-8') as f:
    preds = json.load(f)

tp_per_query = []
zero_tp = []
perfect_tp = []

for qid, qdata in dev.items():
    gold = set(qdata.get("relevant_candidates", []))
    pred = set(preds.get(qid, []))
    tp = len(gold & pred)
    tp_per_query.append((qid, tp, len(gold)))
    if tp == 0:
        zero_tp.append((qid, len(gold)))
    elif tp >= min(7, len(gold)):
        perfect_tp.append((qid, tp, len(gold)))

print(f"Total queries: {len(dev)}")
print(f"Queries with TP == 0: {len(zero_tp)} ({len(zero_tp)/len(dev)*100:.1f}%)")
print(f"Queries with perfect retrieval (TP == min(7, len(gold))): {len(perfect_tp)} ({len(perfect_tp)/len(dev)*100:.1f}%)")
print(f"Distribution of TP counts: {np.bincount([t[1] for t in tp_per_query])}")

# Let's inspect 3 queries where TP == 0!
# Why did TF-IDF fail on them?
print("\n--- INSPECTING 3 ZERO-TP QUERIES ---")
for qid, num_gold in zero_tp[:3]:
    gold = dev[qid].get("relevant_candidates", [])
    pred = preds.get(qid, [])
    print(f"\nQuery {qid}: Gold count={num_gold}, Gold IDs={gold[:5]}")
    print(f"Predicted IDs: {pred}")

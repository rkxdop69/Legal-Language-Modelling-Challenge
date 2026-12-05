import os
import json
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

dev_truth_file = "cs781_phase5_output/local_eval/dev_truth.json"
with open(dev_truth_file, "r", encoding="utf-8") as f:
    dev_truth = json.load(f)

N = len(dev_truth)
C = 100
Y_dev = np.zeros((N, C), dtype=np.uint8)
for i, item in enumerate(dev_truth):
    for lbl in item["gold"]:
        if 0 <= lbl < C:
            Y_dev[i, lbl] = 1

tune_file = "cs781_phase5_output/local_eval/dev_preds_tune_ensemble.json"
with open(tune_file, "r", encoding="utf-8") as f:
    preds_tune = json.load(f)

Y_tune = np.zeros((N, C), dtype=np.uint8)
for i, item in enumerate(preds_tune):
    for lbl in item["pred"]:
        if 0 <= lbl < C:
            Y_tune[i, lbl] = 1

f1_per_c = f1_score(Y_dev, Y_tune, average=None, zero_division=0)
prec_per_c = precision_score(Y_dev, Y_tune, average=None, zero_division=0)
rec_per_c = recall_score(Y_dev, Y_tune, average=None, zero_division=0)
support_per_c = Y_dev.sum(axis=0)

print("--- Classes with F1 < 0.25 in Model C ---")
low_c = np.where(f1_per_c < 0.25)[0]
print(f"Total low classes: {len(low_c)} / 100")
for c in low_c:
    print(f"  Class {c:2d}: Support in Dev={support_per_c[c]:4d} | F1={f1_per_c[c]:.4f} | Prec={prec_per_c[c]:.4f} | Rec={rec_per_c[c]:.4f}")

print("\n--- Classes with F1 >= 0.50 in Model C ---")
high_c = np.where(f1_per_c >= 0.50)[0]
print(f"Total high classes: {len(high_c)} / 100")
for c in high_c[:15]:
    print(f"  Class {c:2d}: Support in Dev={support_per_c[c]:4d} | F1={f1_per_c[c]:.4f} | Prec={prec_per_c[c]:.4f} | Rec={rec_per_c[c]:.4f}")

print(f"\nAverage F1 of top 50 classes: {np.mean(np.sort(f1_per_c)[50:]):.4f}")
print(f"Average F1 of bottom 50 classes: {np.mean(np.sort(f1_per_c)[:50]):.4f}")

import os
import json
import numpy as np
from sklearn.metrics import f1_score, accuracy_score

dev_truth_file = "cs781_phase5_output/local_eval/dev_truth.json"
with open(dev_truth_file, "r", encoding="utf-8") as f:
    dev_truth = json.load(f)

N = len(dev_truth)
C = 100
Y_true = np.zeros((N, C), dtype=np.uint8)
for i, item in enumerate(dev_truth):
    for lbl in item["gold"]:
        if 0 <= lbl < C:
            Y_true[i, lbl] = 1

print(f"Loaded ground truth: {N} cases, {C} classes. Total positive labels: {Y_true.sum()}")

# Let's inspect the dev prediction files in local_eval
for f in os.listdir("cs781_phase5_output/local_eval"):
    if f.startswith("dev_preds_"):
        print("Found:", f)

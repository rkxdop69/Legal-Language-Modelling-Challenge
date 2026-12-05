import json
import numpy as np
from sklearn.metrics import f1_score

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

pred_file = "cs781_phase5_output/local_eval/dev_preds_exp6_rslora.json"
with open(pred_file, "r", encoding="utf-8") as f:
    preds = json.load(f)

Y_pred = np.zeros((N, C), dtype=np.uint8)
for i, item in enumerate(preds):
    for lbl in item["pred"]:
        if 0 <= lbl < C:
            Y_pred[i, lbl] = 1

f1_per_class = f1_score(Y_true, Y_pred, average=None, zero_division=0)
zero_f1_classes = np.where(f1_per_class == 0)[0]
print(f"Total classes with F1 = 0: {len(zero_f1_classes)} / 100")
print(f"Zero F1 classes: {zero_f1_classes}")
print(f"Classes with F1 > 0.40: {np.sum(f1_per_class > 0.40)} / 100")
print(f"Classes with F1 > 0.50: {np.sum(f1_per_class > 0.50)} / 100")
print(f"Mean F1 across non-zero classes: {np.mean(f1_per_class[f1_per_class > 0]):.4f}")

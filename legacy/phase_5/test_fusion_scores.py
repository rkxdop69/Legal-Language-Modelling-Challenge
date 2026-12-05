import os
import json
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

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

# Load Model C dev predictions from tune_lsi_classifiers
tune_file = "cs781_phase5_output/local_eval/dev_preds_tune_ensemble.json"
with open(tune_file, "r", encoding="utf-8") as f:
    preds_tune = json.load(f)

Y_tune = np.zeros((N, C), dtype=np.uint8)
for i, item in enumerate(preds_tune):
    for lbl in item["pred"]:
        if 0 <= lbl < C:
            Y_tune[i, lbl] = 1

# Load Phase 1 LLaMA rsLoRA dev predictions
rslora_file = "cs781_phase5_output/local_eval/dev_preds_exp6_rslora.json"
with open(rslora_file, "r", encoding="utf-8") as f:
    preds_rslora = json.load(f)

Y_rslora = np.zeros((N, C), dtype=np.uint8)
for i, item in enumerate(preds_rslora):
    for lbl in item["pred"]:
        if 0 <= lbl < C:
            Y_rslora[i, lbl] = 1

# Load Phase 1 LLaMA Hierarchical dev predictions
hier_file = "cs781_phase5_output/local_eval/dev_preds_exp5_hierarchical_chunk_attention.json"
with open(hier_file, "r", encoding="utf-8") as f:
    preds_hier = json.load(f)

Y_hier = np.zeros((N, C), dtype=np.uint8)
for i, item in enumerate(preds_hier):
    for lbl in item["pred"]:
        if 0 <= lbl < C:
            Y_hier[i, lbl] = 1

print(f"Model C alone: Macro-F1 = {f1_score(Y_dev, Y_tune, average='macro', zero_division=0):.4f}")
print(f"Phase 1 LLaMA rsLoRA alone: Macro-F1 = {f1_score(Y_dev, Y_rslora, average='macro', zero_division=0):.4f}")
print(f"Phase 1 LLaMA Hierarchical alone: Macro-F1 = {f1_score(Y_dev, Y_hier, average='macro', zero_division=0):.4f}")

# Union / Agreement / Voting
print("\n--- Boolean Ensembling ---")
# 1. Intersection: only predict if both agree
Y_intersect = Y_tune & Y_rslora
print(f"Intersection (Tune & rsLoRA): Macro-F1 = {f1_score(Y_dev, Y_intersect, average='macro', zero_division=0):.4f} (Avg: {Y_intersect.sum()/N:.2f})")

# 2. Selective Union: predict if Tune predicts OR (both rsLoRA & Hierarchical predict)
Y_selective = Y_tune | (Y_rslora & Y_hier)
print(f"Selective Fusion [Tune | (rsLoRA & Hier)]: Macro-F1 = {f1_score(Y_dev, Y_selective, average='macro', zero_division=0):.4f} (Avg: {Y_selective.sum()/N:.2f})")

# 3. High-Confidence Intersection: If Tune predicts AND either rsLoRA or Hierarchical agrees
Y_confident = Y_tune & (Y_rslora | Y_hier)
# For empty rows, fall back to Tune
zero_idx = np.where(Y_confident.sum(axis=1) == 0)[0]
for idx in zero_idx:
    Y_confident[idx] = Y_tune[idx]
print(f"Precision-Gated Fusion [Tune & (rsLoRA | Hier)]: Macro-F1 = {f1_score(Y_dev, Y_confident, average='macro', zero_division=0):.4f} | Micro-F1 = {f1_score(Y_dev, Y_confident, average='micro', zero_division=0):.4f} (Avg: {Y_confident.sum()/N:.2f})")
print(f"  Macro-Precision: {precision_score(Y_dev, Y_confident, average='macro', zero_division=0):.4f}")
print(f"  Macro-Recall: {recall_score(Y_dev, Y_confident, average='macro', zero_division=0):.4f}")

import os
import json
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report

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

for name in ["exp6_rslora", "exp5_hierarchical_chunk_attention", "exp2_compulsory_lorma"]:
    pred_file = f"cs781_phase5_output/local_eval/dev_preds_{name}.json"
    if not os.path.exists(pred_file): continue
    with open(pred_file, "r", encoding="utf-8") as f:
        preds = json.load(f)
    Y_pred = np.zeros((N, C), dtype=np.uint8)
    preds_per_case = []
    for i, item in enumerate(preds):
        preds_per_case.append(len(item["pred"]))
        for lbl in item["pred"]:
            if 0 <= lbl < C:
                Y_pred[i, lbl] = 1

    macro_f1 = f1_score(Y_true, Y_pred, average="macro", zero_division=0)
    macro_prec = precision_score(Y_true, Y_pred, average="macro", zero_division=0)
    macro_rec = recall_score(Y_true, Y_pred, average="macro", zero_division=0)
    micro_f1 = f1_score(Y_true, Y_pred, average="micro", zero_division=0)
    avg_pred_count = np.mean(preds_per_case)
    print(f"--- {name} ---")
    print(f"Macro-F1: {macro_f1:.4f} | Macro-Precision: {macro_prec:.4f} | Macro-Recall: {macro_rec:.4f} | Micro-F1: {micro_f1:.4f}")
    print(f"Avg predicted labels per case: {avg_pred_count:.2f} (True avg: {Y_true.sum()/N:.2f})")

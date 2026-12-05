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

# Let's load the dev predictions of our Phase 1 LLaMA model
llama_pred_file = "cs781_phase5_output/local_eval/dev_preds_exp6_rslora.json"
with open(llama_pred_file, "r", encoding="utf-8") as f:
    llama_preds = json.load(f)

Y_llama = np.zeros((N, C), dtype=np.uint8)
for i, item in enumerate(llama_preds):
    for lbl in item["pred"]:
        if 0 <= lbl < C:
            Y_llama[i, lbl] = 1

print("Phase 1 LLaMA rsLoRA alone:", f1_score(Y_dev, Y_llama, average="macro", zero_division=0))

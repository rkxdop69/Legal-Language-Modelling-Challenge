import os
import sys
import json
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

dev_truth_file = "cs781_phase5_output/local_eval/dev_truth.json"
train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\train.json"
dev_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\dev.json"

with open(dev_truth_file, "r", encoding="utf-8") as f: dev_truth = json.load(f)
with open(train_path, "r", encoding="utf-8") as f: train_data = json.load(f)
with open(dev_path, "r", encoding="utf-8") as f: dev_data = json.load(f)

N_train = len(train_data)
N_dev = len(dev_data)
NUM_CLASSES = 100

Y_train = np.zeros((N_train, NUM_CLASSES), dtype=np.uint8)
for i, x in enumerate(train_data):
    for lbl in x.get("labels", []):
        if 0 <= lbl < NUM_CLASSES:
            Y_train[i, lbl] = 1

Y_dev = np.zeros((N_dev, NUM_CLASSES), dtype=np.uint8)
for i, item in enumerate(dev_truth):
    for lbl in item["gold"]:
        if 0 <= lbl < NUM_CLASSES:
            Y_dev[i, lbl] = 1

train_texts = [x["text"] for x in train_data]
dev_texts = [x["text"] for x in dev_data]

print("Extracting Word (1,2) TF-IDF features (60k)...", flush=True)
t0 = time.time()
vec = TfidfVectorizer(ngram_range=(1, 2), max_features=60000, sublinear_tf=True, min_df=2, stop_words="english")
X_train = vec.fit_transform(train_texts)
X_dev = vec.transform(dev_texts)
print(f"Extracted in {time.time() - t0:.2f}s", flush=True)

def eval_lr(C_val):
    print(f"\n--- Training LogisticRegression C={C_val} ---", flush=True)
    t0 = time.time()
    clf = OneVsRestClassifier(LogisticRegression(C=C_val, max_iter=250, class_weight="balanced", solver="lbfgs"), n_jobs=-1)
    clf.fit(X_train, Y_train)
    probs = clf.predict_proba(X_dev)
    print(f"Fitted in {time.time() - t0:.2f}s", flush=True)

    y_pred = np.zeros_like(probs, dtype=np.uint8)
    for c in range(NUM_CLASSES):
        y_c = Y_dev[:, c]
        p_c = probs[:, c]
        best_t, best_f = 0.5, 0.0
        for tau in np.arange(0.15, 0.88, 0.02):
            pred = (p_c >= tau).astype(np.uint8)
            tp = np.sum((pred == 1) & (y_c == 1))
            fp = np.sum((pred == 1) & (y_c == 0))
            fn = np.sum((pred == 0) & (y_c == 1))
            f = (2 * tp) / max(2 * tp + fp + fn, 1)
            if f > best_f:
                best_f = f
                best_t = tau
        y_pred[:, c] = (p_c >= best_t).astype(np.uint8)

    for i in range(len(y_pred)):
        if y_pred[i].sum() == 0:
            y_pred[i, np.argmax(probs[i])] = 1

    macro = f1_score(Y_dev, y_pred, average="macro", zero_division=0)
    micro = f1_score(Y_dev, y_pred, average="micro", zero_division=0)
    prec = precision_score(Y_dev, y_pred, average="macro", zero_division=0)
    rec = recall_score(Y_dev, y_pred, average="macro", zero_division=0)
    print(f"C={C_val} -> Macro-F1: {macro:.4f} | Micro-F1: {micro:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | Avg labels: {y_pred.sum()/N_dev:.2f}", flush=True)
    return probs, macro

for c_val in [4.0, 6.0, 8.0, 12.0]:
    eval_lr(c_val)

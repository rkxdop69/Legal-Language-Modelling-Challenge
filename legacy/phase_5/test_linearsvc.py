import os
import sys
import json
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from scipy.special import expit

dev_truth_file = "cs781_phase5_output/local_eval/dev_truth.json"
train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\train.json"
dev_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\dev.json"

with open(dev_truth_file, "r", encoding="utf-8") as f: dev_truth = json.load(f)
with open(train_path, "r", encoding="utf-8") as f: train_data = json.load(f)
with open(dev_path, "r", encoding="utf-8") as f: dev_data = json.load(f)

NUM_CLASSES = 100
Y_train = np.zeros((len(train_data), NUM_CLASSES), dtype=np.uint8)
for i, x in enumerate(train_data):
    for lbl in x.get("labels", []):
        if 0 <= lbl < NUM_CLASSES:
            Y_train[i, lbl] = 1

Y_dev = np.zeros((len(dev_data), NUM_CLASSES), dtype=np.uint8)
for i, item in enumerate(dev_truth):
    for lbl in item["gold"]:
        if 0 <= lbl < NUM_CLASSES:
            Y_dev[i, lbl] = 1

train_texts = [x["text"] for x in train_data]
dev_texts = [x["text"] for x in dev_data]

print("Extracting Word (1,2) + Char-WB (3,5) Features...", flush=True)
t0 = time.time()
word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True, min_df=2, stop_words="english", token_pattern=r"(?u)\b[\w<>]+\b")
char_vec = TfidfVectorizer(ngram_range=(3, 5), analyzer="char_wb", max_features=30000, sublinear_tf=True, min_df=5)
union = FeatureUnion([("word", word_vec), ("char", char_vec)], n_jobs=-1)
X_train = union.fit_transform(train_texts)
X_dev = union.transform(dev_texts)
print(f"Extracted in {time.time() - t0:.2f}s", flush=True)

for C_val in [0.5, 1.0, 2.0]:
    print(f"\n--- Training LinearSVC (C={C_val}, class_weight='balanced') ---", flush=True)
    t0 = time.time()
    lsvc = OneVsRestClassifier(LinearSVC(C=C_val, class_weight="balanced", max_iter=2000, random_state=42), n_jobs=-1)
    lsvc.fit(X_train, Y_train)
    scores = lsvc.decision_function(X_dev)
    probs = expit(scores)
    print(f"Fitted in {time.time() - t0:.2f}s", flush=True)

    # Per-class calibration
    Y_pred = np.zeros_like(probs, dtype=np.uint8)
    for c in range(NUM_CLASSES):
        y_c = Y_dev[:, c]
        p_c = probs[:, c]
        best_t, best_f = 0.5, 0.0
        for tau in np.arange(0.20, 0.85, 0.02):
            pred = (p_c >= tau).astype(np.uint8)
            f = f1_score(y_c, pred, zero_division=0)
            if f > best_f:
                best_f = f
                best_t = tau
        Y_pred[:, c] = (p_c >= best_t).astype(np.uint8)

    for i in range(len(Y_pred)):
        if Y_pred[i].sum() == 0:
            Y_pred[i, np.argmax(probs[i])] = 1

    macro = f1_score(Y_dev, Y_pred, average="macro", zero_division=0)
    micro = f1_score(Y_dev, Y_pred, average="micro", zero_division=0)
    prec = precision_score(Y_dev, Y_pred, average="macro", zero_division=0)
    rec = recall_score(Y_dev, Y_pred, average="macro", zero_division=0)
    print(f"LinearSVC C={C_val} -> Macro-F1: {macro:.4f} | Micro-F1: {micro:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | Avg labels: {Y_pred.sum()/len(Y_dev):.2f}", flush=True)

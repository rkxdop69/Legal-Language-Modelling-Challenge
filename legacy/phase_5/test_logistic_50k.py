import os
import json
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.multiclass import OneVsRestClassifier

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

# Load train and dev texts to refit the calibrated lexical model
train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\train.json"
dev_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\dev.json"

with open(train_path, "r", encoding="utf-8") as f:
    train_data = json.load(f)
with open(dev_path, "r", encoding="utf-8") as f:
    dev_data = json.load(f)

Y_train = np.zeros((len(train_data), C), dtype=np.uint8)
for i, x in enumerate(train_data):
    for lbl in x.get("labels", []):
        if 0 <= lbl < C:
            Y_train[i, lbl] = 1

train_texts = [x["text"] for x in train_data]
dev_texts = [x["text"] for x in dev_data]

vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=2)
X_train = vec.fit_transform(train_texts)
X_dev = vec.transform(dev_texts)

# Fit calibrated logistic models
from sklearn.linear_model import LogisticRegression
clf = OneVsRestClassifier(LogisticRegression(C=2.0, max_iter=200, class_weight="balanced", solver="lbfgs"), n_jobs=-1)
clf.fit(X_train, Y_train)

lexical_dev_probs = clf.predict_proba(X_dev)

# Test per-class threshold calibration
opt_tau = np.zeros(C)
Y_pred_per_class = np.zeros_like(lexical_dev_probs, dtype=np.uint8)
for c in range(C):
    y_c = Y_dev[:, c]
    prob_c = lexical_dev_probs[:, c]
    best_c_tau = 0.5
    best_c_f1 = 0.0
    for tau in np.arange(0.20, 0.85, 0.02):
        pred_c = (prob_c >= tau).astype(np.uint8)
        f1_c = f1_score(y_c, pred_c, zero_division=0)
        if f1_c > best_c_f1:
            best_c_f1 = f1_c
            best_c_tau = tau
    opt_tau[c] = best_c_tau
    Y_pred_per_class[:, c] = (prob_c >= best_c_tau).astype(np.uint8)

for i in range(len(Y_pred_per_class)):
    if Y_pred_per_class[i].sum() == 0:
        Y_pred_per_class[i, np.argmax(lexical_dev_probs[i])] = 1

macro = f1_score(Y_dev, Y_pred_per_class, average="macro", zero_division=0)
micro = f1_score(Y_dev, Y_pred_per_class, average="micro", zero_division=0)
prec = precision_score(Y_dev, Y_pred_per_class, average="macro", zero_division=0)
rec = recall_score(Y_dev, Y_pred_per_class, average="macro", zero_division=0)
print(f"\n>>> LogisticRegression (C=2.0, 50k features) Result <<<")
print(f"Macro-F1: {macro:.4f} | Micro-F1: {micro:.4f} | Macro-Precision: {prec:.4f} | Macro-Recall: {rec:.4f}")
print(f"Average predicted labels per case: {Y_pred_per_class.sum()/N:.2f}")

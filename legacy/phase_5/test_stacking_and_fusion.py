import os
import sys
import json
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from scipy.special import expit

dev_truth_file = "cs781_phase5_output/local_eval/dev_truth.json"
train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\train.json"
dev_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\dev.json"

with open(dev_truth_file, "r", encoding="utf-8") as f:
    dev_truth = json.load(f)
with open(train_path, "r", encoding="utf-8") as f:
    train_data = json.load(f)
with open(dev_path, "r", encoding="utf-8") as f:
    dev_data = json.load(f)

NUM_CLASSES = 100
Y_train = np.zeros((len(train_data), NUM_CLASSES), dtype=np.float32)
for i, x in enumerate(train_data):
    for lbl in x.get("labels", []):
        if 0 <= lbl < NUM_CLASSES:
            Y_train[i, lbl] = 1.0

Y_dev = np.zeros((len(dev_data), NUM_CLASSES), dtype=np.uint8)
for i, item in enumerate(dev_truth):
    for lbl in item["gold"]:
        if 0 <= lbl < NUM_CLASSES:
            Y_dev[i, lbl] = 1

# Compute empirical label co-occurrence matrix on training data
print("Computing label co-occurrence matrix...", flush=True)
cooccurrence = np.dot(Y_train.T, Y_train) # [100, 100]
diag = np.diag(cooccurrence)
# Jaccard / conditional probability P(c2 | c1) = cooccurrence[c1, c2] / cooccurrence[c1, c1]
cond_prob = cooccurrence / np.maximum(diag[:, None], 1)
print(f"Top 5 highest conditional co-occurrences (c1 -> c2):", flush=True)
pairs = []
for c1 in range(NUM_CLASSES):
    for c2 in range(NUM_CLASSES):
        if c1 != c2 and cooccurrence[c1, c1] >= 100:
            pairs.append((c1, c2, cond_prob[c1, c2], int(cooccurrence[c1, c2])))
pairs.sort(key=lambda x: x[2], reverse=True)
for c1, c2, cp, cnt in pairs[:10]:
    print(f"  Class {c1} -> Class {c2}: P(c2|c1) = {cp:.3f} ({cnt} times)")

# Let's see what happens if we use word n-grams (1, 3) with C=4.0
print("\nExtracting Word n-grams (1, 3) with max_features=75,000...", flush=True)
t0 = time.time()
vec = TfidfVectorizer(
    ngram_range=(1, 3),
    max_features=75000,
    sublinear_tf=True,
    min_df=2,
    stop_words="english",
    token_pattern=r"(?u)\b[\w<>]+\b"
)
train_texts = [x["text"] for x in train_data]
dev_texts = [x["text"] for x in dev_data]

X_train = vec.fit_transform(train_texts)
X_dev = vec.transform(dev_texts)
print(f"Features extracted in {time.time() - t0:.2f}s", flush=True)

# Train with C=4.0
print("Training LogisticRegression (C=4.0, class_weight='balanced')...", flush=True)
t0 = time.time()
clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=250, class_weight="balanced", solver="lbfgs"), n_jobs=-1)
clf.fit(X_train, Y_train)
probs_dev = clf.predict_proba(X_dev)
print(f"Trained in {time.time() - t0:.2f}s", flush=True)

# Test raw per-class threshold calibration
opt_tau = np.zeros(NUM_CLASSES)
Y_pred = np.zeros_like(probs_dev, dtype=np.uint8)
for c in range(NUM_CLASSES):
    y_c = Y_dev[:, c]
    p_c = probs_dev[:, c]
    best_t, best_f = 0.5, 0.0
    for tau in np.arange(0.20, 0.85, 0.02):
        pred = (p_c >= tau).astype(np.uint8)
        f = f1_score(y_c, pred, zero_division=0)
        if f > best_f:
            best_f = f
            best_t = tau
    opt_tau[c] = best_t
    Y_pred[:, c] = (p_c >= best_t).astype(np.uint8)

for i in range(len(Y_pred)):
    if Y_pred[i].sum() == 0:
        Y_pred[i, np.argmax(probs_dev[i])] = 1

macro_raw = f1_score(Y_dev, Y_pred, average="macro", zero_division=0)
micro_raw = f1_score(Y_dev, Y_pred, average="micro", zero_division=0)
print(f"\n[Raw C=4.0] Macro-F1: {macro_raw:.4f} | Micro-F1: {micro_raw:.4f}", flush=True)

# Now test Co-occurrence Graph Enhancement:
# If statute c1 is confidently predicted, boost probability of statute c2 by conditional co-occurrence!
print("\nTesting Co-occurrence Graph Gating...", flush=True)
for lambda_co in [0.05, 0.10, 0.15, 0.20]:
    probs_co = probs_dev.copy()
    # Matrix multiplication: for each doc, co-occurrence context = probs_dev @ cond_prob
    co_context = np.dot(probs_dev, cond_prob)
    # Normalize co_context
    co_context = co_context / np.maximum(co_context.max(axis=1, keepdims=True), 1e-6)
    enhanced_probs = (1.0 - lambda_co) * probs_dev + lambda_co * co_context

    Y_pred_co = np.zeros_like(enhanced_probs, dtype=np.uint8)
    for c in range(NUM_CLASSES):
        y_c = Y_dev[:, c]
        p_c = enhanced_probs[:, c]
        best_t, best_f = 0.5, 0.0
        for tau in np.arange(0.20, 0.85, 0.02):
            pred = (p_c >= tau).astype(np.uint8)
            f = f1_score(y_c, pred, zero_division=0)
            if f > best_f:
                best_f = f
                best_t = tau
        Y_pred_co[:, c] = (p_c >= best_t).astype(np.uint8)

    for i in range(len(Y_pred_co)):
        if Y_pred_co[i].sum() == 0:
            Y_pred_co[i, np.argmax(enhanced_probs[i])] = 1

    macro_co = f1_score(Y_dev, Y_pred_co, average="macro", zero_division=0)
    micro_co = f1_score(Y_dev, Y_pred_co, average="micro", zero_division=0)
    print(f"  lambda={lambda_co:.2f} -> Macro-F1: {macro_co:.4f} | Micro-F1: {micro_co:.4f}", flush=True)

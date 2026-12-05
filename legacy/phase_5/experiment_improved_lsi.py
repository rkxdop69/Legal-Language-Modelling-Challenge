import os
import sys
import json
import time
import math
import subprocess
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from scipy.special import expit

train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\train.json"
dev_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\dev.json"
test_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Test\test.json"

dev_truth_file = "cs781_phase5_output/local_eval/dev_truth.json"

print("1. Loading raw dataset...")
t0 = time.time()
with open(train_path, "r", encoding="utf-8") as f:
    train_data = json.load(f)
with open(dev_path, "r", encoding="utf-8") as f:
    dev_data = json.load(f)
with open(test_path, "r", encoding="utf-8") as f:
    test_data = json.load(f)

print(f"Loaded: Train={len(train_data)}, Dev={len(dev_data)}, Test={len(test_data)} in {time.time() - t0:.2f}s")

NUM_CLASSES = 100
Y_train = np.zeros((len(train_data), NUM_CLASSES), dtype=np.float32)
for i, x in enumerate(train_data):
    for lbl in x.get("labels", []):
        if 0 <= lbl < NUM_CLASSES:
            Y_train[i, lbl] = 1.0

Y_dev = np.zeros((len(dev_data), NUM_CLASSES), dtype=np.uint8)
for i, x in enumerate(dev_data):
    for lbl in x.get("labels", []):
        if 0 <= lbl < NUM_CLASSES:
            Y_dev[i, lbl] = 1

train_texts = [x["text"] for x in train_data]
dev_texts = [x["text"] for x in dev_data]
test_texts = [x["text"] for x in test_data]
test_ids = [str(x["id"]) for x in test_data]

print("2. Extracting Word + Subword TF-IDF representations (60,000 features)...")
t0 = time.time()
tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=60000,
    sublinear_tf=True,
    min_df=2,
    max_df=0.98,
    stop_words="english",
    token_pattern=r"(?u)\b[\w<>]+\b"  # Preserve <SECTION>, <ACT>, <ENTITY> tokens!
)
X_train = tfidf.fit_transform(train_texts)
X_dev = tfidf.transform(dev_texts)
X_test = tfidf.transform(test_texts)
print(f"TF-IDF extracted in {time.time() - t0:.2f}s. Vocabulary size: {len(tfidf.vocabulary_)}")

# -----------------------------------------------------------------------------
# Model 1: Calibrated Logistic Regression (C=2.5, balanced)
# -----------------------------------------------------------------------------
print("\n3. Training Model 1: Calibrated Logistic Regression (C=2.5)...")
t0 = time.time()
m1 = OneVsRestClassifier(LogisticRegression(C=2.5, max_iter=250, class_weight="balanced", solver="lbfgs"), n_jobs=-1)
m1.fit(X_train, Y_train)
probs1_dev = m1.predict_proba(X_dev)
probs1_test = m1.predict_proba(X_test)
print(f"Model 1 trained in {time.time() - t0:.2f}s")

# -----------------------------------------------------------------------------
# Model 2: Calibrated Ridge Classifier / Linear Model with Sigmoid (alpha=1.0)
# -----------------------------------------------------------------------------
print("\n4. Training Model 2: Ridge Classifier with Sigmoid Calibration...")
t0 = time.time()
m2 = OneVsRestClassifier(RidgeClassifier(alpha=1.0, class_weight="balanced", solver="sag"), n_jobs=-1)
m2.fit(X_train, Y_train)
# Decision function to probabilities via sigmoid
scores2_dev = m2.decision_function(X_dev)
scores2_test = m2.decision_function(X_test)
probs2_dev = expit(scores2_dev)
probs2_test = expit(scores2_test)
print(f"Model 2 trained in {time.time() - t0:.2f}s")

# -----------------------------------------------------------------------------
# Model 3: SGDClassifier with log_loss and optimal l2 penalty
# -----------------------------------------------------------------------------
print("\n5. Training Model 3: SGDClassifier (loss='log_loss', alpha=1e-5)...")
t0 = time.time()
m3 = OneVsRestClassifier(SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-5, max_iter=150, class_weight="balanced", random_state=42), n_jobs=-1)
m3.fit(X_train, Y_train)
probs3_dev = m3.predict_proba(X_dev)
probs3_test = m3.predict_proba(X_test)
print(f"Model 3 trained in {time.time() - t0:.2f}s")

# -----------------------------------------------------------------------------
# Evaluate Models & Ensemble on Dev Set
# -----------------------------------------------------------------------------
print("\n6. Evaluating Ensemble Weights...")
# Weighted ensemble
weights = [0.45, 0.35, 0.20]
ensemble_dev_probs = weights[0] * probs1_dev + weights[1] * probs2_dev + weights[2] * probs3_dev
ensemble_test_probs = weights[0] * probs1_test + weights[1] * probs2_test + weights[2] * probs3_test

# Per-class threshold calibration with fine grid
print("7. Running Fine-Grained Per-Class Threshold Optimization...")
opt_thresholds = np.zeros(NUM_CLASSES)
Y_pred_dev = np.zeros_like(ensemble_dev_probs, dtype=np.uint8)

for c in range(NUM_CLASSES):
    y_c = Y_dev[:, c]
    prob_c = ensemble_dev_probs[:, c]
    best_tau_c = 0.50
    best_f1_c = 0.0
    for tau in np.arange(0.15, 0.85, 0.02):
        pred_c = (prob_c >= tau).astype(np.uint8)
        f1_c = f1_score(y_c, pred_c, zero_division=0)
        if f1_c > best_f1_c:
            best_f1_c = f1_c
            best_tau_c = tau
    opt_thresholds[c] = best_tau_c
    Y_pred_dev[:, c] = (prob_c >= best_tau_c).astype(np.uint8)

# Enforce non-empty guarantee
zero_rows = np.where(Y_pred_dev.sum(axis=1) == 0)[0]
for i in zero_rows:
    Y_pred_dev[i, np.argmax(ensemble_dev_probs[i])] = 1

macro_f1 = f1_score(Y_dev, Y_pred_dev, average="macro", zero_division=0)
micro_f1 = f1_score(Y_dev, Y_pred_dev, average="micro", zero_division=0)
prec = precision_score(Y_dev, Y_pred_dev, average="macro", zero_division=0)
rec = recall_score(Y_dev, Y_pred_dev, average="macro", zero_division=0)
subset_acc = accuracy_score(Y_dev, Y_pred_dev)

print("\n" + "="*80)
print("ENSEMBLE PER-CLASS CALIBRATED DEV SET RESULTS:")
print(f"Macro-F1: {macro_f1:.4f}")
print(f"Micro-F1: {micro_f1:.4f}")
print(f"Macro-Precision: {prec:.4f}")
print(f"Macro-Recall: {rec:.4f}")
print(f"Subset Accuracy: {subset_acc:.4f}")
print(f"Average predicted labels per case: {Y_pred_dev.sum()/len(Y_dev):.2f}")
print("="*80)

# Verify with evaluate_phase5.py
dev_preds_list = []
with open(dev_truth_file, "r", encoding="utf-8") as f:
    dev_truth_raw = json.load(f)
for i, item in enumerate(dev_truth_raw):
    active = [int(c) for c in np.where(Y_pred_dev[i] == 1)[0]]
    dev_preds_list.append({"id": item["id"], "pred": sorted(active)})

temp_dev_file = "cs781_phase5_output/local_eval/dev_preds_ensemble.json"
with open(temp_dev_file, "w", encoding="utf-8") as f:
    json.dump(dev_preds_list, f, indent=2)

cmd = [sys.executable, "eval_scripts/evaluate_phase5.py", "--truth", dev_truth_file, "--prediction", temp_dev_file]
res = subprocess.run(cmd, capture_output=True, text=True)
print("\nOfficial Evaluator Output on Dev Set:")
print(res.stdout.strip())

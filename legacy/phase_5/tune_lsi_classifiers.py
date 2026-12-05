import os
import sys
import json
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import subprocess

train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\train.json"
dev_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\dev.json"
dev_truth_file = "cs781_phase5_output/local_eval/dev_truth.json"

print("Loading dataset...", flush=True)
with open(train_path, "r", encoding="utf-8") as f:
    train_data = json.load(f)
with open(dev_path, "r", encoding="utf-8") as f:
    dev_data = json.load(f)

NUM_CLASSES = 100
Y_train = np.zeros((len(train_data), NUM_CLASSES), dtype=np.uint8)
for i, x in enumerate(train_data):
    for lbl in x.get("labels", []):
        if 0 <= lbl < NUM_CLASSES:
            Y_train[i, lbl] = 1

Y_dev = np.zeros((len(dev_data), NUM_CLASSES), dtype=np.uint8)
for i, x in enumerate(dev_data):
    for lbl in x.get("labels", []):
        if 0 <= lbl < NUM_CLASSES:
            Y_dev[i, lbl] = 1

train_texts = [x["text"] for x in train_data]
dev_texts = [x["text"] for x in dev_data]

print(f"Dataset ready: Train={len(train_texts)}, Dev={len(dev_texts)}", flush=True)

# Test 1: Word (1,2) + Char-WB (3,5) FeatureUnion
print("\n--- Extracting Word (1,2) + Char-WB (3,5) Features ---", flush=True)
t0 = time.time()
word_vec = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=50000,
    sublinear_tf=True,
    min_df=2,
    stop_words="english",
    token_pattern=r"(?u)\b[\w<>]+\b"
)
char_vec = TfidfVectorizer(
    ngram_range=(3, 5),
    analyzer="char_wb",
    max_features=30000,
    sublinear_tf=True,
    min_df=5
)
union = FeatureUnion([
    ("word", word_vec),
    ("char", char_vec)
], n_jobs=-1)

X_train = union.fit_transform(train_texts)
X_dev = union.transform(dev_texts)
print(f"Features extracted in {time.time() - t0:.2f}s. Shape: {X_train.shape}", flush=True)

# Train Classifier A: SGDClassifier with log_loss
print("\n--- Training Model A: SGDClassifier (loss='log_loss', alpha=1e-5) ---", flush=True)
t0 = time.time()
clf_a = OneVsRestClassifier(SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-5, max_iter=200, class_weight="balanced", random_state=42), n_jobs=-1)
clf_a.fit(X_train, Y_train)
probs_a = clf_a.predict_proba(X_dev)
print(f"Model A fitted in {time.time() - t0:.2f}s", flush=True)

# Train Classifier B: SGDClassifier with modified_huber
print("\n--- Training Model B: SGDClassifier (loss='modified_huber', alpha=1e-5) ---", flush=True)
t0 = time.time()
clf_b = OneVsRestClassifier(SGDClassifier(loss="modified_huber", penalty="l2", alpha=1e-5, max_iter=200, class_weight="balanced", random_state=42), n_jobs=-1)
clf_b.fit(X_train, Y_train)
probs_b = clf_b.predict_proba(X_dev)
print(f"Model B fitted in {time.time() - t0:.2f}s", flush=True)

# Train Classifier C: LogisticRegression (C=3.0, lbfgs)
print("\n--- Training Model C: LogisticRegression (C=3.0, solver='lbfgs') ---", flush=True)
t0 = time.time()
clf_c = OneVsRestClassifier(LogisticRegression(C=3.0, max_iter=250, class_weight="balanced", solver="lbfgs"), n_jobs=-1)
clf_c.fit(X_train, Y_train)
probs_c = clf_c.predict_proba(X_dev)
print(f"Model C fitted in {time.time() - t0:.2f}s", flush=True)

# Function to calibrate thresholds and evaluate
def evaluate_probs(probs, model_name):
    opt_tau = np.zeros(NUM_CLASSES)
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
        opt_tau[c] = best_t
        Y_pred[:, c] = (p_c >= best_t).astype(np.uint8)

    for i in range(len(Y_pred)):
        if Y_pred[i].sum() == 0:
            Y_pred[i, np.argmax(probs[i])] = 1

    macro = f1_score(Y_dev, Y_pred, average="macro", zero_division=0)
    micro = f1_score(Y_dev, Y_pred, average="micro", zero_division=0)
    prec = precision_score(Y_dev, Y_pred, average="macro", zero_division=0)
    rec = recall_score(Y_dev, Y_pred, average="macro", zero_division=0)
    print(f"[{model_name}] Macro-F1: {macro:.4f} | Micro-F1: {micro:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | Avg labels: {Y_pred.sum()/len(Y_dev):.2f}", flush=True)
    return macro, opt_tau, Y_pred

evaluate_probs(probs_a, "Model A: SGD log_loss")
evaluate_probs(probs_b, "Model B: SGD modified_huber")
evaluate_probs(probs_c, "Model C: Logistic C=3.0")

# Ensemble A + B + C
ens_probs = 0.25 * probs_a + 0.35 * probs_b + 0.40 * probs_c
ens_macro, opt_tau, Y_pred_ens = evaluate_probs(ens_probs, "Ensemble A+B+C")

# Evaluate with official evaluator
dev_preds_list = []
with open(dev_truth_file, "r", encoding="utf-8") as f:
    dev_truth_raw = json.load(f)
for i, item in enumerate(dev_truth_raw):
    active = [int(c) for c in np.where(Y_pred_ens[i] == 1)[0]]
    dev_preds_list.append({"id": item["id"], "pred": sorted(active)})

temp_dev = "cs781_phase5_output/local_eval/dev_preds_tune_ensemble.json"
with open(temp_dev, "w", encoding="utf-8") as f:
    json.dump(dev_preds_list, f, indent=2)

cmd = [sys.executable, "eval_scripts/evaluate_phase5.py", "--truth", dev_truth_file, "--prediction", temp_dev]
res = subprocess.run(cmd, capture_output=True, text=True)
print("\n=== Official Evaluator Output on Dev Set ===")
print(res.stdout.strip(), flush=True)

import os
import sys
import json
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression, SGDClassifier, RidgeClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from scipy.special import expit

dev_truth_file = "cs781_phase5_output/local_eval/dev_truth.json"
train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\train.json"
dev_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\dev.json"

print("Loading data...", flush=True)
with open(dev_truth_file, "r", encoding="utf-8") as f: dev_truth = json.load(f)
with open(train_path, "r", encoding="utf-8") as f: train_data = json.load(f)
with open(dev_path, "r", encoding="utf-8") as f: dev_data = json.load(f)

N_train = len(train_data)
N_dev = len(dev_data)
NUM_CLASSES = 100

Y_train = np.zeros((N_train, NUM_CLASSES), dtype=np.float32)
for i, x in enumerate(train_data):
    for lbl in x.get("labels", []):
        if 0 <= lbl < NUM_CLASSES:
            Y_train[i, lbl] = 1.0

Y_dev = np.zeros((N_dev, NUM_CLASSES), dtype=np.uint8)
for i, item in enumerate(dev_truth):
    for lbl in item["gold"]:
        if 0 <= lbl < NUM_CLASSES:
            Y_dev[i, lbl] = 1

# Label co-occurrence conditional probability matrix P(c2 | c1)
cooc = np.dot(Y_train.T, Y_train) # [100, 100]
diag = np.diag(cooc)
cond_p = cooc / np.maximum(diag[:, None], 1.0) # cond_p[c1, c2] = P(c2 | c1)
np.fill_diagonal(cond_p, 0.0) # remove self loop

train_texts = [x["text"] for x in train_data]
dev_texts = [x["text"] for x in dev_data]

print("Extracting Word (1,2) TF-IDF features (60k)...", flush=True)
t0 = time.time()
vec = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=60000,
    sublinear_tf=True,
    min_df=2,
    stop_words="english",
    token_pattern=r"(?u)\b[\w<>]+\b"
)
X_train = vec.fit_transform(train_texts)
X_dev = vec.transform(dev_texts)
print(f"Extracted in {time.time() - t0:.2f}s", flush=True)

# Train Model 1: LogisticRegression with C=3.0, class_weight='balanced'
print("\n--- Training Model 1: LogisticRegression (C=3.0, balanced) ---", flush=True)
t0 = time.time()
lr = OneVsRestClassifier(LogisticRegression(C=3.0, max_iter=250, class_weight="balanced", solver="lbfgs"), n_jobs=-1)
lr.fit(X_train, Y_train)
probs_lr = lr.predict_proba(X_dev)
print(f"Fitted in {time.time() - t0:.2f}s", flush=True)

# Train Model 2: SGDClassifier with modified_huber
print("\n--- Training Model 2: SGDClassifier (modified_huber, alpha=1e-5) ---", flush=True)
t0 = time.time()
sgd = OneVsRestClassifier(SGDClassifier(loss="modified_huber", penalty="l2", alpha=1e-5, max_iter=250, class_weight="balanced", random_state=42), n_jobs=-1)
sgd.fit(X_train, Y_train)
probs_sgd = sgd.predict_proba(X_dev)
print(f"Fitted in {time.time() - t0:.2f}s", flush=True)

# Train Model 3: RidgeClassifier (linear margin)
print("\n--- Training Model 3: RidgeClassifier (alpha=1.0) ---", flush=True)
t0 = time.time()
ridge = OneVsRestClassifier(RidgeClassifier(alpha=1.0, class_weight="balanced", random_state=42), n_jobs=-1)
ridge.fit(X_train, Y_train)
decision_ridge = ridge.decision_function(X_dev)
probs_ridge = expit(decision_ridge)
print(f"Fitted in {time.time() - t0:.2f}s", flush=True)

# Test raw individual models
def optimize_thresholds(probs, y_true, penalty_weight=0.0):
    taus = np.zeros(NUM_CLASSES)
    y_pred = np.zeros_like(probs, dtype=np.uint8)
    for c in range(NUM_CLASSES):
        y_c = y_true[:, c]
        p_c = probs[:, c]
        best_t, best_score = 0.5, -1.0
        for tau in np.arange(0.15, 0.88, 0.02):
            pred = (p_c >= tau).astype(np.uint8)
            tp = np.sum((pred == 1) & (y_c == 1))
            fp = np.sum((pred == 1) & (y_c == 0))
            fn = np.sum((pred == 0) & (y_c == 1))
            if tp == 0:
                score = 0.0
            else:
                p = tp / (tp + fp)
                r = tp / (tp + fn)
                f1 = 2 * p * r / (p + r)
                # Apply small penalty if precision is abysmal on rare classes
                score = f1 * (1.0 - penalty_weight * max(0.0, 0.30 - p))
            if score > best_score:
                best_score = score
                best_t = tau
        taus[c] = best_t
        y_pred[:, c] = (p_c >= best_t).astype(np.uint8)

    # Argmax fallback for empty cases
    for i in range(len(y_pred)):
        if y_pred[i].sum() == 0:
            y_pred[i, np.argmax(probs[i])] = 1

    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    micro = f1_score(y_true, y_pred, average="micro", zero_division=0)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    return macro, micro, prec, rec, taus, y_pred

print("\n=== Model Benchmarks (Raw Threshold Optimization) ===", flush=True)
m, mi, p, r, _, _ = optimize_thresholds(probs_lr, Y_dev)
print(f"Model 1 (Logistic C=3.0)  -> Macro-F1: {m:.4f} | Micro-F1: {mi:.4f} | Prec: {p:.4f} | Rec: {r:.4f}", flush=True)

m, mi, p, r, _, _ = optimize_thresholds(probs_sgd, Y_dev)
print(f"Model 2 (SGD Huber)       -> Macro-F1: {m:.4f} | Micro-F1: {mi:.4f} | Prec: {p:.4f} | Rec: {r:.4f}", flush=True)

m, mi, p, r, _, _ = optimize_thresholds(probs_ridge, Y_dev)
print(f"Model 3 (Ridge alpha=1.0) -> Macro-F1: {m:.4f} | Micro-F1: {mi:.4f} | Prec: {p:.4f} | Rec: {r:.4f}", flush=True)

# Blend 1: Multi-model probability ensemble
print("\n=== Multi-Model Ensemble Blends ===", flush=True)
for w_lr, w_sgd, w_ridge in [(0.5, 0.3, 0.2), (0.45, 0.35, 0.20), (0.6, 0.2, 0.2), (0.4, 0.4, 0.2)]:
    ens_p = w_lr * probs_lr + w_sgd * probs_sgd + w_ridge * probs_ridge
    m, mi, p, r, _, _ = optimize_thresholds(ens_p, Y_dev)
    print(f"Blend ({w_lr:.2f}, {w_sgd:.2f}, {w_ridge:.2f}) -> Macro-F1: {m:.4f} | Micro-F1: {mi:.4f} | Prec: {p:.4f} | Rec: {r:.4f}", flush=True)

# Test Co-occurrence Gating on Best Blend
best_ens_p = 0.45 * probs_lr + 0.35 * probs_sgd + 0.20 * probs_ridge
print("\n=== Co-occurrence Gating on Best Blend ===", flush=True)
for lam in [0.03, 0.06, 0.10, 0.15, 0.20]:
    cooc_context = np.dot(best_ens_p, cond_p)
    cooc_norm = cooc_context / np.maximum(cooc_context.max(axis=1, keepdims=True), 1e-6)
    gated_p = (1.0 - lam) * best_ens_p + lam * cooc_norm
    m, mi, p, r, _, _ = optimize_thresholds(gated_p, Y_dev)
    print(f"Gating lambda={lam:.2f} -> Macro-F1: {m:.4f} | Micro-F1: {mi:.4f} | Prec: {p:.4f} | Rec: {r:.4f}", flush=True)

# Test Precision-Regularized Calibration on Best Blend
print("\n=== Precision-Regularized Calibration on Best Blend ===", flush=True)
for pen in [0.1, 0.2, 0.3, 0.4, 0.5]:
    m, mi, p, r, _, _ = optimize_thresholds(best_ens_p, Y_dev, penalty_weight=pen)
    print(f"Penalty weight={pen:.1f} -> Macro-F1: {m:.4f} | Micro-F1: {mi:.4f} | Prec: {p:.4f} | Rec: {r:.4f}", flush=True)

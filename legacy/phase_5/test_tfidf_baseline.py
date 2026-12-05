import os
import json
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\train.json"
dev_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\dev.json"

print("Loading data...")
with open(train_path, "r", encoding="utf-8") as f:
    train_data = json.load(f)

with open(dev_path, "r", encoding="utf-8") as f:
    dev_data = json.load(f)

print(f"Train: {len(train_data)}, Dev: {len(dev_data)}")

# Build multi-label matrices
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

print("Extracting TF-IDF features (sublinear_tf=True, max_features=30000, ngram_range=(1,2))...")
t0 = time.time()
vec = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=3)
X_train = vec.fit_transform(train_texts)
X_dev = vec.transform(dev_texts)
print(f"TF-IDF extracted in {time.time() - t0:.2f}s. Shape: {X_train.shape}")

print("Training Multi-Label Classifiers (SGDClassifier with log_loss)...")
t0 = time.time()
from sklearn.linear_model import SGDClassifier

clf = OneVsRestClassifier(SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-5, max_iter=100, class_weight="balanced", random_state=42), n_jobs=-1)
clf.fit(X_train, Y_train)
print(f"Model trained in {time.time() - t0:.2f}s")

dev_probs = clf.predict_proba(X_dev)

# Test thresholding
best_tau, best_macro = 0.5, 0.0
for tau in np.arange(0.2, 0.8, 0.05):
    p = (dev_probs >= tau).astype(np.uint8)
    # Ensure at least 1 prediction
    for i in range(len(p)):
        if p[i].sum() == 0:
            p[i, np.argmax(dev_probs[i])] = 1
    m = f1_score(Y_dev, p, average="macro", zero_division=0)
    if m > best_macro:
        best_macro = m
        best_tau = tau

print(f"Global tau={best_tau:.2f} -> Macro-F1: {best_macro:.4f}")

# Now test per-class threshold calibration
opt_tau = np.zeros(NUM_CLASSES)
Y_pred_per_class = np.zeros_like(dev_probs, dtype=np.uint8)
for c in range(NUM_CLASSES):
    y_c = Y_dev[:, c]
    prob_c = dev_probs[:, c]
    best_c_tau = 0.5
    best_c_f1 = 0.0
    for tau in np.arange(0.15, 0.85, 0.03):
        pred_c = (prob_c >= tau).astype(np.uint8)
        f1_c = f1_score(y_c, pred_c, zero_division=0)
        if f1_c > best_c_f1:
            best_c_f1 = f1_c
            best_c_tau = tau
    opt_tau[c] = best_c_tau
    Y_pred_per_class[:, c] = (prob_c >= best_c_tau).astype(np.uint8)

for i in range(len(Y_pred_per_class)):
    if Y_pred_per_class[i].sum() == 0:
        Y_pred_per_class[i, np.argmax(dev_probs[i])] = 1

per_class_macro = f1_score(Y_dev, Y_pred_per_class, average="macro", zero_division=0)
per_class_micro = f1_score(Y_dev, Y_pred_per_class, average="micro", zero_division=0)
print(f"Per-Class Calibrated Macro-F1: {per_class_macro:.4f} | Micro-F1: {per_class_micro:.4f}")

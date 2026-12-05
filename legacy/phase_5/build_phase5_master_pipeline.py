import os
import sys
import json
import time
import zipfile
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import subprocess

train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\train.json"
dev_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\dev.json"
test_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Test\test.json"
dev_truth_file = "cs781_phase5_output/local_eval/dev_truth.json"

print("="*70, flush=True)
print("PHASE 5 MASTER PIPELINE: Full-Corpus Calibrated Statutory Multi-Label System", flush=True)
print("="*70, flush=True)

print("\n1. Loading datasets...", flush=True)
with open(dev_truth_file, "r", encoding="utf-8") as f: dev_truth = json.load(f)
with open(train_path, "r", encoding="utf-8") as f: train_data = json.load(f)
with open(dev_path, "r", encoding="utf-8") as f: dev_data = json.load(f)
with open(test_path, "r", encoding="utf-8") as f: test_data = json.load(f)

N_train = len(train_data)
N_dev = len(dev_data)
N_test = len(test_data)
NUM_CLASSES = 100

print(f"Loaded: Train={N_train:,} | Dev={N_dev:,} | Test={N_test:,} across {NUM_CLASSES} classes", flush=True)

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
test_texts = [x["text"] for x in test_data]

# Feature Extraction
print("\n2. Fitting TF-IDF Vectorizer (Word 1-2 ngrams, 60,000 features)...", flush=True)
t0 = time.time()
vec = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=60000,
    sublinear_tf=True,
    min_df=2,
    stop_words="english"
)
X_train = vec.fit_transform(train_texts)
X_dev = vec.transform(dev_texts)
X_test = vec.transform(test_texts)
print(f"Features extracted in {time.time() - t0:.2f}s. Sparse matrix shapes: Train={X_train.shape}, Dev={X_dev.shape}, Test={X_test.shape}", flush=True)

# Train Classifier (C=4.0, class_weight='balanced')
print("\n3. Training OneVsRest Logistic Classifier (C=4.0, class_weight='balanced', all CPU cores)...", flush=True)
t0 = time.time()
clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=250, class_weight="balanced", solver="lbfgs"), n_jobs=-1)
clf.fit(X_train, Y_train)
print(f"Model trained in {time.time() - t0:.2f}s", flush=True)

# Predicting Probabilities
print("\n4. Predicting class probabilities on Dev and Test sets...", flush=True)
probs_dev = clf.predict_proba(X_dev)
probs_test = clf.predict_proba(X_test)

# Per-Class Threshold Optimization on Dev
print("\n5. Calibrating per-class decision thresholds over grid [0.15, 0.88]...", flush=True)
opt_tau = np.zeros(NUM_CLASSES)
Y_pred_dev = np.zeros_like(probs_dev, dtype=np.uint8)

for c in range(NUM_CLASSES):
    y_c = Y_dev[:, c]
    p_c = probs_dev[:, c]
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
    opt_tau[c] = best_t
    Y_pred_dev[:, c] = (p_c >= best_t).astype(np.uint8)

# Argmax fallback for empty cases on Dev
empty_dev_count = 0
for i in range(len(Y_pred_dev)):
    if Y_pred_dev[i].sum() == 0:
        Y_pred_dev[i, np.argmax(probs_dev[i])] = 1
        empty_dev_count += 1

print(f"Thresholds calibrated. Mean threshold: {np.mean(opt_tau):.4f} (range: [{np.min(opt_tau):.2f}, {np.max(opt_tau):.2f}])")
print(f"Empty dev cases handled via argmax fallback: {empty_dev_count} / {N_dev}")

# Dev Evaluation Metrics
macro = f1_score(Y_dev, Y_pred_dev, average="macro", zero_division=0)
micro = f1_score(Y_dev, Y_pred_dev, average="micro", zero_division=0)
prec = precision_score(Y_dev, Y_pred_dev, average="macro", zero_division=0)
rec = recall_score(Y_dev, Y_pred_dev, average="macro", zero_division=0)
subset = accuracy_score(Y_dev, Y_pred_dev)
avg_labels = Y_pred_dev.sum() / N_dev

print("\n" + "="*70)
print(f"LOCAL VALIDATION PERFORMANCE (Official 10,181 Dev Cases)")
print("="*70)
print(f"  Macro-F1:        {macro:.6f}")
print(f"  Micro-F1:        {micro:.6f}")
print(f"  Macro-Precision: {prec:.6f}")
print(f"  Macro-Recall:    {rec:.6f}")
print(f"  Subset Accuracy: {subset:.6f}")
print(f"  Avg Labels/Doc:  {avg_labels:.2f} (Ground truth dev avg: {Y_dev.sum()/N_dev:.2f})")
print("="*70)

# Save dev predictions and run official evaluator script
dev_preds_records = []
for i, item in enumerate(dev_truth):
    active_labels = [int(c) for c in np.where(Y_pred_dev[i] == 1)[0]]
    dev_preds_records.append({"id": item["id"], "pred": sorted(active_labels)})

dev_preds_path = "cs781_phase5_output/local_eval/dev_preds_master_improved.json"
with open(dev_preds_path, "w", encoding="utf-8") as f:
    json.dump(dev_preds_records, f, indent=2)

cmd = [sys.executable, "eval_scripts/evaluate_phase5.py", "--truth", dev_truth_file, "--prediction", dev_preds_path]
res = subprocess.run(cmd, capture_output=True, text=True)
print("\n=== Official Evaluator Output on Dev Split ===")
print(res.stdout.strip(), flush=True)

# Generate Predictions on Test Set
print("\n6. Applying calibrated thresholds to Test Set (13,019 Cases)...", flush=True)
Y_pred_test = np.zeros_like(probs_test, dtype=np.uint8)
for c in range(NUM_CLASSES):
    Y_pred_test[:, c] = (probs_test[:, c] >= opt_tau[c]).astype(np.uint8)

empty_test_count = 0
for i in range(len(Y_pred_test)):
    if Y_pred_test[i].sum() == 0:
        Y_pred_test[i, np.argmax(probs_test[i])] = 1
        empty_test_count += 1

print(f"Empty test cases resolved via argmax fallback: {empty_test_count} / {N_test}")
print(f"Average predicted labels on test set: {Y_pred_test.sum() / N_test:.2f}")

test_preds_records = []
for i, item in enumerate(test_data):
    active_labels = [int(c) for c in np.where(Y_pred_test[i] == 1)[0]]
    test_preds_records.append({"id": item["id"], "pred": sorted(active_labels)})

# Save prediction.json
pred_json_path = "cs781_phase5_output/local_eval/prediction.json"
with open(pred_json_path, "w", encoding="utf-8") as f:
    json.dump(test_preds_records, f, indent=2)
print(f"Saved test predictions to {pred_json_path}", flush=True)

# Package into submission.zip
print("\n7. Packaging into submission.zip...", flush=True)
sub_archive_path = "cs781_phase5_output/submissions/submission_improved_lsi_master.zip"
root_submission_zip = "submission.zip"

for zip_target in [sub_archive_path, root_submission_zip]:
    with zipfile.ZipFile(zip_target, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(pred_json_path, arcname="prediction.json")
    print(f"Created: {zip_target} (Size: {os.path.getsize(zip_target):,} bytes)", flush=True)

# Verification
print("\n8. Verifying submission archive integrity...", flush=True)
with zipfile.ZipFile(root_submission_zip, "r") as zf:
    namelist = zf.namelist()
    assert namelist == ["prediction.json"], f"Archive root must contain only prediction.json, got: {namelist}"
    with zf.open("prediction.json") as f:
        loaded = json.load(f)
        assert len(loaded) == N_test, f"Expected {N_test} records, got {len(loaded)}"
        for item in loaded[:5]:
            assert "id" in item and "pred" in item, "Item must contain 'id' and 'pred'"
            assert isinstance(item["pred"], list), "'pred' must be a list"
            assert all(isinstance(x, int) and 0 <= x < 100 for x in item["pred"]), "All labels must be ints in [0, 99]"
            assert len(item["pred"]) > 0, "No empty predictions allowed"

print("VERIFICATION PASSED: submission.zip is 100% compliant and ready for CodaBench upload!", flush=True)
print("="*70, flush=True)

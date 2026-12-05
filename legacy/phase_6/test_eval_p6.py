import os
import json
import subprocess
import sys

os.makedirs("cs781_phase6_output/local_eval", exist_ok=True)

truth = {
    "doc_001": "The Supreme Court dismissed the appeal and held that the sales tax assessment was valid.",
    "doc_002": "The High Court quashed the criminal proceedings against the accused under Section 482 CrPC."
}

pred = [
    {"id": "doc_001", "summary": "The Supreme Court dismissed the appeal regarding sales tax assessment as valid."},
    {"id": "doc_002", "summary": "The High Court quashed the criminal proceedings against the accused under Section 482."}
]

truth_path = "cs781_phase6_output/local_eval/dummy_truth.json"
pred_path = "cs781_phase6_output/local_eval/dummy_pred.json"

with open(truth_path, "w", encoding="utf-8") as f:
    json.dump(truth, f)

with open(pred_path, "w", encoding="utf-8") as f:
    json.dump(pred, f)

res = subprocess.run([
    sys.executable, "eval_scripts/evaluate_phase6.py",
    "--truth", truth_path,
    "--prediction", pred_path
], capture_output=True, text=True)

print("Return code:", res.returncode)
print("Stdout:\n", res.stdout)
print("Stderr:\n", res.stderr)

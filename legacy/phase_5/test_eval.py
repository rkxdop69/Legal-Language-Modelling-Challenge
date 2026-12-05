import json
import subprocess
import sys

truth_file = "cs781_phase5_output/local_eval/dev_truth.json"
with open(truth_file, "r", encoding="utf-8") as f:
    dev_truth = json.load(f)

# Mock prediction: pick the 3 most frequent labels [5, 34, 97]
dummy_pred = [{"id": x["id"], "pred": [5, 34, 97]} for x in dev_truth]
dummy_pred_file = "cs781_phase5_output/local_eval/dummy_pred.json"
with open(dummy_pred_file, "w", encoding="utf-8") as f:
    json.dump(dummy_pred, f)

cmd = [
    sys.executable,
    "eval_scripts/evaluate_phase5.py",
    "--truth", truth_file,
    "--prediction", dummy_pred_file
]
res = subprocess.run(cmd, capture_output=True, text=True)
print("Return code:", res.returncode)
print("STDOUT:\n", res.stdout)
print("STDERR:\n", res.stderr)

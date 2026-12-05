import json
import subprocess
import sys
import os

base_dir = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_7_PCR"

dev_file = os.path.join(base_dir, "Dev", "dev.json")
dev_cand_file = os.path.join(base_dir, "Dev", "dev_candidates.json")

with open(dev_file, "r", encoding="utf-8") as f:
    dev_data = json.load(f)

with open(dev_cand_file, "r", encoding="utf-8") as f:
    dev_cand = json.load(f)

os.makedirs("cs781_phase7_output/local_eval", exist_ok=True)
cand_ids_file = "cs781_phase7_output/local_eval/dev_candidate_ids.json"
cand_ids_list = list(dev_cand.keys())
with open(cand_ids_file, "w", encoding="utf-8") as f:
    json.dump(cand_ids_list, f)

# Create a baseline dummy prediction: take first 7 candidates for each query
dummy_pred = {}
for q in dev_data:
    dummy_pred[q] = cand_ids_list[:7]

dummy_pred_file = "cs781_phase7_output/local_eval/dummy_pred.json"
with open(dummy_pred_file, "w", encoding="utf-8") as f:
    json.dump(dummy_pred, f)

# Run evaluate_phase7.py
cmd = [
    sys.executable,
    "eval_scripts/evaluate_phase7.py",
    "--truth", dev_file,
    "--prediction", dummy_pred_file,
    "--candidate-ids", cand_ids_file
]
res = subprocess.run(cmd, capture_output=True, text=True)
print("Return code:", res.returncode)
print("Stdout:\n", res.stdout)
print("Stderr:\n", res.stderr)

import json
import subprocess
import sys
import os

with open("cs781_phase6_output/local_eval/dev_truth.json", "r", encoding="utf-8") as f:
    dev_truth = json.load(f)

with open("cs781_phase6_output/local_eval/dev_docs.json", "r", encoding="utf-8") as f:
    dev_docs = json.load(f)

# Take 10 cases for quick calibration
eval_ids = list(dev_truth.keys())[:10]
sub_truth = {k: dev_truth[k] for k in eval_ids}
sub_docs = [x for x in dev_docs if x["id"] in eval_ids]

with open("cs781_phase6_output/local_eval/test_sub_truth.json", "w", encoding="utf-8") as f:
    json.dump(sub_truth, f)

# Strategy 1: Lead sentences (first 250 words)
preds_lead = []
for x in sub_docs:
    words = x["document"].split()
    lead_summary = " ".join(words[:250])
    preds_lead.append({"id": x["id"], "summary": lead_summary})

with open("cs781_phase6_output/local_eval/test_sub_pred_lead.json", "w", encoding="utf-8") as f:
    json.dump(preds_lead, f)

# Strategy 2: Head + Tail salient context (first 150 words + last 150 words)
preds_head_tail = []
for x in sub_docs:
    words = x["document"].split()
    if len(words) > 300:
        ht_summary = " ".join(words[:150]) + " In the operative judgment, " + " ".join(words[-150:])
    else:
        ht_summary = " ".join(words)
    preds_head_tail.append({"id": x["id"], "summary": ht_summary})

with open("cs781_phase6_output/local_eval/test_sub_pred_ht.json", "w", encoding="utf-8") as f:
    json.dump(preds_head_tail, f)

print("--- Evaluating Strategy 1: Lead 250 words ---")
res1 = subprocess.run([
    sys.executable, "eval_scripts/evaluate_phase6.py",
    "--truth", "cs781_phase6_output/local_eval/test_sub_truth.json",
    "--prediction", "cs781_phase6_output/local_eval/test_sub_pred_lead.json"
], capture_output=True, text=True)
print(res1.stdout.strip())

print("\n--- Evaluating Strategy 2: Head + Tail Salient Framing ---")
res2 = subprocess.run([
    sys.executable, "eval_scripts/evaluate_phase6.py",
    "--truth", "cs781_phase6_output/local_eval/test_sub_truth.json",
    "--prediction", "cs781_phase6_output/local_eval/test_sub_pred_ht.json"
], capture_output=True, text=True)
print(res2.stdout.strip())

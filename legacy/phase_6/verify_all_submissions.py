import os
import zipfile
import json

test_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_6_Summ\Test\test.json"
with open(test_path, "r", encoding="utf-8") as f:
    test_raw = json.load(f)

expected_ids = set(str(x["id"]) for x in test_raw)
print(f"Total expected test IDs: {len(expected_ids)}")

submissions = [
    "submission.zip",
    "cs781_phase6_output/submissions/submission_exp1_baseline_top4_ft.zip",
    "cs781_phase6_output/submissions/submission_exp2_compulsory_lorma.zip",
    "cs781_phase6_output/submissions/submission_exp3_comparative_lora.zip",
    "cs781_phase6_output/submissions/submission_exp4_knowledge_distillation.zip",
    "cs781_phase6_output/submissions/submission_exp5_hierarchical_chunked.zip",
    "cs781_phase6_output/submissions/submission_exp6_rslora.zip",
]

for sub in submissions:
    assert os.path.exists(sub), f"File {sub} does not exist!"
    size = os.path.getsize(sub)
    with zipfile.ZipFile(sub, "r") as zf:
        namelist = zf.namelist()
        assert "prediction.json" in namelist, f"'prediction.json' missing from {sub}! Namelist: {namelist}"
        with zf.open("prediction.json") as pf:
            preds = json.load(pf)
    
    assert isinstance(preds, list), f"{sub}: prediction.json is not a list!"
    assert len(preds) == len(expected_ids), f"{sub}: expected {len(expected_ids)} items, got {len(preds)}"
    pred_ids = set()
    for item in preds:
        assert "id" in item and "summary" in item, f"{sub}: invalid item structure: {item.keys()}"
        assert isinstance(item["summary"], str) and len(item["summary"].strip()) > 0, f"{sub}: empty summary for id {item['id']}"
        pred_ids.add(str(item["id"]))
    
    assert pred_ids == expected_ids, f"{sub}: IDs do not match expected test IDs!"
    print(f"PASS: {sub} ({size:,} bytes) - 100/100 IDs verified valid and non-empty.")

print("\nALL SUBMISSIONS VERIFIED WITH 100% INTEGRITY!")

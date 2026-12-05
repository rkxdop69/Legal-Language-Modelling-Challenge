import os
import json
import zipfile

test_file = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Test\test.json"
with open(test_file, "r", encoding="utf-8") as f:
    test_raw = json.load(f)

test_ids = [str(x["id"]) for x in test_raw]
print(f"Total test set IDs expected: {len(test_ids)}")

root_zip = "submission.zip"
with zipfile.ZipFile(root_zip, "r") as zf:
    namelist = zf.namelist()
    print("Files in submission.zip:", namelist)
    assert "prediction.json" in namelist, "prediction.json missing from root!"
    with zf.open("prediction.json") as pf:
        preds = json.load(pf)

print(f"Total predictions found: {len(preds)}")
assert len(preds) == len(test_ids), f"Count mismatch! Expected {len(test_ids)}, got {len(preds)}"

seen_ids = set()
statute_counts = []
for idx, item in enumerate(preds):
    assert "id" in item and "pred" in item, f"Missing id or pred in item {idx}"
    cid = str(item["id"])
    assert cid not in seen_ids, f"Duplicate ID: {cid}"
    seen_ids.add(cid)
    
    pred_list = item["pred"]
    assert isinstance(pred_list, list), f"Pred is not list in {cid}"
    assert len(pred_list) > 0, f"Empty prediction list in {cid}"
    assert len(pred_list) == len(set(pred_list)), f"Duplicate statutes in {cid}"
    for s in pred_list:
        assert isinstance(s, int) and not isinstance(s, bool), f"Invalid statute {s} in {cid}"
        assert 0 <= s < 100, f"Statute {s} out of bounds in {cid}"
    statute_counts.append(len(pred_list))

assert seen_ids == set(test_ids), "IDs do not match test set IDs exactly!"
print("Min statutes per case:", min(statute_counts))
print("Max statutes per case:", max(statute_counts))
print("Avg statutes per case:", sum(statute_counts) / len(statute_counts))
print("ALL SUBMISSION INTEGRITY CHECKS PASSED 100%!")

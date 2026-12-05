import json
from collections import Counter

dev_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\dev.json"
train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\train.json"

with open(train_path, "r", encoding="utf-8") as f:
    train_data = json.load(f)

with open(dev_path, "r", encoding="utf-8") as f:
    dev_data = json.load(f)

train_counts = Counter([lbl for x in train_data for lbl in x["labels"]])
dev_counts = Counter([lbl for x in dev_data for lbl in x["labels"]])

print("10 least frequent labels in train:")
print(sorted(train_counts.items(), key=lambda x: x[1])[:10])

print("\n10 least frequent labels in dev:")
print(sorted(dev_counts.items(), key=lambda x: x[1])[:10])

# Verify evaluate_phase5 format with dev data
dev_truth = [{"id": x["id"], "gold": sorted(list(set(x["labels"])))} for x in dev_data]
with open("dev_truth.json", "w", encoding="utf-8") as f:
    json.dump(dev_truth, f)

print(f"\nWrote dev_truth.json ({len(dev_truth)} items) to verify local evaluation.")

import os
import json
import random

random.seed(42)

os.makedirs("cs781_phase6_output/checkpoints", exist_ok=True)
os.makedirs("cs781_phase6_output/local_eval", exist_ok=True)
os.makedirs("cs781_phase6_output/submissions", exist_ok=True)

train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_6_Summ\Train\train.json"
test_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_6_Summ\Test\test.json"

print("Loading train.json...")
with open(train_path, "r", encoding="utf-8") as f:
    train_data = json.load(f)

# Filter out empty summaries if any
valid_train = [x for x in train_data if x.get("summary") and len(x["summary"].strip()) > 20]
print(f"Total valid training cases: {len(valid_train)} (from {len(train_data)})")

# Deterministic shuffle
indices = list(range(len(valid_train)))
random.shuffle(indices)

dev_size = 200
dev_indices = set(indices[:dev_size])

dev_items = [valid_train[i] for i in dev_indices]
train_split = [valid_train[i] for i in indices[dev_size:]]

# Format dev truth: {"doc_id": "reference summary", ...} as expected by evaluate_phase6.py
dev_truth = {x["id"]: x["summary"].strip() for x in dev_items}
dev_docs = [{"id": x["id"], "document": x["document"]} for x in dev_items]

with open("cs781_phase6_output/local_eval/dev_truth.json", "w", encoding="utf-8") as f:
    json.dump(dev_truth, f, indent=2)

with open("cs781_phase6_output/local_eval/dev_docs.json", "w", encoding="utf-8") as f:
    json.dump(dev_docs, f, indent=2)

print(f"Created dev split: {len(dev_truth)} cases saved to cs781_phase6_output/local_eval/dev_truth.json")
print(f"Remaining training split: {len(train_split)} cases")

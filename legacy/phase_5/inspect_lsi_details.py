import os
import json
from collections import Counter
import re

snapshot_dir = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI"

# Check all files in snapshot_dir
for root, dirs, files in os.walk(snapshot_dir):
    for f in files:
        p = os.path.join(root, f)
        print(f"File: {p} ({os.path.getsize(p) / (1024*1024):.2f} MB)")

train_path = os.path.join(snapshot_dir, "Train", "train.json")
dev_path = os.path.join(snapshot_dir, "Train", "dev.json")

with open(train_path, "r", encoding="utf-8") as f:
    train_data = json.load(f)

print(f"\nTotal train cases: {len(train_data)}")

# Inspect first 5 cases in detail
for i in range(5):
    item = train_data[i]
    print(f"\n--- Case {i}: ID={item['id']} | Labels={item['labels']} ---")
    text = item["text"]
    print(f"Total length: {len(text)} chars, {len(text.split())} words")
    print("Beginning 500 chars:")
    print(repr(text[:500]))
    print("Ending 500 chars:")
    print(repr(text[-500:]))
    # Look for mentions of statutes, acts, sections, or masking tokens
    masks = re.findall(r'<[A-Z_]+>', text)
    print(f"Mask tokens found: {Counter(masks).most_common(10)}")

# Check label distribution and correlations
labels_per_doc = [len(x["labels"]) for x in train_data]
print(f"\nLabels per doc: min={min(labels_per_doc)}, max={max(labels_per_doc)}, avg={sum(labels_per_doc)/len(labels_per_doc):.2f}")

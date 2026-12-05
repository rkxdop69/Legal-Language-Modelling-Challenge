import json
import random
from collections import Counter

dev_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\dev.json"
train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\train.json"

with open(train_path, "r", encoding="utf-8") as f:
    train_data = json.load(f)

# Group case indices by label
label_to_indices = {c: [] for c in range(100)}
for idx, x in enumerate(train_data):
    for lbl in x["labels"]:
        label_to_indices[lbl].append(idx)

# Greedily select samples to ensure rare classes get ample coverage
selected_indices = set()
random.seed(42)

# First, ensure every class has at least 80 samples
for c in range(100):
    candidates = label_to_indices[c]
    random.shuffle(candidates)
    for idx in candidates[:80]:
        selected_indices.add(idx)

print(f"After ensuring >=80 per class: {len(selected_indices)} unique cases selected.")

# If less than desired target (e.g. 10,000), add randomly from remaining
target_size = 10000
remaining = list(set(range(len(train_data))) - selected_indices)
random.shuffle(remaining)
for idx in remaining[:target_size - len(selected_indices)]:
    selected_indices.add(idx)

print(f"Final selected subset size: {len(selected_indices)} cases.")

subset_labels = [lbl for idx in selected_indices for lbl in train_data[idx]["labels"]]
counts = Counter(subset_labels)
print(f"Min class count in subset: {min(counts.values())} (class: {min(counts, key=counts.get)})")
print(f"Max class count in subset: {max(counts.values())} (class: {max(counts, key=counts.get)})")
print(f"Total unique classes represented: {len(counts)} / 100")

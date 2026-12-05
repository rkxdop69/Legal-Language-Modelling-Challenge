import os
import json
from collections import Counter
from huggingface_hub import hf_hub_download
import dotenv

dotenv.load_dotenv("C:/Users/kumar/OneDrive/Desktop/CS781/Project/.env")
hf_token = os.getenv("HF_TOKEN")

repo_id = "Exploration-Lab/CS-781-Capstone"

train_path = hf_hub_download(repo_id=repo_id, filename="Phase_5_LSI/Train/train.json", repo_type="dataset", token=hf_token)
dev_path = hf_hub_download(repo_id=repo_id, filename="Phase_5_LSI/Train/dev.json", repo_type="dataset", token=hf_token)
test_path = hf_hub_download(repo_id=repo_id, filename="Phase_5_LSI/Test/test.json", repo_type="dataset", token=hf_token)

print(f"Train path: {train_path}")
print(f"Dev path: {dev_path}")
print(f"Test path: {test_path}")

with open(train_path, "r", encoding="utf-8") as f:
    train_data = json.load(f)

with open(dev_path, "r", encoding="utf-8") as f:
    dev_data = json.load(f)

with open(test_path, "r", encoding="utf-8") as f:
    test_data = json.load(f)

print(f"\n--- Counts ---")
print(f"Train examples: {len(train_data)}")
print(f"Dev examples: {len(dev_data)}")
print(f"Test examples: {len(test_data)}")

# Check duplicate IDs
train_ids = [x["id"] for x in train_data]
dev_ids = [x["id"] for x in dev_data]
test_ids = [x["id"] for x in test_data]

print(f"Unique Train IDs: {len(set(train_ids))} (Duplicates: {len(train_ids) - len(set(train_ids))})")
print(f"Unique Dev IDs: {len(set(dev_ids))} (Duplicates: {len(dev_ids) - len(set(dev_ids))})")
print(f"Unique Test IDs: {len(set(test_ids))} (Duplicates: {len(test_ids) - len(set(test_ids))})")

# Sample records
print("\n--- Train Sample ---")
print("ID:", train_data[0]["id"])
print("Labels:", train_data[0].get("labels"))
print("Text snippet:", repr(train_data[0]["text"][:200]))

print("\n--- Dev Sample ---")
print("ID:", dev_data[0]["id"])
print("Labels:", dev_data[0].get("labels"))
print("Text snippet:", repr(dev_data[0]["text"][:200]))

print("\n--- Test Sample ---")
print("ID:", test_data[0]["id"])
print("Keys:", list(test_data[0].keys()))
print("Text snippet:", repr(test_data[0]["text"][:200]))

# Label distribution across train and dev
all_train_labels = [lbl for x in train_data for lbl in x.get("labels", [])]
all_dev_labels = [lbl for x in dev_data for lbl in x.get("labels", [])]
all_labels = set(all_train_labels + all_dev_labels)

min_label = min(all_labels) if all_labels else None
max_label = max(all_labels) if all_labels else None
print(f"\n--- Label Statistics ---")
print(f"Unique labels in train: {len(set(all_train_labels))}")
print(f"Unique labels in dev: {len(set(all_dev_labels))}")
print(f"Total unique labels: {len(all_labels)}")
print(f"Min label index: {min_label}, Max label index: {max_label}")

# Are any labels in dev not in train?
unseen_in_dev = set(all_dev_labels) - set(all_train_labels)
print(f"Labels in Dev unseen in Train: {len(unseen_in_dev)}: {unseen_in_dev}")

train_label_counts = Counter(all_train_labels)
print(f"Top 10 most common statutes in train: {train_label_counts.most_common(10)}")
rare_statutes = [lbl for lbl, count in train_label_counts.items() if count <= 5]
print(f"Rare statutes (<=5 occurrences in train): {len(rare_statutes)} / {len(train_label_counts)}")

# Number of labels per example
train_num_labels = [len(x.get("labels", [])) for x in train_data]
dev_num_labels = [len(x.get("labels", [])) for x in dev_data]
print(f"\n--- Multi-Label Statistics ---")
print(f"Train labels per example: min={min(train_num_labels)}, max={max(train_num_labels)}, avg={sum(train_num_labels)/len(train_num_labels):.2f}")
print(f"Dev labels per example: min={min(dev_num_labels)}, max={max(dev_num_labels)}, avg={sum(dev_num_labels)/len(dev_num_labels):.2f}")

# Document length statistics
train_lens = [len(x["text"].split()) for x in train_data]
print(f"\n--- Text Word Count Statistics ---")
print(f"Train words: min={min(train_lens)}, max={max(train_lens)}, avg={sum(train_lens)/len(train_lens):.1f}")

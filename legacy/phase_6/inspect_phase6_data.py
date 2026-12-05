import json
import numpy as np

train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_6_Summ\Train\train.json"
test_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_6_Summ\Test\test.json"

print("Loading train.json...")
with open(train_path, "r", encoding="utf-8") as f:
    train_data = json.load(f)

print("Loading test.json...")
with open(test_path, "r", encoding="utf-8") as f:
    test_data = json.load(f)

print(f"Total Train Examples: {len(train_data):,}")
print(f"Total Test Examples:  {len(test_data):,}")

print("\nTrain sample keys:", train_data[0].keys())
print("Test sample keys:", test_data[0].keys())

print(f"\nTrain sample 0 ID: {train_data[0].get('id')}")
print(f"Train sample 0 Document snippet (first 300 chars):\n{train_data[0].get('document', '')[:300]}...")
print(f"Train sample 0 Summary:\n{train_data[0].get('summary', '')}")

doc_lens = [len(x.get('document', '').split()) for x in train_data]
summ_lens = [len(x.get('summary', '').split()) for x in train_data]

print("\n--- Length Statistics (Word Counts) ---")
print(f"Document Words - Mean: {np.mean(doc_lens):.1f}, Median: {np.median(doc_lens):.1f}, Min: {np.min(doc_lens)}, Max: {np.max(doc_lens)}")
print(f"Summary Words  - Mean: {np.mean(summ_lens):.1f}, Median: {np.median(summ_lens):.1f}, Min: {np.min(summ_lens)}, Max: {np.max(summ_lens)}")

test_doc_lens = [len(x.get('document', '').split()) for x in test_data]
print(f"Test Document Words - Mean: {np.mean(test_doc_lens):.1f}, Median: {np.median(test_doc_lens):.1f}, Min: {np.min(test_doc_lens)}, Max: {np.max(test_doc_lens)}")

test_ids = [x.get('id') for x in test_data]
print(f"Test IDs: first 5: {test_ids[:5]}, last 5: {test_ids[-5:]}")
print(f"Unique test IDs count: {len(set(test_ids))} / {len(test_ids)}")

import json
import os

base_dir = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_7_PCR"

for split in ["Dev", "Test", "Train"]:
    split_dir = os.path.join(base_dir, split)
    print(f"\n{'='*30} {split} {'='*30}")
    
    # Query file
    q_file = os.path.join(split_dir, f"{split.lower()}.json")
    with open(q_file, "r", encoding="utf-8") as f:
        q_data = json.load(f)
    print(f"Queries count: {len(q_data):,} (type: {type(q_data)})")
    
    # Inspect first query
    first_key = list(q_data.keys())[0] if isinstance(q_data, dict) else 0
    first_val = q_data[first_key]
    print(f"Sample Query ID: {first_key}")
    if isinstance(first_val, dict):
        print(f"  Keys: {list(first_val.keys())}")
        if "relevant_candidates" in first_val:
            print(f"  Relevant candidates count: {len(first_val['relevant_candidates'])}")
            print(f"  Sample relevant: {first_val['relevant_candidates'][:5]}")
        if "text" in first_val:
            txt = first_val["text"]
            if isinstance(txt, list):
                print(f"  Text sentences count: {len(txt)}, sample sentence 1: {txt[0][:100]}...")
            else:
                print(f"  Text length: {len(txt)}, sample: {txt[:100]}...")
    
    # Candidates file
    c_file = os.path.join(split_dir, f"{split.lower()}_candidates.json")
    with open(c_file, "r", encoding="utf-8") as f:
        c_data = json.load(f)
    print(f"Candidates pool count: {len(c_data):,} (type: {type(c_data)})")
    first_c_key = list(c_data.keys())[0] if isinstance(c_data, dict) else 0
    first_c_val = c_data[first_c_key]
    print(f"Sample Candidate ID: {first_c_key}")
    if isinstance(first_c_val, dict):
        print(f"  Keys: {list(first_c_val.keys())}")
        if "text" in first_c_val:
            txt = first_c_val["text"]
            if isinstance(txt, list):
                print(f"  Text sentences count: {len(txt)}, sample: {txt[0][:100]}...")
            else:
                print(f"  Text length: {len(txt)}, sample: {txt[:100]}...")

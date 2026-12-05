import json

train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\train.json"
with open(train_path, "r", encoding="utf-8") as f:
    train_data = json.load(f)

# Find examples of class 8, class 20, class 28, class 34
for target_c in [8, 20, 28, 34]:
    print(f"\n=== Examples of Class {target_c} ===")
    count = 0
    for x in train_data:
        if target_c in x.get("labels", []):
            print(f"ID: {x['id']} | Labels: {x['labels']}")
            print(f"Text snippet: {x['text'][:300]}...")
            count += 1
            if count >= 2:
                break

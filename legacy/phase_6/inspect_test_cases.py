import json

test_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_6_Summ\Test\test.json"
with open(test_path, "r", encoding="utf-8") as f:
    test_data = json.load(f)

print(f"Total test cases: {len(test_data)}")
for i in range(3):
    item = test_data[i]
    print(f"\n--- Test Case {i} ---")
    print(f"ID: {item['id']}")
    doc = item['document']
    words = doc.split()
    print(f"Doc word count: {len(words)}")
    print(f"Head (first 200 chars):\n{doc[:200]}...")
    print(f"Tail (last 200 chars):\n...{doc[-200:]}")

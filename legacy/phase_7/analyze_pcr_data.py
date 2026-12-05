import os
import json

data_dir = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR')

with open(os.path.join(data_dir, 'Dev/dev.json'), 'r', encoding='utf-8') as f:
    dev = json.load(f)

with open(os.path.join(data_dir, 'Dev/dev_candidates.json'), 'r', encoding='utf-8') as f:
    dev_cands = json.load(f)

print("Dev queries count:", len(dev))
print("Dev candidates count:", len(dev_cands))

first_qid = next(iter(dev))
print("\nFirst Dev query ID:", first_qid)
print("Keys in query:", list(dev[first_qid].keys()))
print("Relevant candidates:", dev[first_qid].get("relevant_candidates"))
print("Text preview (first 500 chars):")
print(dev[first_qid].get("text")[:500])

first_cid = next(iter(dev_cands))
print("\nFirst Candidate ID:", first_cid)
print("Keys in candidate:", list(dev_cands[first_cid].keys()))
print("Text preview (first 500 chars):")
print(dev_cands[first_cid].get("text")[:500])

# Check how many queries have relevant_candidates, and what is the distribution of number of relevant candidates
rel_counts = [len(q.get("relevant_candidates", [])) for q in dev.values()]
print(f"\nDev relevant candidates stats: Min={min(rel_counts)}, Max={max(rel_counts)}, Mean={sum(rel_counts)/len(rel_counts):.2f}, Total={sum(rel_counts)}")

# Let's inspect positive pairs!
# What connects a query to its relevant candidates?
print("\n--- POSITIVE PAIRS INSPECTION ---")
for i, (qid, qdata) in enumerate(dev.items()):
    if i >= 3: break
    rel = qdata.get("relevant_candidates", [])
    print(f"\nQuery {qid} has {len(rel)} relevant candidates: {rel}")
    qtext = qdata.get("text")
    print(f"Query {qid} len={len(qtext.split())} words")
    for cid in rel:
        if cid in dev_cands:
            ctext = dev_cands[cid].get("text")
            print(f"  Candidate {cid} len={len(ctext.split())} words")
            # Check overlap or title or citation
            # Are there citations, court names, act names, party names?
            print(f"  Query start: {qtext[:200]}...")
            print(f"  Candidate start: {ctext[:200]}...")
            break

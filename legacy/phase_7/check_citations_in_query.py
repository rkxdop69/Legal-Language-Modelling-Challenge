import os
import json
import re

data_dir = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR')

with open(os.path.join(data_dir, 'Dev/dev.json'), 'r', encoding='utf-8') as f:
    dev = json.load(f)

with open(os.path.join(data_dir, 'Dev/dev_candidates.json'), 'r', encoding='utf-8') as f:
    dev_cands = json.load(f)

print(f"Total dev queries: {len(dev)}, total candidates: {len(dev_cands)}")

# Let's inspect the first query and its relevant candidates in depth
qid = "0000012637"
qtext = " ".join(dev[qid]["text"]) if isinstance(dev[qid]["text"], list) else str(dev[qid]["text"])
rel = dev[qid]["relevant_candidates"]
print(f"Query {qid} has {len(rel)} relevant candidates: {rel}")

for cid in rel:
    if cid in dev_cands:
        ctext = " ".join(dev_cands[cid]["text"]) if isinstance(dev_cands[cid]["text"], list) else str(dev_cands[cid]["text"])
        print(f"\n--- Checking candidate {cid} in query {qid} ---")
        # Extract citations from candidate
        cits = re.findall(r'\b(?:19\d\d|20\d\d)\s+(?:AIR|SCR|SCC|SCALE)\b.*?(?=\.|\n|\;|\,|\))', ctext[:1000], re.IGNORECASE)
        print("Citations in candidate header:", cits)
        for cit in cits:
            cit_clean = cit.strip()
            if cit_clean.lower() in qtext.lower():
                print(f"  EXACT MATCH IN QUERY: '{cit_clean}'")
            else:
                # check parts
                parts = cit_clean.split()
                joined = " ".join(parts[:3])
                if len(parts) >= 3 and joined.lower() in qtext.lower():
                    print(f"  PARTIAL MATCH IN QUERY: '{joined}'")

# Now check across ALL dev queries:
total_rel = 0
found_any_cit = 0
found_any_headnote = 0

for qid, qdata in dev.items():
    qtext = " ".join(qdata["text"]) if isinstance(qdata["text"], list) else str(qdata["text"])
    qtext_lower = qtext.lower()
    for cid in qdata.get("relevant_candidates", []):
        if cid in dev_cands:
            total_rel += 1
            ctext = " ".join(dev_cands[cid]["text"]) if isinstance(dev_cands[cid]["text"], list) else str(dev_cands[cid]["text"])
            
            # Check citations
            cits = re.findall(r'\b(?:19\d\d|20\d\d)\s+(?:air|scr|scc)\s+(?:supl\.\s+)?(?:\(\d+\)\s+)?\d+\b', ctext[:1500].lower())
            if any(c in qtext_lower for c in cits):
                found_any_cit += 1

print(f"\nTotal positive pairs in dev: {total_rel}")
print(f"Pairs with direct citation match in query text: {found_any_cit} ({found_any_cit/total_rel*100:.2f}%)")

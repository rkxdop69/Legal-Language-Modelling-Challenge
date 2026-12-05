import os
import json
import re

data_dir = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR')

with open(os.path.join(data_dir, 'Dev/dev.json'), 'r', encoding='utf-8') as f:
    dev = json.load(f)

with open(os.path.join(data_dir, 'Dev/dev_candidates.json'), 'r', encoding='utf-8') as f:
    dev_cands = json.load(f)

print("--- EXAMINING POSITIVE QUERY-CANDIDATE PAIRS ---")
for qid in list(dev.keys())[:5]:
    qdata = dev[qid]
    qtext = " ".join(qdata["text"]) if isinstance(qdata["text"], list) else str(qdata["text"])
    rel = qdata.get("relevant_candidates", [])
    print(f"\n=======================================================")
    print(f"QUERY {qid} (Total words: {len(qtext.split())})")
    print(f"Relevant candidate IDs ({len(rel)}): {rel}")
    
    # Let's inspect citations and references in Query
    # Search for CITATION, ACT, PETITIONER, RESPONDENT, JUDGMENT
    print(f"Query Header (first 400 chars):")
    print(qtext[:400])
    
    for cid in rel[:3]:
        if cid in dev_cands:
            ctext = " ".join(dev_cands[cid]["text"]) if isinstance(dev_cands[cid]["text"], list) else str(dev_cands[cid]["text"])
            print(f"\n  --> CANDIDATE {cid} (Total words: {len(ctext.split())})")
            print(f"  Candidate Header (first 400 chars):")
            print(ctext[:400])
            
            # Check if candidate mentions query or query mentions candidate
            # Or do they share citations?
            # What is the overlap?
            q_words = set(re.findall(r'\b[a-zA-Z0-9_]{3,}\b', qtext.lower()))
            c_words = set(re.findall(r'\b[a-zA-Z0-9_]{3,}\b', ctext.lower()))
            jaccard = len(q_words & c_words) / len(q_words | c_words) if (q_words | c_words) else 0
            print(f"  Word Jaccard: {jaccard:.4f}, Shared vocabulary: {len(q_words & c_words)}")

            # Check if query citations appear in candidate, or candidate citations appear in query!
            # Look for 4-digit years, AIR, SCR, SC, SCC, etc.
            citations_in_c = re.findall(r'\b(?:19\d\d|20\d\d)\s+(?:AIR|SCR|SCC|SCALE)\b.*?(?=\.|\n|\;|\,)', ctext[:1000])
            print(f"  Citations in Candidate header: {citations_in_c}")

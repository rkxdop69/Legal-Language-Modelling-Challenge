import os
import json
import re

dev_file = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR/Dev/dev.json')
cand_file = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR/Dev/dev_candidates.json')

with open(dev_file) as f: dev = json.load(f)
with open(cand_file) as f: dev_c = json.load(f)

def join_text(sentences):
    if isinstance(sentences, list): return " ".join(sentences)
    return str(sentences)

def extract_statutory_provisions(text):
    # Match patterns like:
    # "Section 10", "Section 10(2)", "s. 10", "sec. 10", "Article 136", "Order 21", "Rule 89"
    # and Act names like "Income-tax Act", "Penal Code", "Companies Act", "Constitution"
    provisions = set()
    text_lower = text.lower()
    
    # 1. Sections / Articles / Orders / Rules
    sec_matches = re.findall(r'\b(?:section|sec\.|s\.|article|art\.|order|rule)\s*([0-9]{1,4}(?:\s*\([0-9a-z]+\))?)', text_lower)
    for s in sec_matches:
        s_clean = re.sub(r'\s+', '', s)
        provisions.add(f"sec_{s_clean}")
        
    # 2. Key Act names
    acts = [
        "income-tax act", "income tax act", "indian penal code", "penal code",
        "code of criminal procedure", "criminal procedure code", "code of civil procedure",
        "civil procedure code", "constitution of india", "companies act",
        "arbitration act", "sales tax act", "excise act", "customs act",
        "wealth tax act", "gift tax act", "evidence act", "contract act",
        "specific relief act", "transfer of property act", "limitation act",
        "negotiable instruments act", "industrial disputes act", "factories act"
    ]
    for act in acts:
        if act in text_lower:
            provisions.add(f"act_{act.replace(' ', '_')}")
            
    return provisions

qids = list(dev.keys())
cids = list(dev_c.keys())

q_provs = {q: extract_statutory_provisions(join_text(dev[q]['text'])) for q in qids}
c_provs = {c: extract_statutory_provisions(join_text(dev_c[c]['text'])) for c in cids}

print(f"Sample Query Provisions ({qids[0]}): {list(q_provs[qids[0]])[:10]}")

# Compute Jaccard / Overlap between Query and Gold vs Query and False Positives
tp_overlaps = []
fp_overlaps = []

for q in qids[:20]:
    gold = set(dev[q].get("relevant_candidates", []))
    qp = q_provs[q]
    if not qp: continue
    for c in gold:
        if c in c_provs:
            cp = c_provs[c]
            overlap = len(qp & cp) / len(qp | cp) if (qp | cp) else 0
            tp_overlaps.append(overlap)
    for c in list(cids)[:50]:
        if c not in gold:
            cp = c_provs[c]
            overlap = len(qp & cp) / len(qp | cp) if (qp | cp) else 0
            fp_overlaps.append(overlap)

import numpy as np
print(f"Average Statutory Jaccard for True Precedents: {np.mean(tp_overlaps):.4f}")
print(f"Average Statutory Jaccard for Random/False Cases: {np.mean(fp_overlaps):.4f}")

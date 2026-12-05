import os
import json
import re

dev_file = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR/Dev/dev.json')
cand_file = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR/Dev/dev_candidates.json')

with open(dev_file) as f: dev = json.load(f)
with open(cand_file) as f: dev_c = json.load(f)

qids = list(dev.keys())
cids = list(dev_c.keys())

def join_text(sentences):
    if isinstance(sentences, list):
        return " ".join(sentences)
    return str(sentences)

def extract_citations(text):
    # Match patterns like:
    # 1966 AIR 1053, 1966 SC 1053, 1966 SC1053, 1966 SCR (2) 944, 1984 SCR 347, 1990 AIR 933, 1992 SC 96
    text = text[:1500] # First 1500 chars (header)
    cits = set()
    # Normalize SC / AIR: e.g. 1966 SC 1053 or 1966 AIR 1053 -> (1966, 1053)
    matches = re.findall(r'\b(19\d\d|20\d\d)\s*(?:AIR|SC|SCR|SCC|SCALE)\s*(?:\([0-9]+\)\s*)?([0-9]+)\b', text, re.IGNORECASE)
    for year, page in matches:
        cits.add((year, page))
    return cits

def extract_citator_info(text):
    text = text[:2500]
    match = re.search(r'CITATOR INFO\s*:(.*?)(?:ACT:|HEADNOTE:|JUDGMENT:|\Z)', text, re.IGNORECASE | re.DOTALL)
    cits = set()
    if match:
        c_text = match.group(1)
        # Look for (year, page)
        matches = re.findall(r'\b(19\d\d|20\d\d)\s*(?:SC|AIR|SCR|SCC)\s*([0-9]+)\b', c_text, re.IGNORECASE)
        for year, page in matches:
            cits.add((year, page))
    return cits

print("Extracting query citations and citator infos...")
q_citations = {q: extract_citations(join_text(dev[q]['text'])) for q in qids}
q_citator = {q: extract_citator_info(join_text(dev[q]['text'])) for q in qids}

print("Extracting candidate citations and citator infos...")
c_citations = {c: extract_citations(join_text(dev_c[c]['text'])) for c in cids}
c_citator = {c: extract_citator_info(join_text(dev_c[c]['text'])) for c in cids}

# Check matches!
cit_matches_q_in_c = 0 # query citation appears in candidate's citator info
cit_matches_c_in_q = 0 # candidate citation appears in query's citator info
total_gold = 0

for q in qids:
    gold = set(dev[q].get("relevant_candidates", []))
    total_gold += len(gold)
    q_cits = q_citations[q]
    q_citinfo = q_citator[q]
    
    for c in gold:
        if c in dev_c:
            c_cits = c_citations[c]
            c_citinfo = c_citator[c]
            
            # Check if q's citation is in c's citator info
            if q_cits & c_citinfo:
                cit_matches_q_in_c += 1
            # Check if c's citation is in q's citator info
            if c_cits & q_citinfo:
                cit_matches_c_in_q += 1

print(f"Total gold pairs: {total_gold}")
print(f"Query citation in Candidate Citator Info: {cit_matches_q_in_c} ({cit_matches_q_in_c/total_gold*100:.1f}%)")
print(f"Candidate citation in Query Citator Info: {cit_matches_c_in_q} ({cit_matches_c_in_q/total_gold*100:.1f}%)")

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

def extract_all_citations(header_text):
    # Match CITATION: ... line
    match = re.search(r'CITATION:\s*(.*?)(?:CITATOR INFO|ACT:|HEADNOTE:|JUDGMENT:|\Z)', header_text[:2000], re.IGNORECASE | re.DOTALL)
    cits = set()
    if match:
        cit_str = match.group(1)
        # Find e.g. 1966 AIR 1053, 1966 SCR (2) 944, 1986 SCC (1) 264
        # Extract pairs of (year, number)
        # Also clean strings like "1966 AIR 1053"
        items = re.findall(r'\b(19\d\d|20\d\d)\s+(?:AIR|SCR|SCC|SCALE)\b.*?(?=\s+(?:19\d\d|20\d\d)|\n|\;|\Z)', cit_str)
        # Also find all (year, page)
        matches = re.findall(r'\b(19\d\d|20\d\d)\s*(?:AIR|SC|SCR|SCC|SCALE)?\s*(?:\([0-9]+\)\s*)?([0-9]{2,5})\b', cit_str, re.IGNORECASE)
        for y, p in matches:
            cits.add((y, p))
    return cits

def extract_citator_references(header_text):
    match = re.search(r'CITATOR INFO\s*:(.*?)(?:ACT:|HEADNOTE:|JUDGMENT:|\Z)', header_text[:2500], re.IGNORECASE | re.DOTALL)
    cits = set()
    if match:
        c_text = match.group(1)
        matches = re.findall(r'\b(19\d\d|20\d\d)\s*(?:AIR|SC|SCR|SCC)?\s*([0-9]{2,5})\b', c_text, re.IGNORECASE)
        for y, p in matches:
            cits.add((y, p))
    return cits

print("Extracting headers...")
q_texts = {q: join_text(dev[q]['text']) for q in qids}
c_texts = {c: join_text(dev_c[c]['text']) for c in cids}

q_cits = {q: extract_all_citations(q_texts[q]) for q in qids}
q_citators = {q: extract_citator_references(q_texts[q]) for q in qids}

c_cits = {c: extract_all_citations(c_texts[c]) for c in cids}
c_citators = {c: extract_citator_references(c_texts[c]) for c in cids}

total_gold = 0
match_q_in_c_citator = 0
match_c_in_q_body = 0
match_c_in_q_citator = 0
match_any = 0

for q in qids:
    gold = set(dev[q].get("relevant_candidates", []))
    total_gold += len(gold)
    q_body_lower = q_texts[q].lower()
    
    for c in gold:
        if c in dev_c:
            hit = False
            # 1. Query citation in candidate's citator info
            if q_cits[q] & c_citators[c]:
                match_q_in_c_citator += 1
                hit = True
            # 2. Candidate citation in query's citator info
            if c_cits[c] & q_citators[q]:
                match_c_in_q_citator += 1
                hit = True
            # 3. Candidate citation in query's body
            # Check if any (year, page) of candidate appears in query body
            for y, p in c_cits[c]:
                if y in q_body_lower and p in q_body_lower:
                    # Check co-occurrence within 40 chars
                    pattern = rf'\b{y}\b.{{0,30}}\b{p}\b|\b{p}\b.{{0,30}}\b{y}\b'
                    if re.search(pattern, q_body_lower):
                        match_c_in_q_body += 1
                        hit = True
                        break
            if hit:
                match_any += 1

print(f"Total gold pairs: {total_gold}")
print(f"Query citation in Candidate Citator Info: {match_q_in_c_citator}")
print(f"Candidate citation in Query Citator Info: {match_c_in_q_citator}")
print(f"Candidate citation in Query Body text: {match_c_in_q_body}")
print(f"ANY citation match: {match_any} ({match_any/total_gold*100:.1f}%)")

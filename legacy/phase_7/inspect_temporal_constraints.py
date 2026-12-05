import os
import json
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

dev_file = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR/Dev/dev.json')
cand_file = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR/Dev/dev_candidates.json')

with open(dev_file) as f: dev = json.load(f)
with open(cand_file) as f: dev_c = json.load(f)

qids = list(dev.keys())
cids = list(dev_c.keys())

def join_text(sentences):
    if isinstance(sentences, list): return " ".join(sentences)
    return str(sentences)

q_texts = [join_text(dev[q]['text']) for q in qids]
c_texts = [join_text(dev_c[c]['text']) for c in cids]

vec_full = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2)
c_mat_full = vec_full.fit_transform(c_texts)
q_mat_full = vec_full.transform(q_texts)
sims_full = cosine_similarity(q_mat_full, c_mat_full)

for i, qid in enumerate(qids):
    if qid in cids:
        sims_full[i, cids.index(qid)] = -1e9

# Find differences between Near TPs (ranks 7-14) and FPs (ranks 0-6)
# Check:
# 1. Date of judgment (Prior case retrieval means candidate date MUST BE <= Query date!)
# 2. Bench / Judges overlap
# 3. Specific legal phrases (e.g. "Civil Appeal No.", "Section ... of the ... Act")

def extract_date(text):
    m = re.search(r'DATE OF JUDGMENT\s*:?\s*(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})', text[:1000], re.IGNORECASE)
    if m:
        d, mon, y = m.group(1), m.group(2), m.group(3)
        if len(y) == 2:
            y = "19" + y if int(y) > 30 else "20" + y
        return int(y)
    m = re.search(r'\b(19\d\d|20\d\d)\b', text[:800])
    return int(m.group(1)) if m else None

def extract_bench(text):
    m = re.search(r'BENCH\s*:(.*?)(?:CITATION:|CITATOR INFO:|ACT:|HEADNOTE:|JUDGMENT:|\Z)', text[:1500], re.IGNORECASE | re.DOTALL)
    if m:
        # extract words with length >= 4
        return set(re.findall(r'\b[A-Z]{3,}\b', m.group(1)))
    return set()

q_dates = [extract_date(t) for t in q_texts]
c_dates = [extract_date(t) for t in c_texts]

q_benches = [extract_bench(t) for t in q_texts]
c_benches = [extract_bench(t) for t in c_texts]

date_anachronisms = 0
total_evaluated_cands = 0
near_tp_dates = []
fp_dates = []

for i, qid in enumerate(qids):
    gold = set(dev[qid].get("relevant_candidates", []))
    ranked_indices = np.argsort(sims_full[i])[::-1]
    q_date = q_dates[i]
    
    for r in range(7):
        cid = cids[ranked_indices[r]]
        c_date = c_dates[ranked_indices[r]]
        if cid not in gold:
            fp_dates.append((q_date, c_date))
            if q_date and c_date and c_date > q_date:
                date_anachronisms += 1
                
    for r in range(7, 15):
        cid = cids[ranked_indices[r]]
        c_date = c_dates[ranked_indices[r]]
        if cid in gold:
            near_tp_dates.append((q_date, c_date))

print(f"Total FPs in top 7: {len(fp_dates)}")
print(f"FPs where Candidate Date > Query Date (Future cases that CANNOT be cited as prior precedents!): {date_anachronisms}")
print(f"Percentage of FPs that are future cases: {date_anachronisms / len(fp_dates) * 100:.2f}%")

gold_future_cases = 0
for q_d, c_d in near_tp_dates:
    if q_d and c_d and c_d > q_d:
        gold_future_cases += 1
print(f"Near TPs where Candidate Date > Query Date: {gold_future_cases} / {len(near_tp_dates)}")

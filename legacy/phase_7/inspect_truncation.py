import os
import json
import re

data_dir = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR')

with open(os.path.join(data_dir, 'Dev/dev.json'), 'r', encoding='utf-8') as f:
    dev = json.load(f)

with open(os.path.join(data_dir, 'Dev/dev_candidates.json'), 'r', encoding='utf-8') as f:
    dev_cands = json.load(f)

print(f"Dev queries: {len(dev)}")
print(f"Dev candidates: {len(dev_cands)}")

# Let's inspect query text in dev.json.
# What are the sentences in dev[qid]["text"]?
qid = list(dev.keys())[0]
q_sentences = dev[qid]["text"]
print(f"Query {qid} has {len(q_sentences)} sentences.")
for i, s in enumerate(q_sentences[:10]):
    print(f"  Sentence {i}: {s[:100]}...")

rel = dev[qid]["relevant_candidates"]
print(f"\nRelevant candidates for {qid}: {rel}")

# Let's test standard BM25 on DEV!
# Why did TF-IDF give 0.1534 when we ran our simple script?
# Let's see how TF-IDF was configured in our previous script:
# In scratch/build_phase7_master_pipeline.py:
# vectorizer = TfidfVectorizer(max_features=25000, ngram_range=(1,2), sublinear_tf=True)
# But wait! What was fed into TfidfVectorizer?
# In scratch/build_phase7_master_pipeline.py:
# dev_q_texts = [clean_doc(dev_queries[qid]["text"]) for qid in dev_qids]
# dev_c_texts = [clean_doc(dev_cands[cid]["text"]) for cid in dev_cand_ids]
# AND WHAT DID clean_doc DO?!
# clean_doc(text, max_words=160)!
# It truncated the ENTIRE document of 5,000 words to ONLY 160 WORDS!

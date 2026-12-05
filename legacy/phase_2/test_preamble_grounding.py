import os, sys, json, re
from collections import defaultdict

base_hf = r'C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\89edba6a44d6bb9593fd13b6895b5cd3b06eb82e\Phase_2_LNER\Train'
f2_text = os.path.join(base_hf, 'fold2-text.json')
f2_gold = os.path.join(base_hf, 'fold2-gold.json')

with open(f2_text, "r", encoding="utf-8") as f:
    docs = json.load(f)
with open(f2_gold, "r", encoding="utf-8") as f:
    gold = json.load(f)

# Inspect how accurately we can parse preambles in Fold 2
print(f"Total Fold 2 documents: {len(docs)}")

LEGAL_STOPWORDS = {
    'appellant', 'appellants', 'respondent', 'respondents', 'petitioner', 'petitioners',
    'accused', 'plaintiff', 'plaintiffs', 'defendant', 'defendants', 'learned', 'counsel',
    'advocate', 'advocates', 'court', 'state', 'union', 'india', 'bench', 'high court',
    'supreme court', 'order', 'appeal', 'appeals', 'judgment', 'judgments', 'section', 'act',
    'rule', 'rules', 'article', 'articles', 'notice', 'case', 'cases', 'police', 'prosecution',
    'trial', 'tribunal', 'registry', 'authorities', 'authority', 'government', 'dept',
    'department', 'versus', 'para', 'paragraph', 'dated', 'civil', 'criminal', 'writ',
    'hon', 'ble', 'honble', 'justice', 'justices', 'mr', 'mrs', 'ms', 'dr', 'shri', 'smt',
    'ors', 'anr', 'others', 'another', 'etc'
}

def clean_party_name(s: str) -> str:
    s = re.sub(r'[\(\[\{].*?[\)\]\}]', ' ', s) # remove parentheticals
    s = re.sub(r'\b(?:Appellant\(s\)|Appellants?|Petitioner\(s\)|Petitioners?|Respondent\(s\)|Respondents?|Defendant\(s\)|Defendants?)\b', ' ', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(?:Through|its|Manager|Secretary|General|Dead|L\.?R\.?s?|O\.?S\.?|Anr\.?|Ors\.?|Others|Another)\b', ' ', s, flags=re.IGNORECASE)
    s = re.sub(r'[^\w\s\.\&\-]', ' ', s)
    s = ' '.join(s.split())
    return s.strip()

preamble_entities = {}
for did, text in docs.items():
    preamble = text[:2000]
    
    # Check Versus
    m_vs = re.search(r'\b(?:VERSUS|Versus|versus|V/S|vs\.?|v\.?)\b', preamble)
    if m_vs:
        before_vs = preamble[:m_vs.start()]
        after_vs = preamble[m_vs.end():]
        
        # Look for appellant indicators before versus
        # E.g. "... Appellants" or "... Petitioners"
        # Or look for last capital block
        app_candidates = []
        resp_candidates = []
        
        # After versus, find boundary like "JUDGMENT" or "ORDER" or "... Respondent"
        m_resp_end = re.search(r'\b(?:JUDGMENT|ORDER|Respondent\(s\)|Respondents?)\b', after_vs, flags=re.IGNORECASE)
        resp_block = after_vs[:m_resp_end.start()] if m_resp_end else after_vs[:250]
        
        # Clean candidates
        clean_resp = clean_party_name(resp_block)
        if len(clean_resp) >= 4 and clean_resp.lower() not in LEGAL_STOPWORDS:
            resp_candidates.append(clean_resp)
            
        print(f"Doc {did}:")
        print(f"  Raw before VS (last 100): {repr(before_vs[-100:].replace(chr(10), ' '))}")
        print(f"  Resp Candidate: {repr(clean_resp)}")

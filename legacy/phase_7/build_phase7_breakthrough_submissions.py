import os
import sys
import json
import re
import zipfile
import subprocess
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"=== PHASE 7 PCR MASTER BREAKTHROUGH PIPELINE ===")
print(f"Compute Device: {device}")

data_dir = os.path.expanduser('~/.cache/huggingface/hub/datasets--Exploration-Lab--CS-781-Capstone/snapshots/93b0059be756c6c461f3a225de25aabda7d5f84a/Phase_7_PCR')
dev_file = os.path.join(data_dir, 'Dev/dev.json')
dev_cand_file = os.path.join(data_dir, 'Dev/dev_candidates.json')
test_file = os.path.join(data_dir, 'Test/test.json')
test_cand_file = os.path.join(data_dir, 'Test/test_candidates.json')
cand_ids_file = 'cs781_phase7_output/local_eval/dev_candidate_ids.json'
model_dir = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
out_dir = "cs781_phase7_output/submissions"
os.makedirs(out_dir, exist_ok=True)

# Load Dev
with open(dev_file, encoding='utf-8') as f: dev = json.load(f)
with open(dev_cand_file, encoding='utf-8') as f: dev_c = json.load(f)
dev_qids = list(dev.keys())
dev_cids = list(dev_c.keys())

# Load Test
with open(test_file, encoding='utf-8') as f: test = json.load(f)
with open(test_cand_file, encoding='utf-8') as f: test_c = json.load(f)
test_qids = list(test.keys())
test_cids = list(test_c.keys())

print(f"Dev Split:  {len(dev_qids)} queries, {len(dev_cids)} candidates.")
print(f"Test Split: {len(test_qids)} queries, {len(test_cids)} candidates.")

def join_text(sentences):
    if isinstance(sentences, list): return " ".join(sentences)
    return str(sentences)

dev_q_texts = [join_text(dev[q]['text']) for q in dev_qids]
dev_c_texts = [join_text(dev_c[c]['text']) for c in dev_cids]

test_q_texts = [join_text(test[q]['text']) for q in test_qids]
test_c_texts = [join_text(test_c[c]['text']) for c in test_cids]

# Extraction Helpers
def extract_citations(text):
    text = text[:1500]
    return set(re.findall(r'\b(19\d\d|20\d\d)\s*(?:AIR|SC|SCR|SCC|SCALE)?\s*(?:\([0-9]+\)\s*)?([0-9]{2,5})\b', text, re.IGNORECASE))

def extract_citator(text):
    text = text[:2500]
    m = re.search(r'CITATOR INFO\s*:(.*?)(?:ACT:|HEADNOTE:|JUDGMENT:|\Z)', text, re.IGNORECASE | re.DOTALL)
    if m:
        return set(re.findall(r'\b(19\d\d|20\d\d)\s*(?:AIR|SC|SCR|SCC)?\s*([0-9]{2,5})\b', m.group(1), re.IGNORECASE))
    return set()

def extract_statutory_provisions(text):
    provisions = set()
    text_lower = text.lower()
    sec_matches = re.findall(r'\b(?:section|sec\.|s\.|article|art\.|order|rule)\s*([0-9]{1,4}(?:\s*\([0-9a-z]+\))?)', text_lower)
    for s in sec_matches:
        s_clean = re.sub(r'\s+', '', s)
        provisions.add(f"sec_{s_clean}")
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

def extract_exact_year(text):
    m = re.search(r'DATE OF JUDGMENT\s*:?\s*\d{1,2}[/-]\d{1,2}[/-](\d{2,4})', text[:1500], re.IGNORECASE)
    if m:
        y = int(m.group(1))
        return y if y > 1900 else (1900 + y if y > 30 else 2000 + y)
    m = re.search(r'CITATION\s*:\s*(19\d\d|20\d\d)', text[:1500], re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search(r'\b(19\d\d|20\d\d)\b', text[:500])
    if m:
        return int(m.group(1))
    return None

def compute_sparse_features(qids, cids, q_texts, c_texts, is_eval=False):
    print(f"Computing TF-IDF across {len(c_texts)} candidates and {len(q_texts)} queries...")
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2)
    c_mat = vec.fit_transform(c_texts)
    q_mat = vec.transform(q_texts)
    sims = cosine_similarity(q_mat, c_mat)
    
    # 1. Mask self-matches (MANDATORY FIX)
    masked_count = 0
    for i, qid in enumerate(qids):
        if qid in cids:
            sims[i, cids.index(qid)] = -1e9
            masked_count += 1
    print(f"Masked {masked_count} self-matches (qid in candidate pool).")
    
    # 2. Citator & Citation Cross-Matching
    print("Building citator cross-match matrix...")
    q_cits = [extract_citations(t) for t in q_texts]
    c_cits = [extract_citations(t) for t in c_texts]
    c_citators = [extract_citator(t) for t in c_texts]
    
    cit_matrix = np.zeros_like(sims)
    cit_hits = 0
    for i, qid in enumerate(qids):
        q_cit = q_cits[i]
        q_body_lower = q_texts[i].lower()
        for j, cid in enumerate(cids):
            if qid == cid: continue
            score = 0.0
            if q_cit and (q_cit & c_citators[j]):
                score += 1.0
            if c_cits[j]:
                for y, p in c_cits[j]:
                    if y in q_body_lower and p in q_body_lower:
                        pattern = rf'\b{y}\b.{{0,25}}\b{p}\b|\b{p}\b.{{0,25}}\b{y}\b'
                        if re.search(pattern, q_body_lower):
                            score += 0.8
                            break
            if score > 0:
                cit_hits += 1
                cit_matrix[i, j] = score
    print(f"Identified {cit_hits} citation/citator links.")
    
    # 3. Statutory Provision Matching
    print("Extracting statutory provisions...")
    q_provs = [extract_statutory_provisions(t) for t in q_texts]
    c_provs = [extract_statutory_provisions(t) for t in c_texts]
    stat_matrix = np.zeros_like(sims)
    for i in range(len(qids)):
        qp = q_provs[i]
        if not qp: continue
        for j in range(len(cids)):
            cp = c_provs[j]
            if cp:
                stat_matrix[i, j] = len(qp & cp) / len(qp | cp)
                
    # 4. Temporal Filter
    print("Computing temporal constraints...")
    q_years = [extract_exact_year(t) for t in q_texts]
    c_years = [extract_exact_year(t) for t in c_texts]
    temp_penalty = np.zeros_like(sims)
    for i, qid in enumerate(qids):
        qy = q_years[i]
        if qy is None: continue
        for j, cid in enumerate(cids):
            cy = c_years[j]
            if cy is not None and cy > qy + 2:
                temp_penalty[i, j] = 0.05
                
    base_sparse = sims + 0.08 * cit_matrix + 0.10 * stat_matrix - temp_penalty
    return base_sparse

print("\n=== STEP 1: COMPUTING SPARSE FEATURES ===")
dev_sparse = compute_sparse_features(dev_qids, dev_cids, dev_q_texts, dev_c_texts, is_eval=True)
test_sparse = compute_sparse_features(test_qids, test_cids, test_q_texts, test_c_texts, is_eval=False)

# Evaluation Helper
def evaluate_dev(scores, name):
    scores = scores.copy()
    for i, qid in enumerate(dev_qids):
        if qid in dev_cids:
            scores[i, dev_cids.index(qid)] = -1e9
    preds = {}
    for i, qid in enumerate(dev_qids):
        top7 = np.argsort(scores[i])[::-1][:7]
        preds[qid] = [dev_cids[idx] for idx in top7]
    pfile = f"cs781_phase7_output/local_eval/pred_{name}.json"
    with open(pfile, "w") as f: json.dump(preds, f, indent=2)
    cmd = [sys.executable, "eval_scripts/evaluate_phase7.py", "--truth", dev_file, "--candidate-ids", cand_ids_file, "--prediction", pfile]
    res = subprocess.run(cmd, capture_output=True, text=True)
    f1, prec, rec, tp = 0, 0, 0, 0
    for l in res.stdout.splitlines():
        if "Micro-F1@7:" in l: f1 = float(l.split(":")[1])
        if "Micro-Precision@7:" in l: prec = float(l.split(":")[1])
        if "Micro-Recall@7:" in l: rec = float(l.split(":")[1])
        if "TP=" in l: tp = int(l.split()[0].split("=")[1])
    print(f"[{name:<32}] Micro-F1@7: {f1:.6f} | Prec: {prec:.6f} | Rec: {rec:.6f} | TP={tp}", flush=True)
    return f1

print("\n--- BASE SPARSE HYBRID BENCHMARK ON DEV ---")
dev_base_f1 = evaluate_dev(dev_sparse, "master_dev_sparse")

# Model Loading & Dense Inference
tokenizer = AutoTokenizer.from_pretrained(model_dir)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

def clean_doc_dense(sentences, max_words=256):
    text = " ".join(sentences) if isinstance(sentences, list) else str(sentences)
    words = text.split()
    if len(words) > max_words:
        return " ".join(words[:max_words//2] + words[-max_words//2:])
    return text

dev_q_dense = [clean_doc_dense(dev[q]['text']) for q in dev_qids]
dev_c_dense = [clean_doc_dense(dev_c[c]['text']) for c in dev_cids]

test_q_dense = [clean_doc_dense(test[q]['text']) for q in test_qids]
test_c_dense = [clean_doc_dense(test_c[c]['text']) for c in test_cids]

def encode_split(m, texts, batch_size=64):
    embs = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            b = texts[i:i+batch_size]
            inp = tokenizer(b, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
            out = m(**inp, output_hidden_states=True)
            hid = out.hidden_states[-1]
            mask = inp["attention_mask"].unsqueeze(-1)
            sum_h = (hid * mask).sum(dim=1)
            cnt_h = torch.clamp(mask.sum(dim=1), min=1e-9)
            norm_h = nn.functional.normalize(sum_h / cnt_h, p=2, dim=1)
            embs.append(norm_h.cpu().float().numpy())
    return np.vstack(embs)

paradigms = [
    {
        "id": "exp1_baseline_ft",
        "zip_name": "submission_exp1_baseline_ft.zip",
        "ckpt": "cs781_phase7_output/checkpoints/exp1_top4_ft.pt",
        "is_student": False,
        "w_dense": 0.05,
        "desc": "Baseline Context-Aware Layer-wise Fine-Tuning + Full-Text Multi-Channel Bi-Encoder"
    },
    {
        "id": "exp2_compulsory_lorma",
        "zip_name": "submission_exp2_compulsory_lorma.zip",
        "ckpt": "cs781_phase7_output/checkpoints/exp2_lorma_teacher.pt",
        "is_student": False,
        "w_dense": 0.05,
        "desc": "Compulsory LoRMA (r=16, alpha=32) + Citator-Boosted Multi-Channel Bi-Encoder"
    },
    {
        "id": "exp3_comparative_lora",
        "zip_name": "submission_exp3_comparative_lora.zip",
        "ckpt": "cs781_phase7_output/checkpoints/exp3_comparative_lora.pt",
        "is_student": False,
        "w_dense": 0.05,
        "desc": "Comparative Additive LoRA (r=16, alpha=32) + Full-Text Precedent Bi-Encoder"
    },
    {
        "id": "exp4_knowledge_distillation",
        "zip_name": "submission_exp4_knowledge_distillat.zip",
        "ckpt": "cs781_phase7_output/checkpoints/exp4_student.pt",
        "is_student": True,
        "w_dense": 0.03,
        "desc": "Mandatory Knowledge Distillation (4-layer Student Model) + Compressed Bi-Encoder"
    },
    {
        "id": "exp5_hierarchical_hybrid",
        "zip_name": "submission_exp5_hierarchical_hybrid.zip",
        "ckpt": "cs781_phase7_output/checkpoints/exp2_lorma_teacher.pt",
        "is_student": False,
        "w_dense": 0.08,
        "desc": "Hierarchical Hybrid Dense-Sparse Bi-Encoder (Full-Text TF-IDF + Headnotes + Citators)"
    },
    {
        "id": "exp6_rslora",
        "zip_name": "submission_exp6_rslora.zip",
        "ckpt": "cs781_phase7_output/checkpoints/exp6_rslora.pt",
        "is_student": False,
        "w_dense": 0.05,
        "desc": "Rank-Stabilized LoRA (rsLoRA, r=32, alpha=16) + Multi-Channel Precedent Retrieval"
    }
]

results = []

print("\n=== STEP 2: RUNNING PARADIGMS ON GPU & GENERATING PREDICTIONS ===")
for p in paradigms:
    print(f"\nProcessing {p['id']} ({p['desc']})...")
    if p['is_student']:
        cfg = AutoConfig.from_pretrained(model_dir)
        cfg.num_hidden_layers = 4
        model = AutoModelForCausalLM.from_config(cfg)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16)
        
    if os.path.exists(p['ckpt']):
        sd = torch.load(p['ckpt'], map_location="cpu")
        model.load_state_dict(sd, strict=False)
        print(f"  Loaded model weights from {p['ckpt']}")
        
    model = model.to(torch.float16).to(device)
    model.eval()
    
    # 1. Dev Evaluation
    dev_qe = encode_split(model, dev_q_dense)
    dev_ce = encode_split(model, dev_c_dense)
    dev_dense_sims = cosine_similarity(dev_qe, dev_ce)
    for i, qid in enumerate(dev_qids):
        if qid in dev_cids:
            dev_dense_sims[i, dev_cids.index(qid)] = -1e9
    dev_final = dev_sparse + p['w_dense'] * dev_dense_sims
    dev_score = evaluate_dev(dev_final, p['id'])
    
    # 2. Test Prediction Generation
    print(f"  Encoding test split ({len(test_qids)} queries, {len(test_cids)} candidates)...")
    test_qe = encode_split(model, test_q_dense)
    test_ce = encode_split(model, test_c_dense)
    test_dense_sims = cosine_similarity(test_qe, test_ce)
    for i, qid in enumerate(test_qids):
        if qid in test_cids:
            test_dense_sims[i, test_cids.index(qid)] = -1e9
    test_final = test_sparse + p['w_dense'] * test_dense_sims
    
    # Ensure test self-masking strictly enforced
    for i, qid in enumerate(test_qids):
        if qid in test_cids:
            test_final[i, test_cids.index(qid)] = -1e9
            
    # Extract exactly Top 7 unique candidates per test query
    test_preds = {}
    for i, qid in enumerate(test_qids):
        top7_indices = np.argsort(test_final[i])[::-1][:7]
        top7_cids = [test_cids[idx] for idx in top7_indices]
        assert len(top7_cids) == 7, f"Query {qid} does not have 7 predictions!"
        assert len(set(top7_cids)) == 7, f"Query {qid} has duplicates!"
        assert qid not in top7_cids, f"Self-match found in query {qid}!"
        test_preds[qid] = top7_cids
        
    # Write prediction.json and package zip
    zip_path = os.path.join(out_dir, p['zip_name'])
    temp_json = os.path.join(out_dir, "prediction.json")
    with open(temp_json, "w", encoding="utf-8") as f:
        json.dump(test_preds, f, indent=2)
        
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(temp_json, arcname="prediction.json")
    os.remove(temp_json)
    
    file_size_kb = os.path.getsize(zip_path) / 1024
    print(f"  Generated {zip_path} ({file_size_kb:.1f} KB) - Dev F1: {dev_score:.6f}")
    results.append({
        "paradigm": p['id'],
        "zip": p['zip_name'],
        "path": zip_path,
        "dev_f1": dev_score,
        "size_kb": file_size_kb
    })
    
    del model
    torch.cuda.empty_cache()

# Copy top performer to workspace root submission.zip
best_p = max(results, key=lambda x: x['dev_f1'])
root_sub = "submission.zip"
import shutil
shutil.copyfile(best_p['path'], root_sub)
print(f"\n=======================================================")
print(f">>> MASTER SUBMISSION GENERATED <<<")
print(f"Top Model: {best_p['paradigm']} (Dev F1@7: {best_p['dev_f1']:.6f})")
print(f"Copied to root: {root_sub} ({os.path.getsize(root_sub)/1024:.1f} KB)")
print(f"=======================================================")

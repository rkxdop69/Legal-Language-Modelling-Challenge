import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

base_dir = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_7_PCR"
model_dir = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"

dev_file = os.path.join(base_dir, "Dev", "dev.json")
dev_cand_file = os.path.join(base_dir, "Dev", "dev_candidates.json")

with open(dev_file, "r", encoding="utf-8") as f: dev_queries = json.load(f)
with open(dev_cand_file, "r", encoding="utf-8") as f: dev_cands = json.load(f)

tokenizer = AutoTokenizer.from_pretrained(model_dir)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32, output_hidden_states=True)
model.eval()

def clean_doc(sentences, max_words=300):
    text = " ".join(sentences) if isinstance(sentences, list) else str(sentences)
    words = text.split()
    if len(words) > max_words:
        # Head + Tail
        return " ".join(words[:max_words//2] + words[-max_words//2:])
    return text

cand_ids = list(dev_cands.keys())
query_ids = list(dev_queries.keys())

print(f"Loaded {len(query_ids)} queries, {len(cand_ids)} candidates.")

def encode_texts(texts, batch_size=32):
    all_embs = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
            out = model(**inputs)
            # Last hidden state: out.hidden_states[-1]
            hidden = out.hidden_states[-1] # shape (B, S, D)
            mask = inputs["attention_mask"].unsqueeze(-1) # (B, S, 1)
            # Masked mean pooling
            sum_h = torch.sum(hidden * mask, dim=1)
            count_h = torch.clamp(mask.sum(dim=1), min=1e-9)
            mean_h = sum_h / count_h
            # L2 normalize
            norm_h = nn.functional.normalize(mean_h, p=2, dim=1)
            all_embs.append(norm_h.cpu().numpy())
    return np.vstack(all_embs)

print("Encoding queries...")
q_texts = [clean_doc(dev_queries[qid]["text"]) for qid in query_ids]
q_embs = encode_texts(q_texts, batch_size=32)

print("Encoding candidates...")
c_texts = [clean_doc(dev_cands[cid]["text"]) for cid in cand_ids]
c_embs = encode_texts(c_texts, batch_size=32)

sims = cosine_similarity(q_embs, c_embs)

K = 7
tp = fp = fn = 0
for i, qid in enumerate(query_ids):
    gold = set(dev_queries[qid]["relevant_candidates"])
    top7_idx = np.argsort(sims[i])[::-1][:K]
    top7_cids = [cand_ids[idx] for idx in top7_idx]
    p_set = set(top7_cids)
    tp += len(gold & p_set)
    fp += len(p_set - gold)
    fn += len(gold - p_set)

prec = tp / (tp + fp) if (tp + fp) else 0.0
rec = tp / (tp + fn) if (tp + fn) else 0.0
f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

print(f"Zero-shot Pretrained Legal LLaMA Dense Bi-Encoder on Dev (118 queries):")
print(f"  Micro-F1@7:        {f1:.6f}")
print(f"  Micro-Precision@7: {prec:.6f}")
print(f"  Micro-Recall@7:    {rec:.6f}")
print(f"  TP={tp}, FP={fp}, FN={fn}")

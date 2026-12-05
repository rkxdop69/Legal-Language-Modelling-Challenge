import os
import json
import torch
from transformers import AutoTokenizer

tokenizer_path = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

dev_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\dev.json"
with open(dev_path, "r", encoding="utf-8") as f:
    dev_data = json.load(f)[:5]

def extract_head_tail(text, head_chars=2500, tail_chars=4000):
    clean = " ".join(text.split())
    if len(clean) <= head_chars + tail_chars:
        return clean
    return clean[:head_chars] + " \n\n " + clean[-tail_chars:]

def extract_hierarchical_chunks(text, num_chunks=4, chunk_chars=2500):
    clean = " ".join(text.split())
    L = len(clean)
    if L <= chunk_chars * num_chunks:
        step = max(1, L // num_chunks)
        chunks = [clean[i * step : (i + 1) * step] for i in range(num_chunks)]
    else:
        # 4 distinct semantic windows: Preamble, Early Facts, Legal Deliberations, Operative Ratio
        offsets = [
            0,
            int(L * 0.25),
            int(L * 0.65),
            max(0, L - chunk_chars)
        ]
        chunks = [clean[off : off + chunk_chars] for off in offsets]
    return chunks

print("Testing Head-Tail extraction:")
for i, d in enumerate(dev_data):
    ht = extract_head_tail(d["text"])
    enc = tokenizer(ht, max_length=512, truncation=True, padding="max_length", return_tensors="pt")
    print(f"Doc {d['id']}: orig_len={len(d['text'])} chars, ht_len={len(ht)} chars, tokens={enc['input_ids'].shape}")

print("\nTesting Hierarchical Chunks extraction:")
for i, d in enumerate(dev_data):
    chunks = extract_hierarchical_chunks(d["text"])
    enc = tokenizer(chunks, max_length=512, truncation=True, padding="max_length", return_tensors="pt")
    print(f"Doc {d['id']}: 4 chunks tokenized shape = {enc['input_ids'].shape}")

import os
import json
import time
import torch
import torch.nn as nn
from transformers import AutoTokenizer, LlamaModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

tokenizer_path = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

dev_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_5_LSI\Train\dev.json"
t0 = time.time()
with open(dev_path, "r", encoding="utf-8") as f:
    dev_data = json.load(f)
print(f"Loaded {len(dev_data)} dev records in {time.time() - t0:.2f}s")

# Test tokenization on 1000 items
t0 = time.time()
sample_texts = [x["text"][:3000] for x in dev_data[:1000]]
enc = tokenizer(sample_texts, max_length=512, truncation=True, padding="max_length", return_tensors="pt")
print(f"Tokenized 1000 items in {time.time() - t0:.2f}s. Input shape: {enc['input_ids'].shape}")

# Test forward pass with base LLaMA model
print("Loading base LLaMA model...")
llama = LlamaModel.from_pretrained(tokenizer_path, torch_dtype=torch.bfloat16).to(device)
print("Base model loaded. Parameters:", sum(p.numel() for p in llama.parameters()))

# Quick test batch
batch_ids = enc["input_ids"][:8].to(device)
batch_mask = enc["attention_mask"][:8].to(device)

def create_mask(mask_2d, dtype):
    mask_4d = mask_2d[:, None, None, :].to(dtype=dtype)
    return (1.0 - mask_4d) * torch.finfo(dtype).min

m4d = create_mask(batch_mask, torch.bfloat16)
with torch.no_grad():
    out = llama(input_ids=batch_ids, attention_mask=m4d)
print("Output hidden state shape:", out.last_hidden_state.shape)
print("Allocated GPU memory: {:.2f} GB".format(torch.cuda.memory_allocated() / (1024**3)))

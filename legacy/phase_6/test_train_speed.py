import os
import sys
import json
import time
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM

model_dir = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_6_Summ\Train\train.json"
with open(train_path, "r", encoding="utf-8") as f:
    train_data = json.load(f)[:20]

print("Preparing 20 training examples...")
train_batches = []
for x in train_data:
    words = x["document"].split()
    swords = x["summary"].split()
    prompt = f"Legal Case Document:\n{' '.join(words[:180])}\n\nExecutive Legal Summary:\n"
    target = f"{' '.join(swords[:80])}{tokenizer.eos_token}"
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    t_ids = tokenizer.encode(target, add_special_tokens=False)
    inp = p_ids + t_ids
    lbl = [-100]*len(p_ids) + t_ids
    train_batches.append((torch.tensor([inp], dtype=torch.long), torch.tensor([lbl], dtype=torch.long)))

print("Testing 10 optimization steps on CPU...")
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)

# Top-4 layers trainable
for name, p in model.named_parameters():
    if any(f"layers.{i}." in name for i in range(8)):
        p.requires_grad = False

optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

t0 = time.time()
for step in range(10):
    inp, lbl = train_batches[step % len(train_batches)]
    optimizer.zero_grad()
    out = model(input_ids=inp, labels=lbl)
    loss = out.loss
    loss.backward()
    optimizer.step()
    print(f"Step {step+1}/10 | Loss: {loss.item():.4f}")

elapsed = time.time() - t0
print(f"10 steps completed in {elapsed:.2f}s ({elapsed/10:.2f}s per step)")

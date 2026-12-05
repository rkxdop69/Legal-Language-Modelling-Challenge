import os
import json
import time
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM

model_dir = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load 10 training samples
train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_6_Summ\Train\train.json"
with open(train_path, "r", encoding="utf-8") as f:
    train_data = json.load(f)[:10]

print(f"Loaded {len(train_data)} train samples for test.")

# Format prompt
def format_item(item, max_doc_words=250, max_summ_words=100):
    doc_words = item["document"].split()
    summ_words = item["summary"].split()
    doc_text = " ".join(doc_words[:max_doc_words])
    summ_text = " ".join(summ_words[:max_summ_words])
    prompt = f"Legal Case Document:\n{doc_text}\n\nExecutive Legal Summary:\n"
    target = f"{summ_text}{tokenizer.eos_token}"
    return prompt, target

prompt, target = format_item(train_data[0])
print("Sample Prompt length (chars):", len(prompt))
print("Sample Target length (chars):", len(target))

prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
target_ids = tokenizer.encode(target, add_special_tokens=False)
input_ids = prompt_ids + target_ids
labels = [-100] * len(prompt_ids) + target_ids

print("Prompt tokens:", len(prompt_ids))
print("Target tokens:", len(target_ids))
print("Total sequence tokens:", len(input_ids))

# Test forward pass with loss
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
inputs = torch.tensor([input_ids], dtype=torch.long)
target_labels = torch.tensor([labels], dtype=torch.long)

t0 = time.time()
outputs = model(input_ids=inputs, labels=target_labels)
loss = outputs.loss
print(f"Forward loss: {loss.item():.4f} computed in {time.time() - t0:.2f}s")

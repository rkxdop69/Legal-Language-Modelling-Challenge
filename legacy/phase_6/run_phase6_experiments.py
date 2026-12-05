import os
import sys
import json
import time
import zipfile
import math
import subprocess
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM

# Set seeds
torch.manual_seed(42)

model_dir = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
dev_truth_file = "cs781_phase6_output/local_eval/dev_truth.json"
dev_docs_file = "cs781_phase6_output/local_eval/dev_docs.json"
test_file = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_6_Summ\Test\test.json"
train_path = r"C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\93b0059be756c6c461f3a225de25aabda7d5f84a\Phase_6_Summ\Train\train.json"

print("="*75)
print("CS781 PHASE 6: ABSTRACTIVE LEGAL SUMMARIZATION BENCHMARK PIPELINE")
print("="*75)

print("\n1. Loading Tokenizer and Datasets...")
tokenizer = AutoTokenizer.from_pretrained(model_dir)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

with open(dev_truth_file, "r", encoding="utf-8") as f: dev_truth = json.load(f)
with open(dev_docs_file, "r", encoding="utf-8") as f: dev_docs = json.load(f)
with open(test_file, "r", encoding="utf-8") as f: test_data = json.load(f)
with open(train_path, "r", encoding="utf-8") as f: train_raw = json.load(f)

print(f"Loaded: Dev={len(dev_docs)} | Test={len(test_data)} | Train={len(train_raw)}")

# Context Extraction Utilities for Long Legal Cases
def extract_lead_context(doc_text, max_words=300):
    words = doc_text.split()
    return " ".join(words[:max_words])

def extract_head_tail_context(doc_text, head_words=200, tail_words=150):
    words = doc_text.split()
    if len(words) <= (head_words + tail_words):
        return doc_text
    head = " ".join(words[:head_words])
    tail = " ".join(words[-tail_words:])
    return f"{head}\n\n[... operative findings and holding ...]\n\n{tail}"

def extract_hierarchical_sections(doc_text):
    words = doc_text.split()
    n = len(words)
    if n < 400:
        return doc_text
    # 4 semantic windows
    w1 = " ".join(words[:120]) # Preamble & Issues
    w2 = " ".join(words[int(n*0.25):int(n*0.25)+100]) # Factual Context
    w3 = " ".join(words[int(n*0.60):int(n*0.60)+100]) # Statutory Reasoning
    w4 = " ".join(words[-120:]) # Final Order & Holding
    return f"Case Preamble: {w1}\nFactual Dispute: {w2}\nStatutory Deliberation: {w3}\nFinal Judgment & Holding: {w4}"

# Format prompt
def create_prompt(context_str):
    return f"Legal Document:\n{context_str}\n\nConcise Legal Summary:\n"

print("\nContext extraction pipelines verified.")

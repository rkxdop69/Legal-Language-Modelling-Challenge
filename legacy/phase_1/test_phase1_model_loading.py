import os
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_dir = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"

print(f"Loading tokenizer from {model_dir}...")
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(model_dir)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"Tokenizer loaded in {time.time() - t0:.2f}s, vocab size: {len(tokenizer)}")

print(f"Loading model from {model_dir}...")
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype=torch.float32,
    device_map="cpu"
)
print(f"Model loaded in {time.time() - t0:.2f}s")
num_params = sum(p.numel() for p in model.parameters())
print(f"Total model parameters: {num_params:,} ({num_params/1e6:.2f}M)")

# Test a forward pass
prompt = "Document: The appellant challenged the sales tax assessment. Summary:"
inputs = tokenizer(prompt, return_tensors="pt")
print("Input shape:", inputs["input_ids"].shape)

t0 = time.time()
with torch.no_grad():
    outputs = model.generate(
        inputs["input_ids"],
        max_new_tokens=25,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id
    )
gen_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"Generated in {time.time() - t0:.2f}s:")
print(gen_text)

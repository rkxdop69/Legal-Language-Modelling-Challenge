import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_dir = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32, use_cache=True)
model.eval()

prompt = "Legal Case Document:\nThe appellant approached the Supreme Court against the High Court order dated 12.05.1988 dismissing the writ petition. The question was whether sales tax was payable on interstate transactions.\n\nExecutive Legal Summary:\n"
inputs = tokenizer(prompt, return_tensors="pt")

t0 = time.time()
with torch.inference_mode():
    out = model.generate(
        inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        max_new_tokens=60,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True
    )
gen_text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(f"Generated 60 tokens in {time.time() - t0:.2f}s:")
print(gen_text)

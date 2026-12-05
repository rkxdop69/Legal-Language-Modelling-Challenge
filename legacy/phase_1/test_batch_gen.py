import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_dir = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32, use_cache=True)
model.eval()

prompts = [
    "Legal Case Document:\nThe appellant approached the Supreme Court against the High Court order dismissing the writ petition. The question was whether sales tax was payable on interstate transactions.\n\nExecutive Legal Summary:\n",
    "Legal Case Document:\nCriminal Appeal arising from conviction under Section 302 IPC. The appellant claims self defense and absence of premeditation during sudden quarrel.\n\nExecutive Legal Summary:\n",
    "Legal Case Document:\nCivil Appeal concerning land acquisition compensation under the Land Acquisition Act 1894. The Reference Court enhanced the market value.\n\nExecutive Legal Summary:\n",
    "Legal Case Document:\nSpecial Leave Petition filed challenging the arbitral award passed by the Sole Arbitrator under Section 34 of the Arbitration and Conciliation Act.\n\nExecutive Legal Summary:\n"
]

tokenizer.padding_side = "left"
inputs = tokenizer(prompts, return_tensors="pt", padding=True)

t0 = time.time()
with torch.inference_mode():
    out = model.generate(
        inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=60,
        do_sample=True,
        top_p=0.90,
        temperature=0.7,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True
    )
elapsed = time.time() - t0
print(f"Batch of 4 cases generated in {elapsed:.2f}s ({elapsed/4:.2f}s per case)!")

for i, p in enumerate(prompts):
    gen_text = tokenizer.decode(out[i][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\nCase {i+1} summary:\n{gen_text}")

import torch
from transformers import LlamaModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer_path = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
base_llama = LlamaModel.from_pretrained(tokenizer_path, torch_dtype=torch.bfloat16).to(device)

B, K, S = 8, 4, 512
fake_ids = torch.randint(0, 32000, (B * K, S), device=device)
fake_mask = torch.ones((B * K, S), device=device)
mask_4d = (1.0 - fake_mask[:, None, None, :].to(dtype=torch.bfloat16)) * torch.finfo(torch.bfloat16).min

with torch.no_grad():
    out = base_llama(input_ids=fake_ids, attention_mask=mask_4d)

print("Peak VRAM allocated with B=8 (32 chunks x 512 tokens):", torch.cuda.max_memory_allocated() / (1024**3), "GB")

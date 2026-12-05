import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer_path = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
llama = LlamaModel.from_pretrained(tokenizer_path, torch_dtype=torch.bfloat16).to(device)

class LoRMALinear(nn.Module):
    def __init__(self, base_linear, r=16, alpha=32.0):
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / r
        d_out = base_linear.out_features
        dtype = next(base_linear.parameters()).dtype
        dev = next(base_linear.parameters()).device
        self.lorma_A = nn.Parameter(torch.empty(r, d_out, dtype=dtype, device=dev))
        self.lorma_B = nn.Parameter(torch.zeros(d_out, r, dtype=dtype, device=dev))
        nn.init.kaiming_uniform_(self.lorma_A, a=math.sqrt(5))
    def forward(self, x):
        y = self.base_linear(x)
        delta = F.linear(F.linear(y, self.lorma_A), self.lorma_B) * self.scaling
        return y + delta

for layer in llama.layers:
    layer.self_attn.q_proj = LoRMALinear(layer.self_attn.q_proj, r=16, alpha=32.0)
    layer.self_attn.v_proj = LoRMALinear(layer.self_attn.v_proj, r=16, alpha=32.0)

for name, p in llama.named_parameters():
    if "lorma_" not in name:
        p.requires_grad = False

class LSIModel(nn.Module):
    def __init__(self, llama_model):
        super().__init__()
        self.llama = llama_model
        dtype = torch.bfloat16
        self.attn = nn.Linear(960, 1, dtype=dtype)
        self.fc = nn.Sequential(
            nn.Linear(960, 256, dtype=dtype),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 100, dtype=dtype)
        )
    def forward(self, input_ids, attention_mask):
        dtype = self.attn.weight.dtype
        mask_4d = (1.0 - attention_mask[:, None, None, :].to(dtype=dtype)) * torch.finfo(dtype).min
        outputs = self.llama(input_ids=input_ids, attention_mask=mask_4d)
        seq_emb = outputs.last_hidden_state
        scores = self.attn(seq_emb).squeeze(-1) + (1.0 - attention_mask.to(dtype=dtype)) * -1e4
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = torch.sum(seq_emb * weights, dim=1).to(dtype=dtype)
        return self.fc(pooled).float()

model = LSIModel(llama).to(device)
trainable_params = [p for p in model.parameters() if p.requires_grad]
print("Trainable params:", sum(p.numel() for p in trainable_params))

opt = torch.optim.AdamW(trainable_params, lr=3e-4)
criterion = nn.BCEWithLogitsLoss()

bs, seq_len = 16, 512
fake_ids = torch.randint(0, 32000, (bs, seq_len), device=device)
fake_mask = torch.ones((bs, seq_len), device=device)
fake_labels = torch.zeros((bs, 100), device=device)
fake_labels[:, [5, 34, 97]] = 1.0

# Warmup
for _ in range(5):
    opt.zero_grad()
    logits = model(fake_ids, fake_mask)
    loss = criterion(logits, fake_labels)
    loss.backward()
    opt.step()

torch.cuda.synchronize()
t0 = time.time()
n_steps = 30
for _ in range(n_steps):
    opt.zero_grad()
    logits = model(fake_ids, fake_mask)
    loss = criterion(logits, fake_labels)
    loss.backward()
    opt.step()
torch.cuda.synchronize()
dt = time.time() - t0
print(f"LoRMA Time for {n_steps} steps: {dt:.2f}s ({dt/n_steps*1000:.1f} ms/step, {bs*n_steps/dt:.1f} samples/s)")
print("Allocated GPU memory: {:.2f} GB".format(torch.cuda.memory_allocated() / (1024**3)))

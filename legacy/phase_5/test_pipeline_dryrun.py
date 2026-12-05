import sys
sys.path.insert(0, r"C:\Users\kumar\OneDrive\Desktop\CS781\Project")
import torch
from phase5_lsi_pipeline import (
    BASE_LLAMA_CHECKPOINT, NUM_CLASSES, TORCH_DTYPE,
    LLaMAForLSI, LoRMALinear, LoRALinear, RSLoRALinear,
    CompactStudentLLaMAForLSI, HierarchicalLLaMAForLSI,
    apply_lorma_to_model, apply_lora_to_model, apply_rslora_to_model
)
from transformers import LlamaModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# 1. Test Exp 1
print("Testing Exp 1: Baseline Top-4...")
m1 = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
for p in m1.parameters(): p.requires_grad = False
for l in m1.layers[-4:]: 
    for p in l.parameters(): p.requires_grad = True
model1 = LLaMAForLSI(m1, hidden_size=960, num_classes=NUM_CLASSES).to(device)
fake_ids = torch.randint(0, 32000, (2, 512), device=device)
fake_mask = torch.ones((2, 512), device=device)
fake_labels = torch.zeros((2, NUM_CLASSES), device=device)
out1 = model1(fake_ids, fake_mask, fake_labels)
out1["loss"].backward()
print("Exp 1 OK! Loss:", out1["loss"].item())
del model1, m1

# 2. Test Exp 2
print("Testing Exp 2: LoRMA...")
m2 = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
model2 = LLaMAForLSI(m2, hidden_size=960, num_classes=NUM_CLASSES).to(device)
apply_lorma_to_model(model2, r=16, alpha=32.0)
out2 = model2(fake_ids, fake_mask, fake_labels)
out2["loss"].backward()
print("Exp 2 OK! Loss:", out2["loss"].item())

# 3. Test Exp 3
print("Testing Exp 3: LoRA...")
m3 = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
model3 = LLaMAForLSI(m3, hidden_size=960, num_classes=NUM_CLASSES).to(device)
apply_lora_to_model(model3, r=16, alpha=32.0)
out3 = model3(fake_ids, fake_mask, fake_labels)
out3["loss"].backward()
print("Exp 3 OK! Loss:", out3["loss"].item())
del model3, m3

# 4. Test Exp 4
print("Testing Exp 4: Distillation Student...")
s_model = CompactStudentLLaMAForLSI(vocab_size=50257, num_classes=NUM_CLASSES).to(device)
out_s = s_model(fake_ids, fake_mask, fake_labels)
out_s["loss"].backward()
print("Exp 4 OK! Loss:", out_s["loss"].item())
del s_model, model2, m2

# 5. Test Exp 5
print("Testing Exp 5: Hierarchical Chunk Attention...")
m5 = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
model5 = HierarchicalLLaMAForLSI(m5, hidden_size=960, num_classes=NUM_CLASSES).to(device)
apply_lorma_to_model(model5, r=16, alpha=32.0)
fake_hier_ids = torch.randint(0, 32000, (2, 4, 512), device=device)
fake_hier_mask = torch.ones((2, 4, 512), device=device)
out5 = model5(fake_hier_ids, fake_hier_mask, fake_labels)
out5["loss"].backward()
print("Exp 5 OK! Loss:", out5["loss"].item())
del model5, m5

# 6. Test Exp 6
print("Testing Exp 6: rsLoRA...")
m6 = LlamaModel.from_pretrained(BASE_LLAMA_CHECKPOINT, torch_dtype=TORCH_DTYPE)
model6 = LLaMAForLSI(m6, hidden_size=960, num_classes=NUM_CLASSES).to(device)
apply_rslora_to_model(model6, r=32, alpha=16.0)
out6 = model6(fake_ids, fake_mask, fake_labels)
out6["loss"].backward()
print("Exp 6 OK! Loss:", out6["loss"].item())
del model6, m6

print("\nALL 6 PARADIGMS PASSED DRY RUN TEST PERFECTLY!")

import rouge_score
import bert_score
import torch

print("All imports OK!")
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device name:", torch.cuda.get_device_name(0))

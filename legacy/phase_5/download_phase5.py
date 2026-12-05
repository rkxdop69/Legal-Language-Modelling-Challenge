import os
import dotenv
from huggingface_hub import hf_hub_download

dotenv.load_dotenv("C:/Users/kumar/OneDrive/Desktop/CS781/Project/.env")
hf_token = os.getenv("HF_TOKEN")

files = [
    "Phase_5_LSI/Train/train.json",
    "Phase_5_LSI/Train/dev.json",
    "Phase_5_LSI/Test/test.json"
]

print("Downloading Phase 5 files...")
downloaded = {}
for f in files:
    print(f"Downloading {f}...")
    path = hf_hub_download(
        repo_id="Exploration-Lab/CS-781-Capstone",
        filename=f,
        repo_type="dataset",
        token=hf_token
    )
    sz = os.path.getsize(path) / (1024 * 1024)
    print(f"Downloaded to {path} ({sz:.2f} MB)")
    downloaded[f] = path

print("All files ready!")

import os
import dotenv
from huggingface_hub import HfApi, hf_hub_download

dotenv.load_dotenv("C:/Users/kumar/OneDrive/Desktop/CS781/Project/.env")
hf_token = os.getenv("HF_TOKEN")

api = HfApi(token=hf_token)
repo_files = api.list_repo_files(repo_id="Exploration-Lab/CS-781-Capstone", repo_type="dataset")

p6_files = [f for f in repo_files if "Phase_6" in f or "phase_6" in f or "Summ" in f]
print("Found Phase 6 files in repo:")
for f in p6_files:
    print(" ", f)

for f in p6_files:
    print(f"Downloading {f}...")
    path = hf_hub_download(
        repo_id="Exploration-Lab/CS-781-Capstone",
        filename=f,
        repo_type="dataset",
        token=hf_token
    )
    sz = os.path.getsize(path) / (1024 * 1024)
    print(f"Downloaded {f} to {path} ({sz:.2f} MB)")

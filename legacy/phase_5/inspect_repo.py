import os
import dotenv
from huggingface_hub import HfApi, hf_hub_download

dotenv.load_dotenv("C:/Users/kumar/OneDrive/Desktop/CS781/Project/.env")
hf_token = os.getenv("HF_TOKEN")
api = HfApi(token=hf_token)
repo_files = api.list_repo_files(repo_id="Exploration-Lab/CS-781-Capstone", repo_type="dataset")
phase5_files = [f for f in repo_files if "Phase_5" in f or "phase_5" in f or "LSI" in f]
print("Phase 5 files found in HF repo:")
for f in phase5_files:
    print("  ", f)

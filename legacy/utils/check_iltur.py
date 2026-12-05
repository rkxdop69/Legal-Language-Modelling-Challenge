import os
import dotenv
from huggingface_hub import HfApi

dotenv.load_dotenv("C:/Users/kumar/OneDrive/Desktop/CS781/Project/.env")
hf_token = os.getenv("HF_TOKEN")
api = HfApi(token=hf_token)

try:
    files = api.list_repo_files(repo_id="Exploration-Lab/IL-TUR", repo_type="dataset")
    print("Files in Exploration-Lab/IL-TUR:")
    for f in files:
        if "LSI" in f or "statute" in f or "lsi" in f:
            print("  ", f)
except Exception as e:
    print("Error listing IL-TUR:", e)

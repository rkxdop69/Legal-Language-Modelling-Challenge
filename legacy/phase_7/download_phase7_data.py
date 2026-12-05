from huggingface_hub import snapshot_download, hf_hub_download
import os

repo_id = "Exploration-Lab/CS-781-Capstone"
print(f"Downloading Phase_7_PCR files from {repo_id}...")

local_dir = snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    allow_patterns="Phase_7_PCR/*"
)

print(f"Snapshot downloaded to: {local_dir}")

# List files
for root, dirs, files in os.walk(os.path.join(local_dir, "Phase_7_PCR")):
    for f in files:
        full_p = os.path.join(root, f)
        size_mb = os.path.getsize(full_p) / (1024 * 1024)
        print(f"  {os.path.relpath(full_p, local_dir)} ({size_mb:.2f} MB)")

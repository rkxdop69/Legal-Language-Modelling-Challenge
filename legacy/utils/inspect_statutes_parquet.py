import os
import dotenv
import pandas as pd
from huggingface_hub import hf_hub_download

dotenv.load_dotenv("C:/Users/kumar/OneDrive/Desktop/CS781/Project/.env")
hf_token = os.getenv("HF_TOKEN")

statutes_path = hf_hub_download(
    repo_id="Exploration-Lab/IL-TUR",
    filename="lsi/statutes-00000-of-00001.parquet",
    repo_type="dataset",
    token=hf_token
)

df = pd.read_parquet(statutes_path)
print("Statutes dataframe shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nFirst 10 rows:")
print(df.head(10))

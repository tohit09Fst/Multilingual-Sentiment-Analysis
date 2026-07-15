import os
from huggingface_hub import HfApi

REPO_ID = os.getenv("HF_REPO_ID", "TohitPst555/multilingual-sentiment-analysis")
LOCAL_MODEL_DIR = "sentiment_model"
README_PATH = "README.md"

api = HfApi()

print(f"Creating or using repo: {REPO_ID}")
api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)

print(f"Uploading model files from {LOCAL_MODEL_DIR}...")
api.upload_folder(
    folder_path=LOCAL_MODEL_DIR,
    repo_id=REPO_ID,
    repo_type="model",
    ignore_patterns=[".DS_Store"],
)

if os.path.exists(README_PATH):
    print("Uploading README.md...")
    api.upload_file(
        path_or_fileobj=README_PATH,
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type="model",
    )

print(f"Model available at: https://huggingface.co/{REPO_ID}")

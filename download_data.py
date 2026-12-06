"""Download every dataset used in this repository into <task>/data/.
Run:  python download_data.py            (all)
      python download_data.py A2 B1      (some)
Kaggle datasets are fetched from public Hugging Face mirrors of the same files,
so no Kaggle API token is needed.
"""
import sys, os
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).parent

def get(task_dir, repo, filename=None, allow=None):
    out = ROOT / task_dir / "data"
    out.mkdir(parents=True, exist_ok=True)
    if filename:
        p = hf_hub_download(repo, filename, repo_type="dataset", local_dir=out)
    else:
        p = snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=allow)
    print(task_dir, "->", p)

def uci(task_dir, uid, name):
    from ucimlrepo import fetch_ucirepo
    out = ROOT / task_dir / "data"; out.mkdir(parents=True, exist_ok=True)
    d = fetch_ucirepo(id=uid)
    df = d.data.features.copy()
    for c in d.data.targets.columns:
        df[c] = d.data.targets[c]
    df.to_csv(out / name, index=False)
    print(task_dir, "->", out / name, df.shape)

JOBS = {
    "A2": lambda: uci("A2_Concrete_Strength", 165, "concrete.csv"),
    "A3": lambda: uci("A3_Dry_Bean", 602, "dry_bean.csv"),
    "B1": lambda: get("B1_Fake_Job_Postings", "victor/real-or-fake-fake-jobposting-prediction", "fake_job_postings.csv"),
    "B2": lambda: get("B2_Wine_Reviews", "spawn99/wine-reviews", allow=["data/*.parquet"]),
    "B3": lambda: get("B3_Clothing_Reviews", "Censius-AI/ECommerce-Women-Clothing-Reviews", "Womens Clothing E-Commerce Reviews.csv"),
    "C3": lambda: get("C3_Image_Captioning", "jxie/flickr8k", allow=["data/*.parquet"]),
}
# A1 uses sklearn.datasets.load_breast_cancer(); C1/C2 use datasets.load_dataset() inside the notebook.

if __name__ == "__main__":
    for k in (sys.argv[1:] or JOBS):
        JOBS[k]()

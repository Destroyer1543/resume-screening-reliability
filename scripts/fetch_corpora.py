import os, json, hashlib, datetime
from datasets import load_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = ROOT + "/data/raw"
os.makedirs(OUT, exist_ok=True)

TARGETS = [
    ("djinni_candidates_en", "lang-uk/recruitment-dataset-candidate-profiles-english", None),
    ("djinni_jobs_en",       "lang-uk/recruitment-dataset-job-descriptions-english",   None),
    ("resume_jd_fit",        "cnamuangtoun/resume-job-description-fit",                None),
    ("resume_screening",     "AzharAli05/Resume-Screening-Dataset",                    None),
    ("jd_kaggle",            "jacob-hugging-face/job-descriptions",                    None),
]

manifest = {"fetched_utc": datetime.datetime.utcnow().isoformat() + "Z", "datasets": {}}
for name, repo, cfg in TARGETS:
    try:
        ds = load_dataset(repo, cfg) if cfg else load_dataset(repo)
        info = {"repo": repo, "splits": {}}
        for split, d in ds.items():
            p = f"{OUT}/{name}.{split}.parquet"
            d.to_parquet(p)
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            info["splits"][split] = {"rows": d.num_rows, "cols": d.column_names,
                                     "path": p, "sha256": h,
                                     "bytes": os.path.getsize(p)}
            print(f"[OK] {name}.{split}: {d.num_rows} rows, cols={d.column_names}", flush=True)
        manifest["datasets"][name] = info
    except Exception as e:
        print(f"[FAIL] {name} ({repo}): {type(e).__name__}: {e}", flush=True)
        manifest["datasets"][name] = {"repo": repo, "error": f"{type(e).__name__}: {e}"}

with open(ROOT + "/manifests/datasets.json", "w") as f:
    json.dump(manifest, f, indent=2)
print("\n=== FETCH_COMPLETE ===")

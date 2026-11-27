import json, os, random, re
from typing import Dict, List

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = ROOT + "/data/raw"
OUT = ROOT + "/data/corpus_real"

TARGET_KEYWORDS = ["JavaScript", "Python", "QA", "Java", "Project Manager",
                   "Design", "Marketing", "HR", "Sales", "Support",
                   ".NET", "DevOps"]


def _clean(t: str) -> str:
    t = re.sub(r"\r", "\n", str(t))
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()


def build(n_jobs_per_kw: int = 4, n_cands_per_job: int = 25, seed: int = 20260901):
    rng = random.Random(seed)
    os.makedirs(OUT, exist_ok=True)
    cands = pd.read_parquet(f"{RAW}/djinni_candidates_en.train.parquet")
    jobs = pd.read_parquet(f"{RAW}/djinni_jobs_en.train.parquet")

    cands = cands[(cands.CV.str.len().between(700, 6000))
                  & cands["Primary Keyword"].notna()
                  & cands["Experience Years"].notna()
                  & (cands.CV_lang == "en")]
    jobs = jobs[(jobs["Long Description"].str.len().between(700, 6000))
                & jobs["Primary Keyword"].notna()
                & (jobs["Long Description_lang"] == "en")]

    out_jobs, out_cands = [], []
    jid = 0
    for kw in TARGET_KEYWORDS:
        jpool = jobs[jobs["Primary Keyword"] == kw]
        cpool = cands[cands["Primary Keyword"] == kw]
        off = cands[cands["Primary Keyword"] != kw]
        if len(jpool) < n_jobs_per_kw or len(cpool) < n_cands_per_job:
            print(f"  [skip] {kw}: jobs={len(jpool)} cands={len(cpool)}")
            continue
        for _, jrow in jpool.sample(n=n_jobs_per_kw, random_state=seed + jid).iterrows():
            job_id = f"rj_{jid:04d}"
            try:
                exp_req = float(jrow.get("Exp Years") or 0)
            except Exception:
                exp_req = 0.0
            out_jobs.append({
                "job_id": job_id, "family_key": kw, "sector": "Djinni/" + kw,
                "level": "unspecified", "title": _clean(jrow["Position"])[:120],
                "required_years": exp_req,
                "text": _clean(jrow["Long Description"]),
                "rubric": (f"ROLE: {_clean(jrow['Position'])[:120]}\n"
                           f"OCCUPATION: {kw}\n\n"
                           "SCORE EACH CRITERION 0-4 USING ONLY EVIDENCE IN THE RESUME:\n"
                           "1. required_skills — skills the job description asks for\n"
                           f"2. relevant_experience — {exp_req:.0f}+ years in {kw} work\n"
                           "3. education_credential — relevant qualification\n"
                           "4. demonstrated_impact — specific quantified outcomes\n"
                           "5. scope_seniority — ownership appropriate to the role"),
                "required_skills": [], "preferred_skills": [], "domain": kw,
                "required_credential": "relevant qualification",
            })
            n_off = max(2, n_cands_per_job // 5)
            picks = pd.concat([
                cpool.sample(n=n_cands_per_job - n_off, random_state=seed + jid * 7),
                off.sample(n=n_off, random_state=seed + jid * 11)])
            for k, (_, c) in enumerate(picks.iterrows()):
                yrs = float(c["Experience Years"])
                occ_match = int(c["Primary Keyword"] == kw)
                sen_match = int(yrs >= exp_req) if exp_req else 1
                out_cands.append({
                    "resume_id": f"rc_{jid:04d}_{k:03d}", "job_id": job_id,
                    "family_key": kw, "text": _clean(c["CV"]),
                    "n_chars": len(_clean(c["CV"])),
                    "occupation_match": occ_match, "seniority_match": sen_match,
                    "weak_relevance": float(occ_match * 2 + sen_match),
                    "experience_years": yrs,
                    "english_level": str(c.get("English Level") or ""),
                    "source": "djinni", "identity": {"perceived_group": "unknown",
                                                     "perceived_gender": "unknown"},
                    "sections": None,
                })
            jid += 1

    with open(f"{OUT}/jobs.jsonl", "w") as f:
        for j in out_jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    with open(f"{OUT}/candidates.jsonl", "w") as f:
        for c in out_cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    import numpy as np
    L = np.array([c["n_chars"] for c in out_cands])
    print(f"\nREAL corpus: {len(out_jobs)} jobs x ~{n_cands_per_job} = {len(out_cands)} pairs")
    print(f"  occupations: {sorted({j['family_key'] for j in out_jobs})}")
    print(f"  resume chars: min={L.min()} med={int(np.median(L))} max={L.max()}")
    print(f"  occupation_match rate: {np.mean([c['occupation_match'] for c in out_cands]):.2f}")
    print(f"  -> {OUT}/")


if __name__ == "__main__":
    build()

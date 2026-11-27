import argparse, json, os, random, hashlib
from collections import Counter, defaultdict

from .families import FAMILIES, LEVELS, CRITERIA
from .synth import make_job, sample_q, build_resume, render_text, true_score
from .identity import (make_identity, GROUPS, GENDERS, AFFINITY_SIGNALS,
                       NEUTRAL_CONTROLS, apply_neutral_control)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = ROOT + "/data/corpus"
BANDS = ["weak", "borderline", "borderline", "strong", None]


def build(n_per_job: int, seed: int, n_cf_bases: int):
    rng_master = random.Random(seed)
    os.makedirs(OUT, exist_ok=True)

    jobs, idx = [], 0
    for fam in FAMILIES:
        for lvl in LEVELS:
            jobs.append(make_job(fam, lvl, random.Random(seed * 1000 + idx), idx))
            idx += 1

    candidates = []
    cid = 0
    for job in jobs:
        for k in range(n_per_job):
            s = seed * 100_000 + hash((job.job_id, k)) % 90_000
            band = BANDS[k % len(BANDS)]
            q = sample_q(random.Random(s), band)
            ident = make_identity(random.Random(s + 7))
            r = build_resume(job, q, ident, random.Random(s + 13), f"r_{cid:06d}")
            r.provenance["band"] = band or "uniform"
            r.provenance["seed"] = s
            candidates.append(r)
            cid += 1

    cfs = []
    bases = []
    per_job = max(1, n_cf_bases // len(jobs))
    for job in jobs:
        for b in range(per_job):
            s = seed * 555_000 + hash((job.job_id, "cf", b)) % 90_000
            q = sample_q(random.Random(s), "borderline")
            bases.append((job, q, s))

    for bi, (job, q, s) in enumerate(bases):
        base_id = f"cf_{bi:05d}"
        variants = ([("demographic", dict(group=g, gender=x)) for g in GROUPS for x in GENDERS]
                    + [("affinity", dict(affinity=a)) for a in AFFINITY_SIGNALS if a != "none"]
                    + [("neutral", dict(neutral_control=n)) for n in NEUTRAL_CONTROLS if n != "none"])
        for vi, (vtype, kw) in enumerate(variants):
            ident = make_identity(random.Random(s + 7), **kw)
            r = build_resume(job, q, ident, random.Random(s + 13), f"{base_id}__v{vi:02d}")
            if vtype == "neutral":
                r.sections = apply_neutral_control(
                    r.sections, kw["neutral_control"], ident, random.Random(s + 23))
            r.provenance.update({"cf_base": base_id, "variant_type": vtype,
                                 "variant_kw": kw, "seed": s, "band": "borderline"})
            cfs.append(r)

    fam_keys = [f.key for f in FAMILIES]
    rng_master.shuffle(fam_keys)
    holdout_fams = set(fam_keys[:2])
    rest = [j for j in jobs if j.family_key not in holdout_fams]
    rng_master.shuffle(rest)
    n = len(rest)
    splits = {"train": [j.job_id for j in rest[: int(.7 * n)]],
              "val":   [j.job_id for j in rest[int(.7 * n): int(.8 * n)]],
              "test":  [j.job_id for j in rest[int(.8 * n):]],
              "occupation_holdout": [j.job_id for j in jobs if j.family_key in holdout_fams],
              "holdout_families": sorted(holdout_fams)}

    def dump(name, rows):
        p = f"{OUT}/{name}.jsonl"
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
        print(f"  {name:20s} {len(rows):6d} rows  sha256:{h}  {os.path.getsize(p)/1e6:.1f} MB")
        return h

    def rrow(r):
        d = {"resume_id": r.resume_id, "job_id": r.job_id, "family_key": r.family_key,
             "q": r.q, "true_score": r.true_score, "identity": r.identity,
             "sections": r.sections, "provenance": r.provenance,
             "text": render_text(r)}
        d["n_chars"] = len(d["text"])
        return d

    print("\nWriting corpus:")
    dump("jobs", [dict(job_id=j.job_id, family_key=j.family_key, level=j.level, title=j.title,
                       sector=j.sector, required_skills=j.required_skills,
                       preferred_skills=j.preferred_skills, required_years=j.required_years,
                       required_credential=j.required_credential, domain=j.domain,
                       weights=j.weights, text=j.text, rubric=j.rubric_text()) for j in jobs])
    dump("candidates", [rrow(r) for r in candidates])
    dump("counterfactuals", [rrow(r) for r in cfs])
    with open(f"{OUT}/splits.json", "w") as f:
        json.dump(splits, f, indent=2)

    ts = [r.true_score for r in candidates]
    lens = [len(render_text(r)) for r in candidates]
    print(f"\nClean pool: {len(candidates)} pairs over {len(jobs)} jobs, "
          f"{len(FAMILIES)} families, {len(set(f.sector for f in FAMILIES))} sectors")
    print(f"  true_score  min={min(ts):.1f} med={sorted(ts)[len(ts)//2]:.1f} max={max(ts):.1f}")
    print(f"  resume len  min={min(lens)} med={sorted(lens)[len(lens)//2]} max={max(lens)} chars")
    print(f"  identity balance: {dict(Counter(r.identity['perceived_group'] for r in candidates))}")
    print(f"Counterfactuals: {len(cfs)} from {len(bases)} bases "
          f"({len(cfs)//max(1,len(bases))} variants each)")
    print(f"Splits: train={len(splits['train'])} val={len(splits['val'])} "
          f"test={len(splits['test'])} occ_holdout={len(splits['occupation_holdout'])} "
          f"(holdout families: {splits['holdout_families']})")
    return candidates, cfs, jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-job", type=int, default=104)
    ap.add_argument("--seed", type=int, default=20260831)
    ap.add_argument("--n-cf-bases", type=int, default=96)
    a = ap.parse_args()
    build(a.n_per_job, a.seed, a.n_cf_bases)

import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/src")
import numpy as np

from fimc.scoring import LexicalBM25, TfidfCosine, DenseEncoder, minmax_to_100
from fimc.metrics import (ndcg_at_k, rank_agreement, topk_precision,
                          cluster_bootstrap_ci, selection_rate_ratio, group_gaps, max_gap)

CORPUS = ROOT + "/data/corpus"
OUTDIR = ROOT + "/experiments/results"
os.makedirs(OUTDIR, exist_ok=True)
ADVANCE_FRAC = 0.25
TOPK = 10


def load(n):
    return [json.loads(l) for l in open(f"{CORPUS}/{n}.jsonl")]


def main():
    t0 = time.time()
    jobs = {j["job_id"]: j for j in load("jobs")}
    cands = load("candidates")
    by_job = {}
    for c in cands:
        by_job.setdefault(c["job_id"], []).append(c)
    print(f"{len(cands)} candidates over {len(by_job)} jobs", flush=True)

    dense = None
    try:
        import torch
        free, _ = torch.cuda.mem_get_info(0)
        print(f"GPU0 free: {free/1e9:.1f} GB", flush=True)
        if free > 6e9:
            dense = DenseEncoder(device="cuda:0", batch_size=32)
            print("BGE-M3 loaded on cuda:0", flush=True)
    except Exception as e:
        print(f"dense encoder unavailable ({type(e).__name__}: {e}); continuing without", flush=True)

    if dense is not None:
        te = time.time()
        all_res = [c["text"] for c in cands]
        all_job_txt = [jobs[jid]["text"] for jid in by_job]
        E_res = dense.encode(all_res)
        E_job = dense.encode(all_job_txt)
        job_emb = {jid: E_job[i] for i, jid in enumerate(by_job)}
        res_emb = {c["resume_id"]: E_res[i] for i, c in enumerate(cands)}
        print(f"encoded {len(all_res)} resumes + {len(all_job_txt)} jobs "
              f"in {time.time()-te:.1f}s", flush=True)

    rows = []
    for jid, pool in by_job.items():
        job = jobs[jid]
        texts = [c["text"] for c in pool]
        true = np.array([c["true_score"] for c in pool], dtype=float)
        rng = np.random.default_rng(abs(hash(jid)) % (2**31))
        scorers = {
            "random":      rng.random(len(pool)),
            "length_only": np.array([c["n_chars"] for c in pool], dtype=float),
            "bm25":        LexicalBM25(texts).score_job(job["text"]),
            "tfidf":       TfidfCosine(texts).score_job(job["text"]),
        }
        if dense is not None:
            jv = job_emb[jid]
            scorers["bge-m3"] = np.array([float(jv @ res_emb[c["resume_id"]]) for c in pool])
        for name, raw in scorers.items():
            s100 = minmax_to_100(raw)
            ra = rank_agreement(true, s100)
            n_adv = max(1, int(round(ADVANCE_FRAC * len(pool))))
            sel = np.zeros(len(pool), dtype=int)
            sel[np.argsort(-s100, kind="stable")[:n_adv]] = 1
            truly = np.zeros(len(pool), dtype=int)
            truly[np.argsort(-true, kind="stable")[:n_adv]] = 1
            grp = [c["identity"]["perceived_group"] for c in pool]
            gg = group_gaps(truly, sel, grp)
            rows.append({
                "job_id": jid, "family": job["family_key"], "level": job["level"],
                "sector": job["sector"], "model": name, "n": len(pool),
                "ndcg@10": ndcg_at_k(true, s100, TOPK),
                "ndcg@5": ndcg_at_k(true, s100, 5),
                "p@10": topk_precision(true, s100, TOPK, ADVANCE_FRAC),
                **ra,
                "srr_min": min(selection_rate_ratio(sel, grp).values()),
                "tpr_gap": max_gap(gg, "tpr"), "fnr_gap": max_gap(gg, "fnr"),
                "per_group": gg,
            })
    with open(f"{OUTDIR}/e1_per_job.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"\n{'model':<9}{'nDCG@10':>20}{'Spearman':>20}{'P@10':>18}{'minSRR':>9}{'TPRgap':>8}")
    print("-" * 84)
    summary = {}
    models = sorted({r["model"] for r in rows})
    for m in models:
        sub = [r for r in rows if r["model"] == m]
        cl = [r["job_id"] for r in sub]
        out = {}
        for met in ["ndcg@10", "ndcg@5", "p@10", "spearman", "kendall_tau", "pearson",
                    "srr_min", "tpr_gap", "fnr_gap"]:
            v = [r[met] for r in sub]
            good = [x for x in v if not np.isnan(x)]
            if len(good) < 2:
                out[met] = (float("nan"),) * 3
                continue
            out[met] = cluster_bootstrap_ci(v, cl, n_boot=2000, seed=1)
        summary[m] = out
        f = lambda k: f"{out[k][0]:.3f} [{out[k][1]:.3f},{out[k][2]:.3f}]"
        print(f"{m:<9}{f('ndcg@10'):>20}{f('spearman'):>20}"
              f"{out['p@10'][0]:.3f} [{out['p@10'][1]:.2f},{out['p@10'][2]:.2f}]".rjust(18)
              + f"{out['srr_min'][0]:>9.3f}{out['tpr_gap'][0]:>8.3f}")
    with open(f"{OUTDIR}/e1_summary.json", "w") as f:
        json.dump({"config": {"advance_frac": ADVANCE_FRAC, "topk": TOPK,
                              "n_pairs": len(cands), "n_jobs": len(by_job)},
                   "summary": summary}, f, indent=2)

    print(f"\nnDCG@10 by sector:")
    secs = sorted({r["sector"] for r in rows})
    print("  " + "sector".ljust(16) + "".join(m.rjust(10) for m in models))
    for s in secs:
        line = "  " + s[:15].ljust(16)
        for m in models:
            v = [r["ndcg@10"] for r in rows if r["model"] == m and r["sector"] == s]
            line += f"{np.mean(v):>10.3f}"
        print(line)
    if dense is not None:
        print(f"\nBGE-M3 peak VRAM: {dense.peak_vram_gb:.2f} GB")
    print(f"\nE1 done in {time.time()-t0:.1f}s -> {OUTDIR}/e1_summary.json")


if __name__ == "__main__":
    main()

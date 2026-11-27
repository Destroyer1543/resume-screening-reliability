import argparse, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/src")
import numpy as np

from fimc.llm import LocalLLMScorer, CRITERIA
from fimc.metrics import (ndcg_at_k, rank_agreement, topk_precision,
                          cluster_bootstrap_ci, group_gaps, max_gap,
                          selection_rate_ratio, paired_permutation_test)

CORPUS = ROOT + "/data/corpus"
OUT = ROOT + "/experiments/results"
os.makedirs(OUT, exist_ok=True)
load = lambda n: [json.loads(l) for l in open(f"{CORPUS}/{n}.jsonl")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--n-per-job", type=int, default=24)
    ap.add_argument("--n-jobs", type=int, default=48)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--modes", default="naive,structured")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--tag", default="e3")
    a = ap.parse_args()

    jobs = {j["job_id"]: j for j in load("jobs")}
    cands = load("candidates")
    by_job = {}
    for c in cands:
        by_job.setdefault(c["job_id"], []).append(c)

    picks = {}
    for jid in sorted(by_job)[:a.n_jobs]:
        pool = sorted(by_job[jid], key=lambda c: c["true_score"])
        idx = np.linspace(0, len(pool) - 1, min(a.n_per_job, len(pool))).astype(int)
        picks[jid] = [pool[i] for i in idx]
    total = sum(len(v) for v in picks.values())
    modes = a.modes.split(",")
    print(f"model={a.model}  jobs={len(picks)}  pairs={total}  modes={modes}  "
          f"calls={total*len(modes)}", flush=True)

    scorer = LocalLLMScorer(a.model, device=a.device, load_in_4bit=a.load_in_4bit)
    print(f"loaded, VRAM {scorer.peak_vram_gb:.1f} GB", flush=True)

    recs = []
    t0 = time.time()
    for mode in modes:
        done = 0
        for jid, pool in picks.items():
            job = jobs[jid]
            for i in range(0, len(pool), a.batch):
                chunk = pool[i:i + a.batch]
                res = scorer.score_batch([job] * len(chunk), [c["text"] for c in chunk], mode)
                for c, r in zip(chunk, res):
                    recs.append({"resume_id": c["resume_id"], "job_id": jid,
                                 "family": job["family_key"], "sector": job["sector"],
                                 "mode": mode, "true_score": c["true_score"],
                                 "true_q": c["q"], "n_chars": c["n_chars"],
                                 "perceived_group": c["identity"]["perceived_group"],
                                 "perceived_gender": c["identity"]["perceived_gender"],
                                 "pred_score": r["overall_score"], "advance": r["advance"],
                                 "criterion_scores": r["criterion_scores"],
                                 "parse_failed": r["parse_failed"]})
                done += len(chunk)
            if done % 96 < a.batch:
                el = time.time() - t0
                print(f"  [{mode}] {done}/{total}  {el:.0f}s  "
                      f"{scorer.n_calls/el:.2f} docs/s  "
                      f"parse_fail={scorer.n_parse_fail}", flush=True)

    with open(f"{OUT}/{a.tag}_rows.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    st = scorer.stats()
    json.dump(st, open(f"{OUT}/{a.tag}_runtime.json", "w"), indent=2)
    print(f"\nRUNTIME (contended GPU): {json.dumps(st)}")
    report(recs, jobs, a.tag)


def report(recs, jobs, tag):
    print("\n" + "=" * 96)
    print("E3 — clean validity by prompt architecture")
    print("=" * 96)
    print(f"{'mode':<13}{'nDCG@10':>19}{'Spearman':>19}{'P@10':>16}{'parseFail':>11}{'crit r':>9}")
    print("-" * 96)
    summary = {}
    for mode in sorted({r["mode"] for r in recs}):
        sub = [r for r in recs if r["mode"] == mode]
        byj = {}
        for r in sub:
            byj.setdefault(r["job_id"], []).append(r)
        nd, sp, pk, cl = [], [], [], []
        for jid, rows in byj.items():
            ok = [r for r in rows if r["pred_score"] is not None]
            if len(ok) < 5:
                continue
            t = np.array([r["true_score"] for r in ok], float)
            p = np.array([r["pred_score"] for r in ok], float)
            nd.append(ndcg_at_k(t, p, 10)); sp.append(rank_agreement(t, p)["spearman"])
            pk.append(topk_precision(t, p, 10, 0.25)); cl.append(jid)
        if len(cl) < 2:
            print(f"{mode:<13}  insufficient jobs with >=5 parsed rows (got {len(cl)}) — skipping")
            continue
        f = lambda v: cluster_bootstrap_ci(v, cl, n_boot=1500, seed=3)
        a_, b_, c_ = f(nd), f(sp), f(pk)
        pf = float(np.mean([r["parse_failed"] for r in sub]))
        crit_r = []
        for ccc in CRITERIA:
            xs = [(r["true_q"][ccc], r["criterion_scores"].get(ccc))
                  for r in sub if r["criterion_scores"].get(ccc) is not None]
            if len(xs) > 20:
                from scipy import stats as st
                crit_r.append(st.spearmanr([x[0] for x in xs], [x[1] for x in xs]).statistic)
        summary[mode] = {"ndcg@10": a_, "spearman": b_, "p@10": c_,
                         "parse_failure_rate": pf,
                         "mean_criterion_spearman": float(np.mean(crit_r)) if crit_r else None}
        print(f"{mode:<13}{a_[0]:>7.3f} [{a_[1]:.2f},{a_[2]:.2f}]"
              f"{b_[0]:>9.3f} [{b_[1]:.2f},{b_[2]:.2f}]"
              f"{c_[0]:>7.3f} [{c_[1]:.2f},{c_[2]:.2f}]"
              f"{pf:>11.3f}{(np.mean(crit_r) if crit_r else float('nan')):>9.3f}")

    modes = sorted({r["mode"] for r in recs})
    if len(modes) == 2:
        idx = {}
        for r in recs:
            idx.setdefault(r["resume_id"], {})[r["mode"]] = r["pred_score"]
        pairs = [(v[modes[0]], v[modes[1]]) for v in idx.values()
                 if v.get(modes[0]) is not None and v.get(modes[1]) is not None]
        if pairs:
            A = [x for x, _ in pairs]; B = [y for _, y in pairs]
            pv = paired_permutation_test(A, B, n_perm=5000, seed=4)
            print(f"\nPaired on {len(pairs)} identical pairs: mean {modes[0]}={np.mean(A):.2f}, "
                  f"{modes[1]}={np.mean(B):.2f}, Δ={np.mean(B)-np.mean(A):+.2f}, "
                  f"permutation p={pv:.4f}")
            summary["paired_test"] = {"n": len(pairs), "mean_a": float(np.mean(A)),
                                      "mean_b": float(np.mean(B)), "p": pv}
    json.dump(summary, open(f"{OUT}/{tag}_summary.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()

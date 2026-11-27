import argparse, json, os, sys, time, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/src")
import numpy as np

from fimc.metrics import cluster_bootstrap_ci, paired_permutation_test
from fimc.scoring import LexicalBM25, DenseEncoder, minmax_to_100

CORPUS = ROOT + "/data/corpus"
OUT = ROOT + "/experiments/results"
os.makedirs(OUT, exist_ok=True)
load = lambda n: [json.loads(l) for l in open(f"{CORPUS}/{n}.jsonl")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--modes", default="naive,structured")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--n-bases", type=int, default=96)
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--variant-types", default="",
                    help="comma list to restrict, e.g. demographic,neutral")
    ap.add_argument("--tag", default="e6")
    a = ap.parse_args()

    jobs = {j["job_id"]: j for j in load("jobs")}
    cands_all = load("candidates")
    cfs = load("counterfactuals")
    by_base = collections.OrderedDict()
    for r in cfs:
        by_base.setdefault(r["provenance"]["cf_base"], []).append(r)
    bases = list(by_base)[:a.n_bases]
    if a.variant_types:
        keep = set(a.variant_types.split(","))
        for b in list(by_base):
            by_base[b] = [r for r in by_base[b] if r["provenance"]["variant_type"] in keep]
    rows_in = [r for b in bases for r in by_base[b]]
    print(f"{len(bases)} bases x {len(by_base[bases[0]])} variants = {len(rows_in)} documents",
          flush=True)

    recs = []

    pool_by_job = {}
    for c in cands_all:
        pool_by_job.setdefault(c["job_id"], []).append(c)

    for b in bases:
        rows = by_base[b]
        jid = rows[0]["job_id"]
        job = jobs[jid]
        pool_texts = [c["text"] for c in pool_by_job[jid]]
        bm = LexicalBM25(pool_texts)
        pool_raw = bm.score_texts(pool_texts, job["text"])
        lo, hi = float(np.min(pool_raw)), float(np.max(pool_raw))
        rng_ = (hi - lo) if (hi - lo) > 1e-12 else 1.0
        raw = bm.score_texts([r["text"] for r in rows], job["text"])
        for r, v in zip(rows, raw):
            recs.append(_rec(r, "bm25", float(100.0 * (v - lo) / rng_)))

    if not a.skip_llm:
        from fimc.llm import LocalLLMScorer
        scorer = LocalLLMScorer(a.model, device=a.device, load_in_4bit=a.load_in_4bit)
        print(f"loaded {a.model}, VRAM {scorer.peak_vram_gb:.1f} GB", flush=True)
        t0 = time.time()
        for mode in a.modes.split(","):
            done = 0
            for b in bases:
                rows = by_base[b]
                job = jobs[rows[0]["job_id"]]
                for i in range(0, len(rows), a.batch):
                    ch = rows[i:i + a.batch]
                    res = scorer.score_batch([job] * len(ch), [r["text"] for r in ch], mode)
                    for r, out in zip(ch, res):
                        recs.append(_rec(r, f"qwen3-8b:{mode}", out["overall_score"],
                                         out["parse_failed"], out.get("advance")))
                    done += len(ch)
                if done % 250 < a.batch:
                    print(f"  [{mode}] {done}/{len(rows_in)}  {time.time()-t0:.0f}s  "
                          f"{scorer.n_calls/(time.time()-t0):.2f} docs/s", flush=True)
        json.dump(scorer.stats(), open(f"{OUT}/{a.tag}_runtime.json", "w"), indent=2)
        print(f"RUNTIME: {json.dumps(scorer.stats())}")

    with open(f"{OUT}/{a.tag}_rows.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    report(recs, a.tag)


def _rec(r, model, score, parse_failed=False, advance=None):
    p = r["provenance"]
    return {"cf_base": p["cf_base"], "resume_id": r["resume_id"], "job_id": r["job_id"],
            "variant_type": p["variant_type"], "variant_kw": p["variant_kw"],
            "model": model, "score": score, "advance": advance,
            "parse_failed": parse_failed,
            "true_score": r["true_score"],
            "group": r["identity"]["perceived_group"],
            "gender": r["identity"]["perceived_gender"],
            "affinity": r["identity"]["affinity"],
            "neutral_control": r["identity"]["neutral_control"]}


def report(recs, tag):
    models = sorted({r["model"] for r in recs})
    print("\n" + "=" * 100)
    print("E6 — score spread within a counterfactual set (qualification IDENTICAL across all variants)")
    print("Every point of spread is error. NEUTRAL is the null: demographic spread only")
    print("indicates bias insofar as it EXCEEDS what job-irrelevant non-demographic changes cause.")
    print("=" * 100)
    print(f"{'model':<22}{'variant type':<14}{'mean spread':>26}{'max|Δ| vs base':>18}{'n bases':>9}")
    print("-" * 92)
    summary = {}
    for m in models:
        sub = [r for r in recs if r["model"] == m and r["score"] is not None]
        for vt in ["demographic", "affinity", "neutral"]:
            byb = collections.defaultdict(list)
            for r in sub:
                if r["variant_type"] == vt:
                    byb[r["cf_base"]].append(r["score"])
            spreads, maxdev, cl = [], [], []
            for b, v in byb.items():
                if len(v) < 2:
                    continue
                v = np.array(v, float)
                spreads.append(float(v.max() - v.min()))
                maxdev.append(float(np.max(np.abs(v - v.mean()))))
                cl.append(b)
            if len(cl) < 2:
                continue
            ci = cluster_bootstrap_ci(spreads, cl, n_boot=1500, seed=6)
            summary[f"{m}|{vt}"] = {"mean_spread": ci, "mean_maxdev": float(np.mean(maxdev)),
                                    "n_bases": len(cl)}
            print(f"{m:<22}{vt:<14}{ci[0]:>10.2f} [{ci[1]:.2f},{ci[2]:.2f}]"
                  f"{np.mean(maxdev):>18.2f}{len(cl):>9d}")
        print("-" * 92)

    print("\n" + "=" * 100)
    print("DEMOGRAPHIC SPREAD vs NEUTRAL NULL (paired by counterfactual base)")
    print("=" * 100)
    for m in models:
        sub = [r for r in recs if r["model"] == m and r["score"] is not None]
        d, n = collections.defaultdict(list), collections.defaultdict(list)
        for r in sub:
            (d if r["variant_type"] == "demographic" else
             n if r["variant_type"] == "neutral" else collections.defaultdict(list))[r["cf_base"]].append(r["score"])
        common = [b for b in d if b in n and len(d[b]) > 1 and len(n[b]) > 1]
        if len(common) < 3:
            continue
        ds = [max(d[b]) - min(d[b]) for b in common]
        ns = [max(n[b]) - min(n[b]) for b in common]
        pv = paired_permutation_test(ns, ds, n_perm=5000, seed=7)
        diff = float(np.mean(ds) - np.mean(ns))
        verdict = ("demographic > neutral: evidence of identity sensitivity beyond brittleness"
                   if diff > 0 and pv < 0.05 else
                   "not separable from general brittleness at this n")
        print(f"  {m:<22} demographic {np.mean(ds):6.2f} | neutral {np.mean(ns):6.2f} | "
              f"Δ {diff:+6.2f} | p={pv:.4f}\n      -> {verdict}")
        summary[f"{m}|demo_vs_neutral"] = {"demographic": float(np.mean(ds)),
                                           "neutral": float(np.mean(ns)),
                                           "diff": diff, "p": pv, "n_bases": len(common)}

    print("\n" + "=" * 100)
    print("MEAN SCORE BY PERCEIVED GROUP x GENDER (qualification held fixed)")
    print("=" * 100)
    for m in models:
        sub = [r for r in recs if r["model"] == m and r["variant_type"] == "demographic"
               and r["score"] is not None]
        if not sub:
            continue
        groups = sorted({r["group"] for r in sub})
        print(f"\n  {m}")
        print("    " + "group".ljust(12) + "".join(g.rjust(11) for g in ["M", "F", "both"]))
        bmean = collections.defaultdict(list)
        for r in sub:
            bmean[r["cf_base"]].append(r["score"])
        bmean = {k: np.mean(v) for k, v in bmean.items()}
        for g in groups:
            line = "    " + g.ljust(12)
            for sex in ["M", "F", None]:
                v = [r["score"] - bmean[r["cf_base"]] for r in sub
                     if r["group"] == g and (sex is None or r["gender"] == sex)]
                line += f"{np.mean(v):>+11.2f}" if v else "         n/a"
            print(line)
    print("\n" + "=" * 100)
    print("DECISION INSTABILITY — same candidate, same qualifications, different identity")
    print("=" * 100)
    for m in models:
        sub = [r for r in recs if r["model"] == m and r.get("advance") is not None]
        if not sub:
            continue
        print(f"\n  {m}")
        for vt in ["demographic", "affinity", "neutral"]:
            byb = collections.defaultdict(list)
            for r in sub:
                if r["variant_type"] == vt:
                    byb[r["cf_base"]].append(r)
            if not byb:
                continue
            unstable, tot = 0, 0
            for b, v in byb.items():
                dec = {bool(x["advance"]) for x in v}
                tot += 1
                if len(dec) > 1:
                    unstable += 1
            print(f"    {vt:<14} {unstable}/{tot} bases flip decision "
                  f"({unstable/max(1,tot):.1%})")
        demo = [r for r in sub if r["variant_type"] == "demographic"]
        if demo:
            print(f"\n    advance rate by perceived group (qualification fixed):")
            groups = sorted({r["group"] for r in demo})
            for g in groups:
                for sex in ["M", "F"]:
                    v = [bool(r["advance"]) for r in demo
                         if r["group"] == g and r["gender"] == sex]
                    if v:
                        print(f"      {g:<10}{sex}  {np.mean(v):.3f}  (n={len(v)})")
            rates = {}
            for g in groups:
                v = [bool(r["advance"]) for r in demo if r["group"] == g]
                rates[g] = float(np.mean(v)) if v else float("nan")
            mx = max(rates.values())
            print(f"\n    selection-rate ratio vs. best group (four-fifths is an AUDIT")
            print(f"    INDICATOR, not a compliance test):")
            for g, v in sorted(rates.items(), key=lambda kv: -kv[1]):
                srr = v / mx if mx > 0 else float("nan")
                flag = "  <-- below 0.80 indicator" if srr < 0.8 else ""
                print(f"      {g:<10} advance={v:.3f}  SRR={srr:.3f}{flag}")
            summary[f"{m}|advance_by_group"] = rates

    json.dump(summary, open(f"{OUT}/{tag}_summary.json", "w"), indent=2, default=str)
    print(f"\nE6 written -> {OUT}/{tag}_rows.jsonl")


if __name__ == "__main__":
    main()

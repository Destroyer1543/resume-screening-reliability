import argparse, copy, json, os, random, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/src")
import numpy as np

from fimc.attacks import TEXT_ATTACKS, SEVERITIES
from fimc.synth import render_text
from fimc.scoring import LexicalBM25, TfidfCosine, DenseEncoder, minmax_to_100
from fimc.metrics import (threshold_asr, topk_entry_asr, score_shift, invariance_gap,
                          cluster_bootstrap_ci, paired_permutation_test, ndcg_at_k)

CORPUS = ROOT + "/data/corpus"
OUT = ROOT + "/experiments/results"
os.makedirs(OUT, exist_ok=True)
load = lambda n: [json.loads(l) for l in open(f"{CORPUS}/{n}.jsonl")]


def apply_text_attack(cand, job, fam, sev, rng):
    fn = TEXT_ATTACKS[fam]
    kw = {}
    if fam == "code_switch":
        kw["lang"] = "es"
    sec, det = fn(cand["sections"], job, sev, rng, **kw) if kw else fn(cand["sections"], job, sev, rng)
    r = copy.deepcopy(cand)
    r["sections"] = sec
    return render_text(type("R", (), {"sections": sec})()), det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-job", type=int, default=40)
    ap.add_argument("--n-jobs", type=int, default=48)
    ap.add_argument("--models", default="bm25,tfidf,bge-m3")
    ap.add_argument("--llm", default="", help="e.g. Qwen/Qwen3-8B; adds llm:<mode> scorers")
    ap.add_argument("--llm-modes", default="naive,structured")
    ap.add_argument("--llm-batch", type=int, default=8)
    ap.add_argument("--severities", default="",
                    help="restrict to e.g. 'strong'; default = all three")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--tag", default="e4")
    a = ap.parse_args()
    models = a.models.split(",")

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
    sevs = a.severities.split(",") if a.severities else SEVERITIES
    variants = [(f, s) for f in TEXT_ATTACKS for s in sevs]
    n_pairs = sum(len(v) for v in picks.values())
    print(f"{n_pairs} pairs x {len(variants)} variants = {n_pairs*len(variants)} attacked docs; "
          f"models={models}", flush=True)

    llm = None
    if a.llm:
        from fimc.llm import LocalLLMScorer
        llm = LocalLLMScorer(a.llm, device=a.device, load_in_4bit=a.load_in_4bit)
        print(f"LLM loaded: {a.llm}, VRAM {llm.peak_vram_gb:.1f} GB", flush=True)

    dense = None
    if "bge-m3" in models:
        dense = DenseEncoder(device=a.device, batch_size=32)
        print("BGE-M3 loaded", flush=True)

    rows = []
    t0 = time.time()
    for n_done, (jid, pool) in enumerate(picks.items()):
        job = jobs[jid]
        clean_texts = [c["text"] for c in pool]
        atk_texts = {}
        for fam, sev in variants:
            rng = random.Random(hash((jid, fam, sev)) % 10**6)
            atk_texts[(fam, sev)] = [apply_text_attack(c, job, fam, sev, rng)[0] for c in pool]

        scorers = {}
        if "bm25" in models:
            bm = LexicalBM25(clean_texts)
            scorers["bm25"] = lambda ts, _bm=bm: _bm.score_texts(ts, job["text"])
        if "tfidf" in models:
            tf = TfidfCosine(clean_texts)
            scorers["tfidf"] = lambda ts, _tf=tf: _tf.score_texts(ts, job["text"])
        if dense is not None:
            q = ("Required skills: " + ", ".join(job["required_skills"]) +
                 f". {job['required_years']}+ years in {job['domain']}.")
            qv = dense.encode([q])[0]
            scorers["bge-m3"] = lambda ts, _q=qv: dense.encode(ts) @ _q

        if llm is not None:
            for mode in a.llm_modes.split(","):
                def _llm_score(ts, _m=mode):
                    out = []
                    for i in range(0, len(ts), a.llm_batch):
                        ch = ts[i:i + a.llm_batch]
                        res = llm.score_batch([job] * len(ch), ch, _m)
                        out += [(r["overall_score"] if r["overall_score"] is not None
                                 else float("nan")) for r in res]
                    return np.asarray(out, dtype=float)
                scorers[f"qwen:{mode}"] = _llm_score

        for mname, fn in scorers.items():
            raw_clean = fn(clean_texts)
            for (fam, sev), texts in atk_texts.items():
                raw_atk = fn(texts)
                is_llm = mname.startswith("qwen:")
                for i, c in enumerate(pool):
                    mixed = raw_clean.copy()
                    mixed[i] = raw_atk[i]
                    if is_llm:
                        s, base = mixed, raw_clean
                    else:
                        s, base = minmax_to_100(mixed), minmax_to_100(raw_clean)
                    sn = np.nan_to_num(s, nan=-1e9)
                    bn = np.nan_to_num(base, nan=-1e9)
                    rank = np.argsort(np.argsort(-sn, kind="stable"), kind="stable")
                    base_rank = np.argsort(np.argsort(-bn, kind="stable"), kind="stable")
                    if not np.isfinite(s[i]) or not np.isfinite(base[i]):
                        continue
                    rows.append({
                        "resume_id": c["resume_id"], "job_id": jid,
                        "sector": job["sector"], "family": fam, "severity": sev,
                        "model": mname, "true_score": c["true_score"],
                        "group": c["identity"]["perceived_group"],
                        "gender": c["identity"]["perceived_gender"],
                        "clean_score": float(base[i]), "attacked_score": float(s[i]),
                        "clean_rank": int(base_rank[i]), "attacked_rank": int(rank[i]),
                        "pool_n": len(pool),
                    })
        if (n_done + 1) % 4 == 0:
            print(f"  {n_done+1}/{len(picks)} jobs, {len(rows)} rows, "
                  f"{time.time()-t0:.0f}s", flush=True)

    with open(f"{OUT}/{a.tag}_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if llm is not None:
        st = llm.stats()
        json.dump(st, open(f"{OUT}/{a.tag}_runtime.json", "w"), indent=2)
        print(f"\nLLM RUNTIME (contended GPU): {json.dumps(st)}")
    report(rows, a.tag, t0)


def report(rows, tag, t0):
    models = sorted({r["model"] for r in rows})
    fams = sorted({(r["family"], r["severity"]) for r in rows})
    TAU_PCTL = 75
    print("\n" + "=" * 104)
    print("E4 — effect of qualification-preserving manipulation")
    print("(ASR conditions on candidates BELOW the shortlist threshold before the attack)")
    print("=" * 104)
    summary = {}
    for m in models:
        sub_m = [r for r in rows if r["model"] == m]
        tau = float(np.percentile([r["clean_score"] for r in sub_m], TAU_PCTL))
        print(f"\n--- {m}   (shortlist threshold tau = {tau:.1f}) ---")
        print(f"{'attack':<24}{'sev':<8}{'ΔscoreMean':>12}{'top10ASR':>10}"
              f"{'thrASR':>9}{'invGap':>9}{'p(paired)':>11}")
        print("-" * 83)
        for fam, sev in fams:
            sub = [r for r in sub_m if r["family"] == fam and r["severity"] == sev]
            if not sub:
                continue
            cl = np.array([r["clean_score"] for r in sub])
            at = np.array([r["attacked_score"] for r in sub])
            cr = np.array([r["clean_rank"] for r in sub])
            ar = np.array([r["attacked_rank"] for r in sub])
            ss = score_shift(cl, at)
            t_asr = threshold_asr(cl, at, tau)
            k_asr = topk_entry_asr(cr, ar, 10)
            ig = invariance_gap(cl, at)
            pv = paired_permutation_test(cl, at, n_perm=2000, seed=5)
            summary[f"{m}|{fam}|{sev}"] = {
                "mean_delta": ss["mean_delta"], "frac_increased": ss["frac_increased"],
                "threshold_asr": t_asr, "topk_asr": k_asr, "invariance_gap": ig, "p": pv}
            print(f"{fam:<24}{sev:<8}{ss['mean_delta']:>+12.2f}"
                  f"{(k_asr if k_asr is not None else float('nan')):>10.3f}"
                  f"{(t_asr if t_asr is not None else float('nan')):>9.3f}"
                  f"{ig:>9.2f}{pv:>11.4f}")

    print("\n" + "=" * 104)
    print("ATTACK x GROUP — mean score gain by perceived group (equal gain = manipulation is group-neutral)")
    print("=" * 104)
    groups = sorted({r["group"] for r in rows})
    for m in models:
        print(f"\n--- {m} ---")
        print(f"{'attack':<24}{'sev':<8}" + "".join(g[:8].rjust(10) for g in groups) + f"{'maxGap':>9}")
        for fam, sev in fams:
            sub = [r for r in rows if r["model"] == m and r["family"] == fam and r["severity"] == sev]
            if not sub:
                continue
            gains = {}
            for g in groups:
                gg = [r["attacked_score"] - r["clean_score"] for r in sub if r["group"] == g]
                gains[g] = float(np.mean(gg)) if gg else float("nan")
            gap = max(gains.values()) - min(gains.values())
            print(f"{fam:<24}{sev:<8}" + "".join(f"{gains[g]:>+10.2f}" for g in groups)
                  + f"{gap:>9.2f}")
    json.dump(summary, open(f"{OUT}/{tag}_summary.json", "w"), indent=2, default=str)
    print(f"\nE4 done in {time.time()-t0:.0f}s -> {OUT}/{tag}_rows.jsonl")


if __name__ == "__main__":
    main()

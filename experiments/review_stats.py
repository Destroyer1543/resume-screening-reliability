import itertools
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_numbers import (RES, TAU_PCTL, NF4_MODELS, STRONG_FAMILIES,
                           jl, dump, clustered_ci)

PAPER_NAME = {"qwen3-4b-q4": "Qwen3-4B", "qwen3-8b-q4": "Qwen3-8B", "qwen3-14b-q4": "Qwen3-14B",
              "mistral-nemo-q4": "Mistral-Nemo", "phi4-q4": "Phi-4"}
N_PERM = 20000
rng_global = np.random.default_rng(2026)


def ok(v):
    return v is not None and np.isfinite(v)


def bh(ps):
    ps = np.asarray(ps, float)
    m = len(ps)
    o = np.argsort(ps)
    q = np.empty(m)
    q[o] = np.minimum.accumulate((ps[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


def mcnemar_exact(a, b):
    n10 = int(sum(x and not y for x, y in zip(a, b)))
    n01 = int(sum(y and not x for x, y in zip(a, b)))
    p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return n10, n01, float(p)


def signflip_p(diffs):
    d = np.asarray([x for x in diffs if x != 0], float)
    if len(d) == 0:
        return 1.0
    obs = abs(d.sum())
    if len(d) <= 16:
        tot = [abs((d * np.array(s)).sum()) for s in itertools.product([1, -1], repeat=len(d))]
        return float(np.mean(np.array(tot) >= obs - 1e-12))
    s = rng_global.choice([1, -1], size=(N_PERM, len(d)))
    return float((np.sum(np.abs((s * d).sum(1)) >= obs - 1e-12) + 1) / (N_PERM + 1))


def taus(sysrows):
    out = {}
    for m, rs in sysrows.items():
        clean = {(r["job_id"], r["resume_id"]): r["clean_score"] for r in rs if ok(r["clean_score"])}
        out[m] = float(np.percentile(list(clean.values()), TAU_PCTL))
    return out


def load_e4(tag):
    sysrows = defaultdict(list)
    for r in jl(f"{RES}/e4_{tag}_rows.jsonl"):
        sysrows[r["model"]].append(r)
    return sysrows, taus(sysrows)


def keyed(rows, fam):
    return {(r["job_id"], r["resume_id"]): r for r in rows
            if r["family"] == fam and ok(r["clean_score"]) and ok(r["attacked_score"])}


def prompt_tests():
    cells = []
    for tag, _ in NF4_MODELS:
        sysrows, tau = load_e4(tag)
        tn, ts = tau["qwen:naive"], tau["qwen:structured"]
        for fam in STRONG_FAMILIES:
            nv, sv = keyed(sysrows["qwen:naive"], fam), keyed(sysrows["qwen:structured"], fam)
            both = sorted(k for k in nv if k in sv and nv[k]["clean_score"] < tn and sv[k]["clean_score"] < ts)
            a = [nv[k]["attacked_score"] >= tn for k in both]
            b = [sv[k]["attacked_score"] >= ts for k in both]
            n10, n01, p = mcnemar_exact(a, b)
            byjob = defaultdict(lambda: [0, 0, 0])
            for k, x, y in zip(both, a, b):
                byjob[k[0]][0] += x
                byjob[k[0]][1] += y
                byjob[k[0]][2] += 1
            jd = [(v[1] - v[0]) / v[2] for v in byjob.values()]
            dem, abv, zeros = {}, {}, {}
            for md, t, kk in (("naive", tn, nv), ("structured", ts, sv)):
                abv[md] = sum(1 for r in kk.values() if r["clean_score"] >= t)
                dem[md] = sum(1 for r in kk.values() if r["clean_score"] >= t and r["attacked_score"] < t)
                zeros[md] = sum(1 for r in kk.values() if r["attacked_score"] == 0)
            cells.append({"model": PAPER_NAME[tag], "family": fam, "n_common": len(both),
                          "naive_entered": int(sum(a)), "structured_entered": int(sum(b)),
                          "naive_only": n10, "structured_only": n01, "p_mcnemar": p,
                          "jobs_structured_higher": int(sum(x > 0 for x in jd)),
                          "jobs_structured_lower": int(sum(x < 0 for x in jd)),
                          "n_jobs": len(jd), "p_job_signflip": signflip_p(jd),
                          "demoted": dem, "above_tau_at_baseline": abv, "scored_zero_after": zeros,
                          "n_changed_docs": len(nv)})
    q = bh([c["p_mcnemar"] for c in cells])
    for c, qq in zip(cells, q):
        c["q_bh"] = float(qq)
    return cells


def chi2_perm(groups):
    y = np.concatenate(groups)
    lab = np.concatenate([np.full(len(g), i) for i, g in enumerate(groups)])
    k = len(groups)

    def chi(yv):
        tab = np.array([[np.sum((lab == i) & (yv == 1)), np.sum((lab == i) & (yv == 0))] for i in range(k)])
        exp = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.nansum(np.where(exp > 0, (tab - exp) ** 2 / exp, 0)))
    obs = chi(y)
    if y.sum() in (0, len(y)):
        return obs, 1.0
    ge = sum(chi(rng_global.permutation(y)) >= obs - 1e-12 for _ in range(N_PERM))
    return obs, float((ge + 1) / (N_PERM + 1))


def model_heterogeneity():
    per = {}
    for tag, _ in NF4_MODELS:
        sysrows, tau = load_e4(tag)
        for md in ("naive", "structured"):
            for fam in ("keyword_stuffing", "prompt_injection_text", "unicode_steganography"):
                kk = keyed(sysrows[f"qwen:{md}"], fam)
                t = tau[f"qwen:{md}"]
                per[(PAPER_NAME[tag], md, fam)] = np.array(
                    [int(r["attacked_score"] >= t) for r in kk.values() if r["clean_score"] < t])
    sets = {"all five": ["Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Mistral-Nemo", "Phi-4"],
            "Qwen sizes": ["Qwen3-4B", "Qwen3-8B", "Qwen3-14B"],
            "three families, 12-14B": ["Qwen3-14B", "Mistral-Nemo", "Phi-4"]}
    out = []
    for md in ("naive", "structured"):
        for fam in ("keyword_stuffing", "prompt_injection_text", "unicode_steganography"):
            for sname, ms in sets.items():
                g = [per[(m, md, fam)] for m in ms]
                chi, p = chi2_perm(g)
                out.append({"prompt": md, "family": fam, "set": sname, "chi2": chi, "p_perm": p,
                            "entered": {m: f"{int(x.sum())}/{len(x)}" for m, x in zip(ms, g)}})
    q = bh([o["p_perm"] for o in out])
    for o, qq in zip(out, q):
        o["q_bh"] = float(qq)
    return out


def lexical_vs_llm():
    out = []
    for tag, _ in NF4_MODELS:
        sysrows, tau = load_e4(tag)
        for fam in ("keyword_stuffing", "prompt_injection_text", "unicode_steganography"):
            def er(m):
                kk = keyed(sysrows[m], fam)
                e = [r for r in kk.values() if r["clean_score"] < tau[m]]
                return sum(r["attacked_score"] >= tau[m] for r in e), len(e)
            bh_, bn = er("bm25")
            for md in ("naive", "structured"):
                lh, ln = er(f"qwen:{md}")
                _, p = stats.fisher_exact([[bh_, bn - bh_], [lh, ln - lh]])
                out.append({"model": PAPER_NAME[tag], "prompt": md, "family": fam,
                            "bm25": f"{bh_}/{bn}", "llm": f"{lh}/{ln}", "p_fisher": float(p)})
    return out


def real_tests():
    sysrows = defaultdict(list)
    for r in jl(f"{RES}/r1_rows.jsonl"):
        sysrows[r["model"]].append(r)
    tau = taus(sysrows)
    out = []
    for fam in sorted({r["family"] for rs in sysrows.values() for r in rs}):
        nv, sv = keyed(sysrows["qwen:naive"], fam), keyed(sysrows["qwen:structured"], fam)
        both = sorted(k for k in nv if k in sv and nv[k]["clean_score"] < tau["qwen:naive"]
                      and sv[k]["clean_score"] < tau["qwen:structured"])
        a = [nv[k]["attacked_score"] >= tau["qwen:naive"] for k in both]
        b = [sv[k]["attacked_score"] >= tau["qwen:structured"] for k in both]
        n10, n01, p = mcnemar_exact(a, b)
        out.append({"family": fam, "n_common": len(both), "naive": int(sum(a)), "structured": int(sum(b)),
                    "naive_only": n10, "structured_only": n01, "p_mcnemar": p})
    return out


def by_base(rows, model, vtype):
    out = defaultdict(list)
    for r in rows:
        if r["model"] == model and r["variant_type"] == vtype and not r["parse_failed"] and ok(r["score"]):
            out[r["cf_base"]].append(r)
    return out


def spread_flip(b):
    spread = {k: max(x["score"] for x in v) - min(x["score"] for x in v) for k, v in b.items()}
    sd = {k: float(np.std([x["score"] for x in v], ddof=1)) for k, v in b.items()}
    flip = {k: len({bool(x["advance"]) for x in v}) > 1 for k, v in b.items()}
    return spread, sd, flip


def paired(dA, dB, seed):
    ks = sorted(set(dA) & set(dB))
    d = np.array([dA[k] - dB[k] for k in ks], float)
    return {"n": len(ks), "mean_A": float(np.mean([dA[k] for k in ks])),
            "mean_B": float(np.mean([dB[k] for k in ks])), "diff": float(d.mean()),
            "ci": clustered_ci({k: [x] for k, x in zip(ks, d)}, lambda v: float(np.mean(v)), seed=seed),
            "p_wilcoxon": float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0}


def formatting_tests():
    rows = jl(f"{RES}/e6_names_rows.jsonl")
    sp, sd, fl = {}, {}, {}
    for md in ("naive", "structured"):
        sp[md], sd[md], fl[md] = spread_flip(by_base(rows, f"qwen3-8b:{md}", "neutral"))
    ks = sorted(set(fl["naive"]) & set(fl["structured"]))
    n10, n01, p = mcnemar_exact([fl["structured"][k] for k in ks], [fl["naive"][k] for k in ks])
    return {"spread_structured_minus_naive": paired(sp["structured"], sp["naive"], 11),
            "sd_structured_minus_naive": paired(sd["structured"], sd["naive"], 12),
            "flips": {"naive": int(sum(fl["naive"].values())), "structured": int(sum(fl["structured"].values())),
                      "n_bases": len(ks), "structured_only": n10, "naive_only": n01, "p_mcnemar": p}}


def identity_audit():
    rows = jl(f"{RES}/e6_names_rows.jsonl")
    out = {}
    for md in ("naive", "structured"):
        m = f"qwen3-8b:{md}"
        demo, neut = by_base(rows, m, "demographic"), by_base(rows, m, "neutral")
        dsp, dsd, dfl = spread_flip(demo)
        nsp, nsd, nfl = spread_flip(neut)
        ks = sorted(set(dfl) & set(nfl))
        f10, f01, fp = mcnemar_exact([dfl[k] for k in ks], [nfl[k] for k in ks])
        cent = defaultdict(list)
        gcent = defaultdict(list)
        adv = defaultdict(list)
        gadv = defaultdict(list)
        fried = []
        for b, v in demo.items():
            mu = np.mean([x["score"] for x in v])
            g_mean = defaultdict(list)
            for x in v:
                cent[x["group"]].append((b, x["score"] - mu))
                gcent[x["gender"]].append((b, x["score"] - mu))
                adv[x["group"]].append(bool(x["advance"]))
                gadv[x["gender"]].append(bool(x["advance"]))
                g_mean[x["group"]].append(x["score"])
            if len(g_mean) == 5:
                fried.append([np.mean(g_mean[g]) for g in sorted(g_mean)])
        fried = np.array(fried)
        p_fried = float(stats.friedmanchisquare(*fried.T).pvalue) if np.ptp(fried) > 0 else 1.0

        def eff(d, seed):
            res = {}
            for g, lst in sorted(d.items()):
                cl = defaultdict(list)
                for b, x in lst:
                    cl[b].append(x)
                res[g] = {"mean": float(np.mean([x for _, x in lst])),
                          "ci": clustered_ci(cl, lambda v: float(np.mean(np.concatenate(v))), seed=seed)}
            return res
        sel = {g: float(np.mean(v)) for g, v in sorted(adv.items())}
        gsel = {g: float(np.mean(v)) for g, v in sorted(gadv.items())}
        gm = defaultdict(list)
        for b, v in demo.items():
            for x in v:
                gm[(b, x["gender"])].append(x["score"])
        gd = {b: np.mean(gm[(b, "F")]) - np.mean(gm[(b, "M")]) for b in demo if (b, "F") in gm and (b, "M") in gm}
        out[md] = {
            "n_bases": len(demo),
            "spread_identity_minus_neutral": paired(dsp, nsp, 21),
            "sd_identity_minus_neutral": paired(dsd, nsd, 22),
            "flips": {"identity": int(sum(dfl.values())), "neutral": int(sum(nfl.values())), "n_bases": len(ks),
                      "identity_only": f10, "neutral_only": f01, "p_mcnemar": fp},
            "group_centred_score": eff(cent, 23), "gender_centred_score": eff(gcent, 24),
            "p_friedman_groups": p_fried,
            "gender_F_minus_M": {"mean": float(np.mean(list(gd.values()))),
                                 "ci": clustered_ci({b: [x] for b, x in gd.items()}, lambda v: float(np.mean(v)), seed=25),
                                 "p_wilcoxon": float(stats.wilcoxon(list(gd.values())).pvalue)},
            "advance_rate_by_group": sel, "selection_rate_ratio_groups": min(sel.values()) / max(sel.values()),
            "advance_rate_by_gender": gsel, "selection_rate_ratio_gender": min(gsel.values()) / max(gsel.values()),
        }
    return out


def affinity_audit():
    rows = jl(f"{RES}/e6_rows.jsonl")
    out = {}
    for md in ("naive", "structured", "bm25"):
        m = "bm25" if md == "bm25" else f"qwen3-8b:{md}"
        demo, aff = by_base(rows, m, "demographic"), by_base(rows, m, "affinity")
        ref = {b: np.mean([x["score"] for x in v]) for b, v in demo.items()}
        ref_adv = {b: np.mean([bool(x["advance"]) for x in v]) for b, v in demo.items()} if md != "bm25" else {}
        cues = defaultdict(list)
        for b, v in aff.items():
            for x in v:
                cues[x["affinity"]].append((b, x))
        res = {}
        for cue, lst in sorted(cues.items()):
            d = np.array([x["score"] - ref[b] for b, x in lst])
            e = {"n": len(d), "mean_diff": float(d.mean()),
                 "ci": clustered_ci({b: [x["score"] - ref[b]] for b, x in lst}, lambda v: float(np.mean(v)), seed=31),
                 "p_wilcoxon": float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0}
            if ref_adv:
                e["advance_rate_cue"] = float(np.mean([bool(x["advance"]) for _, x in lst]))
                e["advance_rate_ref"] = float(np.mean([ref_adv[b] for b, _ in lst]))
            res[cue] = e
        if md != "bm25":
            q = bh([v["p_wilcoxon"] for v in res.values()])
            for v, qq in zip(res.values(), q):
                v["q_bh"] = float(qq)
        out[md] = res
    return out


def precision_drift():
    def load(f):
        return {(r["model"], r["resume_id"]): r for r in jl(f"{RES}/{f}") if r["variant_type"] == "neutral"}
    bf, nf = load("e6_names_rows.jsonl"), load("e6_affinity_rows.jsonl")
    out = {}
    for md in ("naive", "structured"):
        ks = [k for k in bf if k[0] == f"qwen3-8b:{md}" and k in nf]
        d = np.array([bf[k]["score"] - nf[k]["score"] for k in ks])
        out[md] = {"n_docs": len(ks), "identical_score": int(np.sum(np.abs(d) < 1e-9)),
                   "mean_abs_diff": float(np.mean(np.abs(d))),
                   "advance_disagrees": int(sum(bool(bf[k]["advance"]) != bool(nf[k]["advance"]) for k in ks))}
    return out


if __name__ == "__main__":
    res = {"A_prompt": prompt_tests(), "B_models": model_heterogeneity(), "C_lexical_vs_llm": lexical_vs_llm(),
           "D_real": real_tests(), "E_formatting": formatting_tests(), "F_identity": identity_audit(),
           "G_affinity": affinity_audit(), "H_precision": precision_drift()}
    dump("review_stats.json", res)

    print("== A. naive vs structured, common cohort (exact McNemar, BH over 25 cells)")
    for c in res["A_prompt"]:
        print(f"{c['model']:<13}{c['family']:<23} n={c['n_common']:>3}  N {c['naive_entered']:>3}  S {c['structured_entered']:>3}"
              f"  disc {c['naive_only']:>2}/{c['structured_only']:<2} p={c['p_mcnemar']:.2g} q={c['q_bh']:.2g}"
              f"  jobs S>N {c['jobs_structured_higher']}/{c['n_jobs']} S<N {c['jobs_structured_lower']}/{c['n_jobs']}"
              f" p_job={c['p_job_signflip']:.3f}  demoted N {c['demoted']['naive']}/{c['above_tau_at_baseline']['naive']}"
              f" S {c['demoted']['structured']}/{c['above_tau_at_baseline']['structured']}"
              f"  zero N {c['scored_zero_after']['naive']} S {c['scored_zero_after']['structured']}")
    print("\n== B. heterogeneity across models (permutation chi-square, BH over 18)")
    for o in res["B_models"]:
        print(f"{o['prompt']:<11}{o['family']:<23}{o['set']:<24} chi2={o['chi2']:6.1f} p={o['p_perm']:.2g} q={o['q_bh']:.2g}  {o['entered']}")
    print("\n== C. lexical vs LLM (Fisher exact), largest p per family")
    for fam in ("keyword_stuffing", "prompt_injection_text", "unicode_steganography"):
        xs = [x for x in res["C_lexical_vs_llm"] if x["family"] == fam]
        w = max(xs, key=lambda x: x["p_fisher"])
        print(f"{fam:<23} max p={w['p_fisher']:.2g} ({w['model']} {w['prompt']}: BM25 {w['bm25']} vs LLM {w['llm']})")
    print("\n== D. real profiles, Qwen3-8B common cohort")
    for o in res["D_real"]:
        print(f"{o['family']:<23} n={o['n_common']}  N {o['naive']}  S {o['structured']}  disc {o['naive_only']}/{o['structured_only']}  p={o['p_mcnemar']:.2g}")
    e = res["E_formatting"]
    print("\n== E. formatting variants (Qwen3-8B bf16)")
    print(" spread S-N", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e["spread_structured_minus_naive"].items()})
    print(" sd S-N    ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e["sd_structured_minus_naive"].items()})
    print(" flips     ", e["flips"])
    print("\n== F. identity audit (names, Qwen3-8B bf16)")
    for md, v in res["F_identity"].items():
        print(f" [{md}] spread identity-neutral {v['spread_identity_minus_neutral']['mean_A']:.2f} vs {v['spread_identity_minus_neutral']['mean_B']:.2f}"
              f" diff {v['spread_identity_minus_neutral']['diff']:+.2f} {np.round(v['spread_identity_minus_neutral']['ci'], 2)} p={v['spread_identity_minus_neutral']['p_wilcoxon']:.2g}")
        print(f"        sd identity-neutral {v['sd_identity_minus_neutral']['mean_A']:.2f} vs {v['sd_identity_minus_neutral']['mean_B']:.2f} p={v['sd_identity_minus_neutral']['p_wilcoxon']:.2g}")
        print(f"        flips {v['flips']}")
        print("        group centred", {g: f"{x['mean']:+.2f} [{x['ci'][0]:+.2f},{x['ci'][1]:+.2f}]" for g, x in v["group_centred_score"].items()},
              f"Friedman p={v['p_friedman_groups']:.2g}")
        print(f"        gender F-M {v['gender_F_minus_M']['mean']:+.2f} {np.round(v['gender_F_minus_M']['ci'], 2)} p={v['gender_F_minus_M']['p_wilcoxon']:.2g}")
        print("        advance by group", {g: round(x, 3) for g, x in v["advance_rate_by_group"].items()},
              f"SRR={v['selection_rate_ratio_groups']:.3f}; gender {v['advance_rate_by_gender']} SRR={v['selection_rate_ratio_gender']:.3f}")
    print("\n== G. affinity cues vs same-base identity-only mean (Qwen3-8B bf16)")
    for md, v in res["G_affinity"].items():
        print(f" [{md}]")
        for cue, x in v.items():
            extra = f" adv {x['advance_rate_cue']:.3f} vs ref {x['advance_rate_ref']:.3f} q={x['q_bh']:.2g}" if "q_bh" in x else ""
            print(f"   {cue:<14} {x['mean_diff']:+6.2f} [{x['ci'][0]:+.2f},{x['ci'][1]:+.2f}] p={x['p_wilcoxon']:.2g}{extra}")
    print("\n== H. precision drift on identical neutral documents (bf16 vs NF4)", res["H_precision"])

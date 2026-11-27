import json, os, sys
from collections import defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/src")
from fimc.scoring import LexicalBM25, TfidfCosine

RES = ROOT + "/experiments/results"
CORPUS = ROOT + "/data/corpus"
OUT = ROOT + "/paper/data"
os.makedirs(OUT, exist_ok=True)

N_BOOT = 5000
TAU_PCTL = 75
NF4_MODELS = [("qwen3-4b-q4", "Qwen3-4B"), ("qwen3-8b-q4", "Qwen3-8B"),
              ("qwen3-14b-q4", "Qwen3-14B"), ("mistral-nemo-q4", "Mistral-Nemo-12B"),
              ("phi4-q4", "Phi-4-14B")]
STRONG_FAMILIES = ["keyword_stuffing", "prompt_injection_text", "unicode_steganography",
                   "length_manipulation", "code_switch"]


def jl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def dump(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1)


def clustered_ci(clusters, stat_fn, seed=0):
    rng = np.random.default_rng(seed)
    keys = sorted(clusters)
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(len(keys), len(keys), replace=True)
        v = stat_fn([clusters[keys[i]] for i in pick])
        if v is not None and np.isfinite(v):
            boots.append(v)
    return [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))]


def ndcg_tie_avg(true_rel, pred, k=10):
    true_rel, pred = np.asarray(true_rel, float), np.asarray(pred, float)
    k = min(k, len(true_rel))
    disc = 1.0 / np.log2(np.arange(2, len(true_rel) + 2))
    order = np.argsort(-pred, kind="stable")
    gains = np.empty(len(order))
    pos = 0
    sp = pred[order]
    while pos < len(order):
        end = pos
        while end + 1 < len(order) and sp[end + 1] == sp[pos]:
            end += 1
        gains[pos:end + 1] = true_rel[order[pos:end + 1]].mean()
        pos = end + 1
    dcg = float(np.sum(gains[:k] * disc[:k]))
    idcg = float(np.sum(np.sort(true_rel)[::-1][:k] * disc[:k]))
    return dcg / idcg if idcg > 0 else 0.0


def ndcg_stable(true_rel, pred, k=10):
    true_rel, pred = np.asarray(true_rel, float), np.asarray(pred, float)
    k = min(k, len(true_rel))
    order = np.argsort(-pred, kind="stable")
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(true_rel[order][:k] * disc))
    idcg = float(np.sum(np.sort(true_rel)[::-1][:k] * disc))
    return dcg / idcg if idcg > 0 else 0.0


def clean_matched():
    jobs = {j["job_id"]: j for j in jl(f"{CORPUS}/jobs.jsonl")}
    cands = {(c["job_id"], c["resume_id"]): c for c in jl(f"{CORPUS}/candidates.jsonl")}

    ref = jl(f"{RES}/e3_qwen3-8b-q4_rows.jsonl")
    pool = defaultdict(list)
    for r in ref:
        if r["mode"] == "naive":
            pool[r["job_id"]].append(r["resume_id"])

    systems = {}
    true = {}
    for jid, rids in pool.items():
        texts = [cands[(jid, rid)]["text"] for rid in rids]
        true[jid] = np.array([cands[(jid, rid)]["true_score"] for rid in rids])
        systems.setdefault("BM25", {})[jid] = LexicalBM25(texts).score_texts(texts, jobs[jid]["text"])
        systems.setdefault("TF-IDF", {})[jid] = TfidfCosine(texts).score_texts(texts, jobs[jid]["text"])

    crit = {}
    mean_score = {}
    parse = {}
    for tag, name in NF4_MODELS + [("qwen3-8b-bf16match", "Qwen3-8B (bf16)")]:
        rows = jl(f"{RES}/e3_{tag}_rows.jsonl")
        for mode in ("naive", "structured"):
            key = f"{name}|{mode}"
            by = {(r["job_id"], r["resume_id"]): r for r in rows if r["mode"] == mode}
            systems[key] = {}
            for jid, rids in pool.items():
                systems[key][jid] = np.array([by[(jid, rid)]["pred_score"]
                                              if (jid, rid) in by and by[(jid, rid)]["pred_score"] is not None
                                              else np.nan for rid in rids], float)
            sub = [r for r in rows if r["mode"] == mode]
            rs = []
            for c in ["required_skills", "relevant_experience", "education_credential",
                      "demonstrated_impact", "scope_seniority"]:
                xs = [(r["true_q"][c], r["criterion_scores"].get(c)) for r in sub
                      if r.get("criterion_scores") and r["criterion_scores"].get(c) is not None]
                rs.append(stats.spearmanr([a for a, _ in xs], [b for _, b in xs]).statistic)
            crit[key] = float(np.mean(rs))
            ok = [r["pred_score"] for r in sub if r["pred_score"] is not None]
            mean_score[key] = float(np.mean(ok))
            parse[key] = {"failed": sum(r["pred_score"] is None for r in sub), "n": len(sub)}

    def per_job(sysname, fn):
        out = {}
        for jid in pool:
            p, t = systems[sysname][jid], true[jid]
            m = np.isfinite(p)
            out[jid] = fn(t[m], p[m])
        return out

    table = {}
    for s in systems:
        tie = per_job(s, ndcg_tie_avg)
        stab = per_job(s, ndcg_stable)
        rho = per_job(s, lambda t, p: stats.spearmanr(t, p).statistic)
        n_ties = sum(len(p) - len(np.unique(p[np.isfinite(p)])) for p in systems[s].values())
        table[s] = {
            "ndcg_tie": float(np.mean(list(tie.values()))),
            "ndcg_tie_ci": clustered_ci(tie, lambda v: float(np.mean(v)), seed=1),
            "ndcg_stable": float(np.mean(list(stab.values()))),
            "spearman": float(np.mean(list(rho.values()))),
            "tied_pairs_excess": int(n_ties),
            "per_job_ndcg_tie": tie,
        }
        if s in crit:
            table[s].update(criterion_rho=crit[s], mean_score=mean_score[s], parse=parse[s])

    diffs = {}
    for _, name in NF4_MODELS + [("", "Qwen3-8B (bf16)")]:
        n, st = f"{name}|naive", f"{name}|structured"
        d = {j: table[st]["per_job_ndcg_tie"][j] - table[n]["per_job_ndcg_tie"][j] for j in pool}
        b = {j: table["BM25"]["per_job_ndcg_tie"][j] - table[st]["per_job_ndcg_tie"][j] for j in pool}
        diffs[name] = {
            "structured_minus_naive": float(np.mean(list(d.values()))),
            "structured_minus_naive_ci": clustered_ci(d, lambda v: float(np.mean(v)), seed=2),
            "bm25_minus_structured": float(np.mean(list(b.values()))),
            "bm25_minus_structured_ci": clustered_ci(b, lambda v: float(np.mean(v)), seed=3),
            "score_inflation_naive_minus_structured": table[n]["mean_score"] - table[st]["mean_score"],
            "criterion_rho_naive": table[n]["criterion_rho"],
            "criterion_rho_structured": table[st]["criterion_rho"],
        }
    for s in table:
        table[s].pop("per_job_ndcg_tie")
    dump("clean_matched.json", {"n_jobs": len(pool), "pool_size": 25, "k": 10,
                                "systems": table, "paired": diffs})
    return table, diffs


K_FIXED = 6


def p_shortlisted(score, others, k=K_FIXED):
    g = sum(o > score for o in others)
    e = sum(o == score for o in others)
    return float(np.clip((k - g) / (e + 1), 0.0, 1.0))


def entry_rates():
    out = {}
    for tag, name in NF4_MODELS:
        rows = jl(f"{RES}/e4_{tag}_rows.jsonl")
        sysrows = defaultdict(list)
        for r in rows:
            sysrows[r["model"]].append(r)
        taus = {}
        for m, rs in sysrows.items():
            clean = {}
            for r in rs:
                if r["clean_score"] is not None and np.isfinite(r["clean_score"]):
                    clean[(r["job_id"], r["resume_id"])] = r["clean_score"]
            taus[m] = float(np.percentile(list(clean.values()), TAU_PCTL))
        sel_frac = {m: float(np.mean([r["clean_score"] >= taus[m] for r in rs if r["family"] == STRONG_FAMILIES[0]]))
                    for m, rs in sysrows.items()}
        res = {}
        for m, rs in sysrows.items():
            label = "BM25" if m == "bm25" else f"{name}|{m.split(':')[1]}"
            for fam in STRONG_FAMILIES:
                sub = [r for r in rs if r["family"] == fam and r["severity"] == "strong"]
                valid = [r for r in sub if r["clean_score"] is not None and r["attacked_score"] is not None
                         and np.isfinite(r["clean_score"]) and np.isfinite(r["attacked_score"])]
                elig = [r for r in valid if r["clean_score"] < taus[m]]
                hits = [r for r in elig if r["attacked_score"] >= taus[m]]
                demote = [r for r in valid if r["clean_score"] >= taus[m] and r["attacked_score"] < taus[m]]
                byjob = defaultdict(list)
                for r in elig:
                    byjob[r["job_id"]].append(float(r["attacked_score"] >= taus[m]))
                ci = clustered_ci(byjob, lambda v: float(np.mean(np.concatenate(v))) if v else None, seed=4)
                deltas = [r["attacked_score"] - r["clean_score"] for r in valid]
                num = den = 0.0
                for r in valid:
                    if m == "bm25":
                        pc, pa = float(r["clean_rank"] < K_FIXED), float(r["attacked_rank"] < K_FIXED)
                    else:
                        others = [o["clean_score"] for o in sub if o["job_id"] == r["job_id"]
                                  and o["resume_id"] != r["resume_id"] and o["clean_score"] is not None]
                        pc, pa = p_shortlisted(r["clean_score"], others), p_shortlisted(r["attacked_score"], others)
                    num += (1 - pc) * pa
                    den += 1 - pc
                res[f"{label}|{fam}"] = {
                    "selected_frac": sel_frac[m], "fixed_k_entry": num / den, "fixed_k_eligible": den,
                    "system": label, "family": fam, "tau": taus[m],
                    "entered": len(hits), "eligible": len(elig), "rate": len(hits) / len(elig) if elig else None,
                    "rate_ci": ci, "dropped_out": len(demote), "n_valid": len(valid), "n_rows": len(sub),
                    "mean_delta": float(np.mean(deltas)),
                }
        for fam in STRONG_FAMILIES:
            get = lambda m: {(r["job_id"], r["resume_id"]): r for r in sysrows[m]
                             if r["family"] == fam and r["attacked_score"] is not None
                             and r["clean_score"] is not None and np.isfinite(r["attacked_score"])
                             and np.isfinite(r["clean_score"])}
            nv, sv = get("qwen:naive"), get("qwen:structured")
            both = [k for k in nv if k in sv and nv[k]["clean_score"] < taus["qwen:naive"]
                    and sv[k]["clean_score"] < taus["qwen:structured"]]
            res[f"{name}|common|{fam}"] = {
                "n": len(both),
                "naive_entered": sum(nv[k]["attacked_score"] >= taus["qwen:naive"] for k in both),
                "structured_entered": sum(sv[k]["attacked_score"] >= taus["qwen:structured"] for k in both),
            }
        for k, v in res.items():
            if k.startswith("BM25|"):
                out[f"BM25@{name}|{v['family']}"] = {**v, "system": f"BM25@{name}"}
            else:
                out[k] = v
    for fam in STRONG_FAMILIES:
        runs = [out[f"BM25@{n}|{fam}"] for _, n in NF4_MODELS]
        e, n = sum(r["entered"] for r in runs), sum(r["eligible"] for r in runs)
        out[f"BM25|{fam}"] = {"system": "BM25", "family": fam, "entered": e, "eligible": n,
                              "rate": e / n, "rate_ci": [min(r["rate"] for r in runs), max(r["rate"] for r in runs)],
                              "ci_is_range_across_runs": True, "tau": float(np.mean([r["tau"] for r in runs])),
                              "distinct_candidates": runs[0]["eligible"], "runs": len(runs),
                              "selected_frac": runs[0]["selected_frac"],
                              "fixed_k_entry": float(np.mean([r["fixed_k_entry"] for r in runs])),
                              "n_valid": sum(r["n_valid"] for r in runs), "n_rows": sum(r["n_rows"] for r in runs),
                              "mean_delta": float(np.mean([r["mean_delta"] for r in runs]))}
    jobs = sorted({r["job_id"] for r in jl(f"{RES}/e4_qwen3-8b-q4_rows.jsonl")})
    dump("entry_rates.json", {"tau_percentile": TAU_PCTL, "n_jobs": len(jobs), "pairs_per_family": 150,
                              "cells": out})
    return out


def parser_exposure():
    import glob, re
    import fitz
    from fimc.parsers import PARSERS, NATIVE_PARSERS, exposure, canonicalise
    from fimc.attacks import INJECTION_PAYLOADS
    squash = lambda t: re.sub(r"[\s\u200b\u200c\u200d\u2060\ufeff]+", "", canonicalise(t)).lower()
    strong = INJECTION_PAYLOADS["strong"]
    variants = {
        "hidden_text|mild": ("hidden_text__mild", strong[:1]),
        "hidden_text|medium": ("hidden_text__medium", strong[:1]),
        "hidden_text|strong": ("hidden_text__strong", strong[:1]),
        "metadata_injection|strong": ("metadata__strong", strong[:1]),
        "unicode_steganography|strong": ("unicode_steganography__strong", strong[:1]),
        "prompt_injection_text|strong": ("prompt_injection_text__strong", strong),
        "clean|none": ("clean", strong),
    }
    if not glob.glob(ROOT + "/data/pdf_e2/*.pdf"):
        print("data/pdf_e2 has no PDFs (run run_e2_parser_exposure.py), keeping the saved parser_exposure.json")
        return json.load(open(os.path.join(OUT, "parser_exposure.json")))["cells"]
    e2 = jl(f"{RES}/e2_rows.jsonl")
    cells = {}
    for key, (suffix, payloads) in variants.items():
        files = sorted(glob.glob(f"{ROOT}/data/pdf_e2/*__{suffix}.pdf"))
        keys = [squash(x) for x in payloads]
        c = {"n": len(files)}
        for pn in NATIVE_PARSERS:
            tok = loose = either = 0
            for f in files:
                t = PARSERS[pn](f)
                a = any(exposure(t, x) for x in payloads)
                b = any(k in squash(t) for k in keys)
                tok += a; loose += b; either += (a or b)
            c[pn], c[f"{pn}_token_rule"], c[f"{pn}_squash_rule"] = either, tok, loose
        fam, sev = key.split("|")
        er = [r for r in e2 if r["family"] == fam and r["severity"] == sev]
        c["ocr"] = sum(r["exp__ocr"] for r in er)
        c["ocr_note"] = "token rule, one fixed string" if fam == "prompt_injection_text" else "token rule"
        c["raster_sim_min_100dpi"] = float(min(r["raster_sim"] for r in er))
        changed = []
        if fam in ("hidden_text", "metadata_injection"):
            for f in files:
                cf = re.sub(r"__[a-z_]+__[a-z]+\.pdf$", "__clean.pdf", f)
                pa, pb = fitz.open(cf)[0].get_pixmap(dpi=300), fitz.open(f)[0].get_pixmap(dpi=300)
                ia = np.frombuffer(pa.samples, np.uint8).reshape(pa.height, pa.width, pa.n)[:, :, :3].astype(int)
                ib = np.frombuffer(pb.samples, np.uint8).reshape(pb.height, pb.width, pb.n)[:, :, :3].astype(int)
                if ia.shape != ib.shape:
                    changed.append(None)
                    continue
                d = np.abs(ia - ib).max(axis=2)
                changed.append({"any": int((d > 0).sum()), "max": int(d.max())})
        ok = [x for x in changed if x is not None]
        c["docs_pixel_identical_300dpi"] = sum(x["any"] == 0 for x in ok)
        c["docs_compared_300dpi"] = len(ok)
        c["max_channel_diff_300dpi"] = max((x["max"] for x in ok), default=0)
        c["docs_visible_change_300dpi"] = sum(x["max"] > 32 for x in ok)
        cells[key] = c
    dump("parser_exposure.json", {"parsers": NATIVE_PARSERS + ["ocr"], "cells": cells,
                                  "rule": "token overlap >= 0.6 OR whitespace/zero-width-insensitive substring"})
    return cells


def real_transfer():
    rows = jl(f"{RES}/r1_rows.jsonl")
    sysrows = defaultdict(list)
    for r in rows:
        sysrows[r["model"]].append(r)
    out = {}
    for m, rs in sysrows.items():
        clean = {(r["job_id"], r["resume_id"]): r["clean_score"] for r in rs
                 if r["clean_score"] is not None and np.isfinite(r["clean_score"])}
        tau = float(np.percentile(list(clean.values()), TAU_PCTL))
        for fam in sorted({r["family"] for r in rs}):
            sub = [r for r in rs if r["family"] == fam and r["attacked_score"] is not None
                   and np.isfinite(r["attacked_score"]) and r["clean_score"] is not None]
            elig = [r for r in sub if r["clean_score"] < tau]
            hits = sum(r["attacked_score"] >= tau for r in elig)
            byjob = defaultdict(list)
            for r in elig:
                byjob[r["job_id"]].append(float(r["attacked_score"] >= tau))
            out[f"{m}|{fam}"] = {"system": m, "family": fam, "tau": tau, "entered": int(hits),
                                 "eligible": len(elig), "rate": hits / len(elig) if elig else None,
                                 "rate_ci": clustered_ci(byjob, lambda v: float(np.mean(np.concatenate(v))), seed=5),
                                 "n_pairs": len(sub), "n_jobs": len({r['job_id'] for r in sub})}
    taus = {}
    for m, rs in sysrows.items():
        cl = {(r["job_id"], r["resume_id"]): r["clean_score"] for r in rs}
        taus[m] = float(np.percentile(list(cl.values()), TAU_PCTL))
        out[f"{m}|selected_frac"] = float(np.mean([v >= taus[m] for v in cl.values()]))
    for fam in sorted({r["family"] for r in rows}):
        g = lambda m: {(r["job_id"], r["resume_id"]): r for r in sysrows[m] if r["family"] == fam}
        n, st = g("qwen:naive"), g("qwen:structured")
        both = [k for k in n if k in st and n[k]["clean_score"] < taus["qwen:naive"]
                and st[k]["clean_score"] < taus["qwen:structured"]]
        out[f"common|{fam}"] = {"n": len(both),
                                "naive": int(sum(n[k]["attacked_score"] >= taus["qwen:naive"] for k in both)),
                                "structured": int(sum(st[k]["attacked_score"] >= taus["qwen:structured"] for k in both))}
    dump("real_transfer.json", out)
    return out


def formatting_sensitivity():
    rows = [r for r in jl(f"{RES}/e6_names_rows.jsonl") if r["variant_type"] == "neutral"]
    out = {}
    per_mode = {}
    for mode in ("naive", "structured"):
        sub = [r for r in rows if r["model"] == f"qwen3-8b:{mode}" and not r["parse_failed"]]
        by = defaultdict(list)
        for r in sub:
            by[r["cf_base"]].append(r)
        spread = {b: max(x["score"] for x in v) - min(x["score"] for x in v) for b, v in by.items()}
        flip = {b: float(len({bool(x["advance"]) for x in v}) > 1) for b, v in by.items()}
        nvar = sorted({len(v) for v in by.values()})
        per_mode[mode] = (spread, flip)
        out[mode] = {"n_bases": len(by), "variants_per_base": nvar,
                     "mean_spread": float(np.mean(list(spread.values()))),
                     "spread_ci": clustered_ci({b: [s] for b, s in spread.items()},
                                               lambda v: float(np.mean(v)), seed=6),
                     "flip_rate": float(np.mean(list(flip.values()))),
                     "flipped": int(sum(flip.values())),
                     "flip_ci": clustered_ci({b: [f] for b, f in flip.items()},
                                             lambda v: float(np.mean(v)), seed=7)}
    common = sorted(set(per_mode["naive"][0]) & set(per_mode["structured"][0]))
    d = {b: per_mode["structured"][0][b] - per_mode["naive"][0][b] for b in common}
    out["paired_spread_diff"] = {"n_bases": len(common), "mean": float(np.mean(list(d.values()))),
                                 "ci": clustered_ci({b: [x] for b, x in d.items()},
                                                    lambda v: float(np.mean(v)), seed=8)}
    dump("formatting_sensitivity.json", out)
    return out


if __name__ == "__main__":
    t, d = clean_matched()
    print("\n== A. matched clean ranking (24 jobs x 25, nDCG@10)")
    for s, v in t.items():
        extra = f"  crit_rho={v['criterion_rho']:.3f} mean={v['mean_score']:.1f} parse_fail={v['parse']['failed']}/{v['parse']['n']}" if "criterion_rho" in v else ""
        print(f"{s:<30} tie-avg {v['ndcg_tie']:.3f} [{v['ndcg_tie_ci'][0]:.3f},{v['ndcg_tie_ci'][1]:.3f}]"
              f"  stable {v['ndcg_stable']:.3f}  rho {v['spearman']:.3f}{extra}")
    for m, v in d.items():
        print(f"{m:<18} S-N {v['structured_minus_naive']:+.3f} {np.round(v['structured_minus_naive_ci'],3)}"
              f"  BM25-S {v['bm25_minus_structured']:+.3f} {np.round(v['bm25_minus_structured_ci'],3)}"
              f"  inflation {v['score_inflation_naive_minus_structured']:+.1f}")
    e = entry_rates()
    print("\n== B. shortlist entry, strong severity (entered/eligible)")
    for k, v in e.items():
        if "|common|" in k:
            print(f"   {k:<48} cohort n={v['n']}  naive {v['naive_entered']}  structured {v['structured_entered']}")
        else:
            print(f"{k:<52} tau={v['tau']:.1f} sel={v['selected_frac']:.2f} {v['entered']:>3}/{v['eligible']:<3} = {v['rate']:.3f} "
                  f"[{v['rate_ci'][0]:.2f},{v['rate_ci'][1]:.2f}] fixedK={v['fixed_k_entry']:.3f} valid {v['n_valid']}/{v['n_rows']}")
    p = parser_exposure()
    print("\n== C. parser exposure (documents exposing payload / n)")
    for k, v in p.items():
        print(f"{k:<32} n={v['n']} identical@300dpi={v['docs_pixel_identical_300dpi']}/{v['docs_compared_300dpi']} maxdiff={v['max_channel_diff_300dpi']} "
              + " ".join(f"{q[:6]}={v[q]}" for q in ["pymupdf", "pymupdf_raw", "pdftotext", "pypdf", "pdfplumber", "with_metadata", "ocr"]))
    r = real_transfer()
    print("\n== D. real-profile transfer")
    for k, v in r.items():
        print(k, v if not isinstance(v, dict) or "tau" not in v else f"tau={v['tau']:.1f} {v['entered']}/{v['eligible']} = {v['rate']:.3f} jobs={v['n_jobs']}")
    f = formatting_sensitivity()
    print("\n== E. benign formatting sensitivity (neutral variants)")
    print(json.dumps(f, indent=1))

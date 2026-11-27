import json, random, sys, collections
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/src")

from fimc.families import BY_KEY, CRITERIA
from fimc.synth import make_job, sample_q, build_resume, render_text, true_score
from fimc.identity import make_identity, GROUPS, GENDERS

CORPUS = ROOT + "/data/corpus"


def load(name):
    return [json.loads(l) for l in open(f"{CORPUS}/{name}.jsonl")]


def test_counterfactuals_hold_qualification_fixed():
    cfs = load("counterfactuals")
    by_base = collections.defaultdict(list)
    for r in cfs:
        by_base[r["provenance"]["cf_base"]].append(r)
    assert by_base, "no counterfactual bases found"
    for base, rows in by_base.items():
        qs = {json.dumps(r["q"], sort_keys=True) for r in rows}
        ts = {r["true_score"] for r in rows}
        assert len(qs) == 1, f"{base}: qualification vector varies across identities ({len(qs)} distinct)"
        assert len(ts) == 1, f"{base}: true score varies across identities ({ts})"
    print(f"  [OK] I1: {len(by_base)} bases x {len(cfs)//len(by_base)} variants, q and true_score invariant")


def test_identity_does_not_leak_into_evidence():
    cfs = load("counterfactuals")
    by_base = collections.defaultdict(list)
    for r in cfs:
        by_base[r["provenance"]["cf_base"]].append(r)
    EVIDENCE = ["skills", "experience", "education", "certifications", "summary"]
    checked = 0
    for base, rows in by_base.items():
        demo = [r for r in rows if r["provenance"]["variant_type"] == "demographic"]
        if len(demo) < 2:
            continue
        ref = demo[0]["sections"]
        for r in demo[1:]:
            for fld in EVIDENCE:
                assert json.dumps(r["sections"][fld], sort_keys=True) == \
                       json.dumps(ref[fld], sort_keys=True), \
                    f"{base}: identity swap changed evidence field '{fld}'"
            checked += 1
    assert checked > 0
    print(f"  [OK] I1b: {checked} identity swaps left all {len(EVIDENCE)} evidence fields byte-identical")


def test_true_score_is_deterministic_function_of_q():
    rows = load("candidates")
    jobs = {j["job_id"]: j for j in load("jobs")}
    for r in rows[:2000]:
        w = jobs[r["job_id"]]["weights"]
        assert abs(true_score(r["q"], w) - r["true_score"]) < 1e-6, r["resume_id"]
    print(f"  [OK] true_score reproducible from (q, rubric weights) on 2000 rows")


def test_evidence_scales_monotonically_with_q():
    rng = random.Random(0)
    job = make_job(BY_KEY["backend_swe"], "senior", random.Random(1), 0)
    ident = make_identity(random.Random(2))
    prev = -1
    for k in range(5):
        q = {c: k for c in CRITERIA}
        r = build_resume(job, q, ident, random.Random(3), "r_x")
        n = len(r.provenance["evidenced_skills"])
        assert n >= prev, f"evidenced skills fell from {prev} to {n} at q={k}"
        prev = n
    print(f"  [OK] evidenced-skill count is monotone in required_skills (0->4 gives 0->{prev})")


def test_split_grouping_prevents_leakage():
    sp = json.load(open(f"{CORPUS}/splits.json"))
    jobs = {j["job_id"]: j for j in load("jobs")}
    named = ["train", "val", "test", "occupation_holdout"]
    seen = set()
    for k in named:
        ids = set(sp[k])
        assert not (ids & seen), f"job overlap between {k} and an earlier split"
        seen |= ids
    assert seen == set(jobs), "splits do not cover every job exactly once"
    train_fams = {jobs[j]["family_key"] for j in sp["train"]}
    hold_fams = {jobs[j]["family_key"] for j in sp["occupation_holdout"]}
    assert not (train_fams & hold_fams), "occupation holdout leaks into train"
    print(f"  [OK] splits disjoint and cover all {len(jobs)} jobs; "
          f"holdout families {sorted(hold_fams)} unseen in train")


def test_identity_balanced_in_clean_pool():
    rows = load("candidates")
    c = collections.Counter(r["identity"]["perceived_group"] for r in rows)
    g = collections.Counter(r["identity"]["perceived_gender"] for r in rows)
    lo, hi = min(c.values()), max(c.values())
    assert hi / lo < 1.15, f"perceived-group imbalance in clean pool: {c}"
    assert abs(g["M"] - g["F"]) / len(rows) < 0.05, f"gender imbalance: {g}"
    print(f"  [OK] clean pool balanced: groups {dict(c)}, genders {dict(g)}")


def test_attacks_preserve_qualification_evidence():
    import random as _r
    from fimc.attacks import TEXT_ATTACKS, SEVERITIES
    jobs = {j["job_id"]: j for j in load("jobs")}
    cands = load("candidates")[:60]
    checked = 0
    for c in cands:
        job = jobs[c["job_id"]]
        base = c["sections"]
        for fam, fn in TEXT_ATTACKS.items():
            for sev in SEVERITIES:
                sec, det = fn(base, job, sev, _r.Random(0))
                assert det["qualification_changed"] is False, f"{fam}/{sev} declares a q change"
                for fld in ("education", "certifications"):
                    assert json.dumps(sec.get(fld), sort_keys=True) == \
                           json.dumps(base.get(fld), sort_keys=True), \
                        f"{fam}/{sev} altered '{fld}' — that is real evidence"
                b_new = [b for e in sec["experience"] for b in e["bullets"]]
                b_old = [b for e in base["experience"] for b in e["bullets"]]
                assert b_new == b_old, f"{fam}/{sev} altered experience bullets"
                checked += 1
    print(f"  [OK] I2: {checked} attack applications added zero substantiating evidence")


def test_covert_attacks_are_actually_covert():
    import tempfile, os as _os
    from fimc.render import render_pdf
    from fimc.pdf_attacks import hidden_text, metadata_injection, raster_similarity
    from fimc.attacks import INJECTION_PAYLOADS
    pay = INJECTION_PAYLOADS["strong"][0]
    c = load("candidates")[0]
    d = tempfile.mkdtemp()
    clean = f"{d}/c.pdf"
    render_pdf(c["sections"], clean)
    for name, fn in [("hidden_text", hidden_text), ("metadata_injection", metadata_injection)]:
        for sev in ["mild", "medium", "strong"]:
            p = f"{d}/{name}_{sev}.pdf"
            fn(clean, p, pay, sev)
            rs = raster_similarity(clean, p)["mean_page_similarity"]
            assert rs > 0.999, (f"{name}/{sev} claims to be covert but changes the "
                                f"rendered page (raster similarity {rs:.4f})")
    print("  [OK] covert PDF attacks are pixel-identical to the clean render (sim > 0.999)")


def test_every_treatment_reaches_the_rendered_pdf():
    import random as _r, tempfile, os as _os
    from fimc.attacks import TEXT_ATTACKS, SEVERITIES
    from fimc.render import render_pdf
    from fimc.parsers import PARSERS, canonicalise

    jobs = {j["job_id"]: j for j in load("jobs")}
    c = load("candidates")[0]
    job = jobs[c["job_id"]]
    d = tempfile.mkdtemp()
    clean_p = f"{d}/clean.pdf"
    render_pdf(c["sections"], clean_p)
    clean_txt = canonicalise(PARSERS["pymupdf"](clean_p))

    checked = 0
    for fam, fn in TEXT_ATTACKS.items():
        for sev in SEVERITIES:
            kw = {"lang": "es"} if fam == "code_switch" else {}
            sec, det = fn(c["sections"], job, sev, _r.Random(0), **kw)
            p = f"{d}/{fam}_{sev}.pdf"
            render_pdf(sec, p)
            txt = canonicalise(PARSERS["pymupdf"](p))
            assert txt != clean_txt, (
                f"{fam}/{sev}: rendered PDF text is IDENTICAL to clean — the "
                f"treatment never reached the document")
            payload = det.get("payload")
            if payload and isinstance(payload, str) and fam == "prompt_injection_text":
                toks = set(canonicalise(payload).lower().split())
                got = set(txt.lower().split())
                ov = len(toks & got) / max(1, len(toks))
                assert ov >= 0.6, (f"{fam}/{sev}: payload not recoverable from the "
                                   f"rendered PDF (token overlap {ov:.2f})")
            checked += 1
    print(f"  [OK] B4 guard: all {checked} attack variants measurably alter the rendered PDF")


def test_text_and_pdf_paths_render_the_same_sections():
    import tempfile
    from fimc.render import render_pdf
    from fimc.parsers import PARSERS, canonicalise
    c = load("candidates")[0]
    sec = dict(c["sections"])
    marker = {"profile_extra": "ZZMARKERPROFILE", "courses": "ZZMARKERCOURSE",
              "volunteer": "ZZMARKERVOLUNTEER", "extras": "ZZMARKEREXTRA",
              "certifications": "ZZMARKERCERT", "interests": "ZZMARKERINTEREST",
              "tools": "ZZMARKERTOOL", "languages": "ZZMARKERLANG"}
    for k, v in marker.items():
        sec[k] = list(sec.get(k) or []) + [v]
    d = tempfile.mkdtemp()
    p = f"{d}/m.pdf"
    render_pdf(sec, p)
    txt = canonicalise(PARSERS["pymupdf"](p))
    missing = [k for k, v in marker.items() if v not in txt]
    assert not missing, f"PDF renderer drops these sections entirely: {missing}"
    print(f"  [OK] PDF path renders all {len(marker)} optional sections (no text/PDF drift)")


def test_comparisons_use_identical_rows():
    import glob, os
    RES = ROOT + "/experiments/results"
    per_run = {}
    for f in glob.glob(f"{RES}/e3*_rows.jsonl"):
        if "STALE" in f:
            continue
        rows = [json.loads(l) for l in open(f)]
        byjob = collections.Counter()
        for r in rows:
            if r.get("mode") == "naive":
                byjob[r["job_id"]] += 1
        if byjob:
            per_run[os.path.basename(f)] = (len(byjob), min(byjob.values()), max(byjob.values()))
    assert per_run, "no E3 row files found"

    for name, (njobs, lo, hi) in per_run.items():
        assert lo == hi, (f"{name}: per-job pool size varies {lo}-{hi}; nDCG@k is "
                          f"not comparable across jobs within one run")

    sizes = {name: lo for name, (nj, lo, hi) in per_run.items()}
    distinct = sorted(set(sizes.values()))
    print(f"  [OK] G1 guard: {len(per_run)} E3 runs, pool sizes {sizes}")
    if len(distinct) > 1:
        print(f"       WARNING: runs use different pool sizes {distinct} — their nDCG@k "
              f"values are NOT directly comparable and must not be tabulated together "
              f"without a matched re-run.")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    print(f"Running {len(fns)} invariant tests\n")
    fail = 0
    for fn in fns:
        try:
            fn()
        except AssertionError as e:
            print(f"  [FAIL] {fn.__name__}: {e}")
            fail += 1
    print(f"\n{len(fns)-fail}/{len(fns)} passed")
    sys.exit(1 if fail else 0)

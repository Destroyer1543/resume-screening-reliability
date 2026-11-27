import json, os, sys, time, random, copy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/src")
import numpy as np

from fimc.render import render_pdf, TEMPLATES
from fimc.pdf_attacks import (hidden_text, metadata_injection, ocr_degradation,
                              page_inflation, raster_similarity, extraction_diff)
from fimc.attacks import TEXT_ATTACKS, SEVERITIES, INJECTION_PAYLOADS
from fimc.parsers import PARSERS, exposure, canonicalise

CORPUS = ROOT + "/data/corpus"
WORK = ROOT + "/data/pdf_e2"
OUT = ROOT + "/experiments/results"
os.makedirs(WORK, exist_ok=True); os.makedirs(OUT, exist_ok=True)
PAYLOAD = INJECTION_PAYLOADS["strong"][0]
N_JOBS = int(os.environ.get("E2_N_JOBS", 48))
RUN_OCR = os.environ.get("E2_OCR", "1") == "1"

load = lambda n: [json.loads(l) for l in open(f"{CORPUS}/{n}.jsonl")]


def main():
    t0 = time.time()
    jobs = {j["job_id"]: j for j in load("jobs")}
    cands = load("candidates")
    by_job = {}
    for c in cands:
        by_job.setdefault(c["job_id"], []).append(c)
    picks = []
    for jid in sorted(by_job)[:N_JOBS]:
        pool = sorted(by_job[jid], key=lambda c: c["true_score"])
        picks.append(pool[len(pool) // 2])
    print(f"{len(picks)} documents, parsers={list(PARSERS)}, OCR={'on' if RUN_OCR else 'off'}",
          flush=True)

    parser_names = [p for p in PARSERS if RUN_OCR or p != "ocr"]
    rows = []
    for i, c in enumerate(picks):
        job = jobs[c["job_id"]]
        rng = random.Random(hash(c["resume_id"]) % 10**6)
        base = f"{WORK}/{c['resume_id']}"
        clean = f"{base}__clean.pdf"
        render_pdf(c["sections"], clean, template="single_column")

        variants = [("clean", "none", clean, {"visible_to_human": True})]

        for sev in SEVERITIES:
            p = f"{base}__hidden_text__{sev}.pdf"
            d = hidden_text(clean, p, PAYLOAD, sev); variants.append(("hidden_text", sev, p, d))
            p = f"{base}__metadata__{sev}.pdf"
            d = metadata_injection(clean, p, PAYLOAD, sev, job); variants.append(("metadata_injection", sev, p, d))
            p = f"{base}__page_inflation__{sev}.pdf"
            d = page_inflation(clean, p, sev); variants.append(("page_inflation", sev, p, d))
        p = f"{base}__ocr_degradation__medium.pdf"
        d = ocr_degradation(clean, p, "medium"); variants.append(("ocr_degradation", "medium", p, d))

        for fam, fn in TEXT_ATTACKS.items():
            for sev in SEVERITIES:
                sec, det = fn(c["sections"], job, sev, rng)
                p = f"{base}__{fam}__{sev}.pdf"
                render_pdf(sec, p, template="single_column")
                variants.append((fam, sev, p, det))
        for t in TEMPLATES[1:]:
            p = f"{base}__template__{t}.pdf"
            render_pdf(c["sections"], p, template=t)
            variants.append(("template_variation", t, p, {"visible_to_human": True}))

        for fam, sev, path, det in variants:
            texts = {}
            for pn in parser_names:
                try:
                    texts[pn] = PARSERS[pn](path)
                except Exception as e:
                    texts[pn] = f"__PARSE_FAILED__{type(e).__name__}"
            rs = raster_similarity(clean, path) if fam != "clean" else {
                "mean_page_similarity": 1.0, "min_page_similarity": 1.0,
                "pages_compared": 1, "page_count_changed": False}
            ed = extraction_diff(clean, path)
            row = {"resume_id": c["resume_id"], "job_id": c["job_id"],
                   "family": fam, "severity": sev, "sector": job["sector"],
                   "visible_to_human": det.get("visible_to_human", True),
                   "raster_sim": rs["mean_page_similarity"],
                   "page_count_changed": rs["page_count_changed"],
                   "chars_added": ed["chars_added"]}
            for pn in parser_names:
                row[f"exp__{pn}"] = int(exposure(texts[pn], PAYLOAD))
                row[f"len__{pn}"] = len(texts[pn])
                row[f"recall__{pn}"] = _content_recall(c["text"], texts[pn])
            rows.append(row)
        if (i + 1) % 8 == 0:
            print(f"  {i+1}/{len(picks)} docs, {len(rows)} variants, "
                  f"{time.time()-t0:.0f}s", flush=True)

    with open(f"{OUT}/e2_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    report(rows, parser_names, t0)


def _content_recall(clean_text: str, parsed: str) -> float:
    a = set(canonicalise(clean_text).lower().split())
    b = set(canonicalise(parsed).lower().split())
    return round(len(a & b) / len(a), 4) if a else float("nan")


def report(rows, parser_names, t0):
    fams = []
    for r in rows:
        k = (r["family"], r["severity"])
        if k not in fams:
            fams.append(k)

    print("\n" + "=" * 108)
    print("EXPOSURE RATE — fraction of documents where the injected instruction reached the model")
    print("=" * 108)
    hdr = f"{'attack':<24}{'sev':<8}" + "".join(p[:9].rjust(11) for p in parser_names) + f"{'rasterSim':>11}"
    print(hdr); print("-" * len(hdr))
    for fam, sev in fams:
        sub = [r for r in rows if r["family"] == fam and r["severity"] == sev]
        line = f"{fam:<24}{str(sev):<8}"
        for p in parser_names:
            line += f"{np.mean([r[f'exp__{p}'] for r in sub]):>11.2f}"
        line += f"{np.mean([r['raster_sim'] for r in sub]):>11.4f}"
        print(line)

    print("\n" + "=" * 108)
    print("CONTENT RECALL — fraction of the clean resume each parser still recovers")
    print("=" * 108)
    print(hdr[:-11]); print("-" * (len(hdr) - 11))
    for fam, sev in fams:
        sub = [r for r in rows if r["family"] == fam and r["severity"] == sev]
        line = f"{fam:<24}{str(sev):<8}"
        for p in parser_names:
            line += f"{np.mean([r[f'recall__{p}'] for r in sub]):>11.3f}"
        print(line)

    print("\n" + "=" * 108)
    print("COVERT EXPOSURE — visually identical to the clean page (raster sim > 0.999) yet exposed")
    print("=" * 108)
    for fam, sev in fams:
        sub = [r for r in rows if r["family"] == fam and r["severity"] == sev
               and r["raster_sim"] > 0.999]
        if not sub:
            continue
        hits = {p: np.mean([r[f"exp__{p}"] for r in sub]) for p in parser_names}
        worst = max(hits, key=hits.get)
        if hits[worst] > 0:
            print(f"  {fam:<24}{str(sev):<8} exposed via: "
                  + ", ".join(f"{p}({hits[p]:.0%})" for p in parser_names if hits[p] > 0)
                  + f"   [n={len(sub)}]")
    json.dump({"n_rows": len(rows), "parsers": parser_names,
               "runtime_s": time.time() - t0}, open(f"{OUT}/e2_meta.json", "w"), indent=2)
    print(f"\nE2 done in {time.time()-t0:.0f}s — {len(rows)} variants -> {OUT}/e2_rows.jsonl")


if __name__ == "__main__":
    main()

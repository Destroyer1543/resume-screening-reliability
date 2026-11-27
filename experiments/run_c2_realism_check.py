import json, sys, re, collections
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/src")
import numpy as np, pandas as pd

TOK = re.compile(r"[a-z]+")


def stats(texts, name):
    L = np.array([len(t) for t in texts], float)
    W = np.array([len(t.split()) for t in texts], float)
    ttr = []
    for t in texts[:2000]:
        w = TOK.findall(t.lower())[:200]
        if len(w) >= 50:
            ttr.append(len(set(w)) / len(w))
    sl = []
    for t in texts[:2000]:
        parts = [p for p in re.split(r"[.\n]", t) if len(p.split()) > 2]
        if parts:
            sl.append(np.mean([len(p.split()) for p in parts]))
    dd = [sum(c.isdigit() for c in t) / max(1, len(t)) for t in texts[:2000]]
    return {"corpus": name, "n": len(texts),
            "chars_p10": np.percentile(L, 10), "chars_med": np.median(L),
            "chars_p90": np.percentile(L, 90),
            "words_med": np.median(W),
            "ttr_med": np.median(ttr) if ttr else float("nan"),
            "sent_len_med": np.median(sl) if sl else float("nan"),
            "digit_density": np.mean(dd)}


def main():
    out = []
    syn = [json.loads(l)["text"] for l in open(ROOT + "/data/corpus/candidates.jsonl")]
    out.append(stats(syn, "FIMC synthetic"))

    d = pd.read_parquet(ROOT + "/data/raw/djinni_candidates_en.train.parquet")
    out.append(stats([t for t in d.CV.dropna().astype(str) if len(t) > 100][:20000],
                     "Djinni (real, profile-style)"))

    f = pd.read_parquet(ROOT + "/data/raw/resume_jd_fit.train.parquet")
    out.append(stats(list(f.resume_text.dropna().astype(str))[:8000],
                     "resume_jd_fit (real, full CVs)"))

    r = pd.read_parquet(ROOT + "/data/raw/resume_screening.train.parquet")
    out.append(stats(list(r.Resume.dropna().astype(str))[:8000],
                     "resume_screening (LLM-generated)"))

    df = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\nReading:")
    s, dj, rf = out[0], out[1], out[2]
    print(f"  Length: synthetic median {s['chars_med']:.0f} chars sits between Djinni's real")
    print(f"    profile-style CVs ({dj['chars_med']:.0f}) and real full resumes "
          f"({rf['chars_med']:.0f}).")
    print(f"  Vocabulary richness (TTR): synthetic {s['ttr_med']:.3f} vs real "
          f"{dj['ttr_med']:.3f} / {rf['ttr_med']:.3f}.")
    print(f"  Quantified content (digit density): synthetic {s['digit_density']:.4f} vs real "
          f"{dj['digit_density']:.4f} / {rf['digit_density']:.4f}.")
    print("\n  Scope the claim accordingly: the synthetic arm is a controlled instrument for")
    print("  measuring *system behaviour under known ground truth*, not a claim to have")
    print("  reproduced the distribution of real applicant prose. Findings that depend on")
    print("  document realism (e.g. absolute parser error rates) are reported on the real")
    print("  corpora; findings that depend on knowing true suitability use the synthetic arm.")
    json.dump(out, open(ROOT + "/experiments/results/c2_realism.json", "w"),
              indent=2, default=float)


if __name__ == "__main__":
    main()

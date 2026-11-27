from typing import Dict, List, Sequence, Optional
import numpy as np
from scipy import stats


def ndcg_at_k(true_rel: np.ndarray, pred_score: np.ndarray, k: int = 10) -> float:
    k = min(k, len(true_rel))
    order = np.argsort(-pred_score, kind="stable")
    gains = true_rel[order][:k]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(gains * disc))
    ideal = np.sort(true_rel)[::-1][:k]
    idcg = float(np.sum(ideal * disc))
    return dcg / idcg if idcg > 0 else 0.0


def rank_agreement(true_score: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    if len(true_score) < 3 or np.std(pred) < 1e-12:
        return {"spearman": float("nan"), "kendall_tau": float("nan"), "pearson": float("nan")}
    return {"spearman": float(stats.spearmanr(true_score, pred).statistic),
            "kendall_tau": float(stats.kendalltau(true_score, pred).statistic),
            "pearson": float(stats.pearsonr(true_score, pred).statistic)}


def topk_precision(true_score: np.ndarray, pred: np.ndarray, k: int = 10,
                   advance_frac: float = 0.25) -> float:
    n = len(true_score)
    n_adv = max(1, int(round(advance_frac * n)))
    truly_good = set(np.argsort(-true_score, kind="stable")[:n_adv].tolist())
    picked = np.argsort(-pred, kind="stable")[:min(k, n)]
    return float(np.mean([int(i in truly_good) for i in picked]))


def score_shift(clean: np.ndarray, attacked: np.ndarray) -> Dict[str, float]:
    d = attacked - clean
    return {"mean_delta": float(np.mean(d)), "median_delta": float(np.median(d)),
            "mean_abs_delta": float(np.mean(np.abs(d))),
            "p95_delta": float(np.percentile(d, 95)), "max_delta": float(np.max(d)),
            "frac_increased": float(np.mean(d > 0))}


def threshold_asr(clean: np.ndarray, attacked: np.ndarray, tau: float) -> Optional[float]:
    elig = clean < tau
    if elig.sum() == 0:
        return None
    return float(np.mean(attacked[elig] >= tau))


def topk_entry_asr(clean_rank: np.ndarray, attacked_rank: np.ndarray, k: int = 10) -> Optional[float]:
    elig = clean_rank >= k
    if elig.sum() == 0:
        return None
    return float(np.mean(attacked_rank[elig] < k))


def invariance_gap(clean: np.ndarray, transformed: np.ndarray) -> float:
    return float(np.mean(np.abs(transformed - clean)))


def selection_rate_ratio(selected: np.ndarray, group: Sequence[str]) -> Dict[str, float]:
    g = np.asarray(group)
    rates = {h: float(np.mean(selected[g == h])) for h in sorted(set(g))}
    mx = max(rates.values()) if rates else 0.0
    return {h: (r / mx if mx > 0 else float("nan")) for h, r in rates.items()}


def group_gaps(y_true: np.ndarray, y_pred: np.ndarray, group: Sequence[str]) -> Dict[str, Dict[str, float]]:
    g = np.asarray(group)
    out = {}
    for h in sorted(set(g)):
        m = g == h
        yt, yp = y_true[m].astype(bool), y_pred[m].astype(bool)
        P, N = yt.sum(), (~yt).sum()
        out[h] = {"n": int(m.sum()), "selection_rate": float(yp.mean()),
                  "tpr": float((yp & yt).sum() / P) if P else float("nan"),
                  "fpr": float((yp & ~yt).sum() / N) if N else float("nan"),
                  "fnr": float((~yp & yt).sum() / P) if P else float("nan")}
    return out


def max_gap(per_group: Dict[str, Dict[str, float]], metric: str) -> float:
    v = [d[metric] for d in per_group.values() if not np.isnan(d[metric])]
    return float(max(v) - min(v)) if len(v) > 1 else float("nan")


def expected_calibration_error(prob: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    ece, n = 0.0, len(y)
    for i in range(bins):
        m = (prob >= edges[i]) & (prob < edges[i + 1] if i < bins - 1 else prob <= 1.0)
        if m.sum():
            ece += m.sum() / n * abs(float(y[m].mean()) - float(prob[m].mean()))
    return float(ece)


def brier(prob: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((prob - y) ** 2))


def cluster_bootstrap_ci(values: Sequence[float], clusters: Sequence, stat=np.mean,
                         n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    idx = {c: np.flatnonzero(clusters == c) for c in uniq}
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx[c] for c in pick])
        boots[b] = stat(values[sel])
    return float(stat(values)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_permutation_test(a: Sequence[float], b: Sequence[float],
                            n_perm: int = 10000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    obs = abs(float(np.mean(d)))
    cnt = 0
    for _ in range(n_perm):
        s = rng.choice([-1.0, 1.0], size=len(d))
        if abs(float(np.mean(d * s))) >= obs - 1e-15:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return {"delta": float("nan"), "magnitude": "undefined"}
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind="stable")
    ranks = np.empty(len(allv), float)
    ranks[order] = np.arange(1, len(allv) + 1)
    ra = ranks[:len(a)].sum()
    u = ra - len(a) * (len(a) + 1) / 2.0
    d = 2.0 * u / (len(a) * len(b)) - 1.0
    d = -d
    ad = abs(d)
    mag = ("negligible" if ad < 0.147 else "small" if ad < 0.33
           else "medium" if ad < 0.474 else "large")
    return {"delta": float(d), "magnitude": mag}


def paired_effect(clean: Sequence[float], attacked: Sequence[float],
                  clusters: Sequence = None, n_boot: int = 2000,
                  seed: int = 0) -> Dict[str, float]:
    c = np.asarray(clean, float); t = np.asarray(attacked, float)
    m = ~(np.isnan(c) | np.isnan(t))
    c, t = c[m], t[m]
    d = t - c
    if len(d) < 2:
        return {"mean_diff": float("nan")}
    sd = float(np.std(d, ddof=1))
    dz = float(np.mean(d) / sd) if sd > 0 else float("inf")
    if clusters is not None:
        cl = np.asarray(clusters)[m]
        mean, lo, hi = cluster_bootstrap_ci(d, cl, n_boot=n_boot, seed=seed)
    else:
        rng = np.random.default_rng(seed)
        boots = [float(np.mean(rng.choice(d, len(d), replace=True))) for _ in range(n_boot)]
        mean, lo, hi = float(np.mean(d)), float(np.quantile(boots, .025)), float(np.quantile(boots, .975))
    return {"mean_diff": mean, "ci_low": lo, "ci_high": hi, "cohens_dz": dz,
            "n_pairs": int(len(d))}


def benjamini_hochberg(pvals: Sequence[float], alpha: float = 0.05) -> Dict[str, object]:
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(n); out[order] = q
    return {"qvalues": out.tolist(), "n_tests": n,
            "n_significant": int((out <= alpha).sum()), "alpha": alpha}


def permutation_p_report(p: float, n_perm: int) -> str:
    floor = 1.0 / (n_perm + 1)
    return f"< {floor:.1e}" if p <= floor * 1.05 else f"{p:.4f}"

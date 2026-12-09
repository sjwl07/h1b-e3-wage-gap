"""End-term step 5: sensitivity-sampling coreset, n -> m rows, all columns (PLAN2.md 4; guideline).

1. rough_models: 5 cheap OLS fits, each on its own uniform sample of n₀ = 10,000 training rows
   (the guideline's own example). Same solver as everywhere (model.fit, minimum-norm least squares
   if a sample misses a category). The roughness αₜ = F(P, x̃ₜ)/opt is computed in run.py, where opt
   is known.
2. sensitivities: for OLS fᵢ(β) = (yᵢ − xᵢᵀβ)² and F = Σ fᵢ (a sum, so fᵢ/F adds up to 1);
   no clusters, so |Gᵢ,ₜ| = n:  sᵢ = maxₜ [ fᵢ(x̃ₜ)/F(P, x̃ₜ) + 1/n ].  S = Σ sᵢ lies in [2, 6]
   (each model's fᵢ/F sum to 1, at most 5 models, plus Σ 1/n = 1); outside that range is a bug.
3. coreset: m draws with replacement, pᵢ = sᵢ/S, weight 1/(m·pᵢ), repeats merged (rows.sample_rows,
   the same scheme as leverage sampling). Weighted OLS on (X[idx], y[idx], v) gives y*.
uniform_rows: the one uniform baseline for every plot, the same scheme with pᵢ = 1/n; its weights
   are the draw counts times n/m, so a row drawn twice counts twice.

Run as a script for a small, untimed check on a random slice of the training set.
"""
import numpy as np

from model import fit, point_losses
from rows import sample_rows

N0 = 10_000  # rows per rough model
N_ROUGH = 5


def rough_models(X, y, rng, n0=N0, k=N_ROUGH):
    n = X.shape[0]
    return [fit(X[s], y[s]) for s in (np.sort(rng.choice(n, n0, replace=False)) for _ in range(k))]


def sensitivities(X, y, betas):
    """s (length n), S = Σ s, and F(P, x̃ₜ) = Σ fᵢ(x̃ₜ) for each rough model."""
    n = X.shape[0]
    s = np.zeros(n)
    F = []
    for b in betas:
        f = point_losses(b, X, y)
        Ft = float(f.sum())
        np.maximum(s, f / Ft, out=s)
        F.append(Ft)
    s += 1.0 / n
    S = float(s.sum())
    assert 2.0 - 1e-9 <= S <= len(betas) + 1 + 1e-9, S
    return s, S, F


def coreset(m, s, rng):
    return sample_rows(s / s.sum(), m, rng)


def uniform_rows(n, m, rng):
    idx, count = np.unique(rng.integers(0, n, size=m), return_counts=True)
    return idx, count * (n / m)


def sensitivity_summary(s, S):
    """Distribution of sᵢ/S for the slide table (PLAN2 4e)."""
    q = s / S
    top = np.sort(q)[::-1]
    return {"S": S, "min": float(q.min()), "median": float(np.median(q)),
            "p90": float(np.quantile(q, 0.9)), "p99": float(np.quantile(q, 0.99)),
            "p999": float(np.quantile(q, 0.999)), "max": float(q.max()), "uniform_1_over_n": 1.0 / q.size,
            "share_of_S_in_top_1pct": float(top[: max(1, q.size // 100)].sum())}


def _self_test(n_slice=200_000):
    import json

    import scipy.sparse as sp
    from threadpoolctl import threadpool_limits

    from data import OUT
    from model import mse

    X = sp.load_npz(OUT / "X_train.npz").tocsr()
    y = np.load(OUT / "y_train.npy")
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(X.shape[0], n_slice, replace=False))
    X, y = X[rows], y[rows]
    n = X.shape[0]
    out = {"n_slice": n}
    with threadpool_limits(1):
        beta = fit(X, y)
        opt = mse(beta, X, y)
        betas = rough_models(X, y, np.random.default_rng(1))
        s, S, F = sensitivities(X, y, betas)
        out["alpha_per_rough_model"] = [Ft / n / opt for Ft in F]
        out["sensitivity"] = sensitivity_summary(s, S)
        assert s.min() >= 1.0 / n

        # weights: Σ vᵢ fᵢ(β) is an unbiased estimate of F(P, β) for a fixed β
        f = point_losses(beta, X, y)
        est = [float((v * f[idx]).sum()) for idx, v in
               (coreset(5_000, s, np.random.default_rng(100 + k)) for k in range(50))]
        est_u = [float((v * f[idx]).sum()) for idx, v in
                 (uniform_rows(n, 5_000, np.random.default_rng(100 + k)) for k in range(50))]
        out["unbiased_check_mean_est_over_F"] = {"coreset": float(np.mean(est) / f.sum()),
                                                 "uniform": float(np.mean(est_u) / f.sum())}
        out["sd_est_over_F"] = {"coreset": float(np.std(est) / f.sum()), "uniform": float(np.std(est_u) / f.sum())}

        out["train_gap_vs_full"] = {}
        for m in (2_000, 20_000):
            gaps = {"coreset": [], "uniform": []}
            for k in range(5):
                idx, v = coreset(m, s, np.random.default_rng(10 + k))
                gaps["coreset"].append(mse(fit(X[idx], y[idx], v), X, y) / opt - 1)
                idx, v = uniform_rows(n, m, np.random.default_rng(10 + k))
                gaps["uniform"].append(mse(fit(X[idx], y[idx], v), X, y) / opt - 1)
            out["train_gap_vs_full"][f"m={m} (median of 5)"] = {k: float(np.median(g)) for k, g in gaps.items()}
            idx, _ = coreset(m, s, np.random.default_rng(10))
            out["train_gap_vs_full"][f"m={m} (median of 5)"]["coreset_distinct_rows"] = int(idx.size)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    _self_test()

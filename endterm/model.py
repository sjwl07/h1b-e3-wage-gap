"""End-term step 2: the one OLS model used for the full data and every summary (PLAN2.md 1b, DECISIONS D11).

fit forms XᵀWX and XᵀWy and solves them with SVD-based minimum-norm least squares (LAPACK gelsd).
The same code runs on the full training matrix and on every summary, so training times are
comparable. If a summary has no row in some category, that column is all zero, XᵀWX is singular,
and the minimum-norm solution sets its coefficient to 0 (the category is treated as the reference).
The full training matrix has full rank (checked in data.py), so x* is exactly the OLS solution.

Weights: weighted least squares minimises Σ wᵢ (yᵢ − xᵢᵀβ)²; a constant weight changes nothing, so
uniform samples and CountSketch summaries are fitted with w = None.

Losses: point_losses gives fᵢ = (yᵢ − xᵢᵀβ)², used in the sensitivities with F = Σ fᵢ (sum_loss);
mse is the mean, used in Plots 3–4 and for RMSE (PLAN2 4c). Losses are always unweighted and on
every row of the set they are computed on.

Run as a script for a self-test on the real data (normal equations, weights vs duplicated rows,
rank-deficient sample vs NumPy's lstsq) and the full model's metrics.
"""
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp


def gram(X, y, w=None):
    """XᵀWX (dense d × d) and XᵀWy, for sparse or dense X."""
    if w is None:
        G, b = X.T @ X, X.T @ y
    elif sp.issparse(X):
        Xw = sp.diags(w) @ X
        G, b = X.T @ Xw, Xw.T @ y
    else:
        Xw = X * w[:, None]
        G, b = X.T @ Xw, Xw.T @ y
    G = G.toarray() if sp.issparse(G) else np.asarray(G)
    return G, np.asarray(b).ravel()


def solve(G, b):
    """Minimum-norm solution of G β = b; also returns the numerical rank of G."""
    beta, _, rank, _ = sl.lstsq(G, b, lapack_driver="gelsd", check_finite=False)
    return beta, int(rank)


def fit(X, y, w=None, return_rank=False):
    beta, rank = solve(*gram(X, y, w))
    return (beta, rank) if return_rank else beta


def predict(beta, X):
    return np.asarray(X @ beta).ravel()


def point_losses(beta, X, y):
    r = y - predict(beta, X)
    return r * r


def sum_loss(beta, X, y):
    return float(point_losses(beta, X, y).sum())


def mse(beta, X, y):
    return float(point_losses(beta, X, y).mean())


def r2(beta, X, y):
    return 1.0 - mse(beta, X, y) / float(np.var(y))


def metrics(beta, X, y):
    m = mse(beta, X, y)
    return {"mse": m, "rmse": m ** 0.5, "r2": 1.0 - m / float(np.var(y))}


def _self_test():
    import json
    import time

    from threadpoolctl import threadpool_limits

    from data import load_model_data

    X, y, Xt, yt, meta = load_model_data()
    n, d = X.shape
    rng = np.random.default_rng(0)
    with threadpool_limits(1):
        fit(X[:100_000], y[:100_000])  # warm-up
        t = time.perf_counter()
        beta, rank = fit(X, y, return_rank=True)
        t_full = time.perf_counter() - t

        # 1. full model solves the normal equations, full rank
        grad = np.abs(X.T @ (y - predict(beta, X))).max()
        assert rank == d, rank
        assert grad < 1e-6 * n, grad

        # 2. integer weights = duplicating rows
        idx = rng.choice(n, 20_000, replace=False)
        w = rng.integers(1, 4, size=idx.size).astype(float)
        bw = fit(X[idx], y[idx], w)
        dup = np.repeat(idx, w.astype(int))
        bd = fit(X[dup], y[dup])
        assert np.allclose(bw, bd, atol=1e-8), np.abs(bw - bd).max()
        # constant weights change nothing
        assert np.allclose(fit(X[idx], y[idx], np.full(idx.size, 7.0)), fit(X[idx], y[idx]), atol=1e-8)

        # 3. rank-deficient small sample: minimum-norm solution, same as NumPy's lstsq on X itself
        small = rng.choice(n, 500, replace=False)
        bs, rs = fit(X[small], y[small], return_rank=True)
        missing = np.flatnonzero(np.diff(X[small].tocsc().indptr) == 0)
        ref = np.linalg.lstsq(X[small].toarray(), y[small], rcond=None)[0]
        assert rs < d and np.allclose(bs[missing], 0) and np.allclose(bs, ref, atol=1e-6), np.abs(bs - ref).max()

        # 4. dense input gives the same fit as sparse
        assert np.allclose(fit(X[idx].toarray(), y[idx], w), bw, atol=1e-8)

    tr, te = metrics(beta, X, y), metrics(beta, Xt, yt)
    out = {"n_train": n, "d": d, "T_full_1thread_s": round(t_full, 3), "rank": rank,
           "max_abs_gradient": float(grad), "small_sample_rank": rs, "small_sample_missing_columns": int(missing.size),
           "train": tr, "test": te, "opt_mse": tr["mse"], "plot4_floor": abs(te["mse"] / tr["mse"] - 1),
           "intercept": float(beta[0]), "norm_beta": float(np.linalg.norm(beta)),
           "norm_beta_no_intercept": float(np.linalg.norm(beta[1:]))}
    print("all checks passed")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    _self_test()

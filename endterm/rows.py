"""End-term step 4: row sketching, n -> m rows, all columns kept (PLAN2.md 3a, 3b; DECISIONS D4).

Two methods, both built from the training set only:

approx_leverage + leverage_rows (main method). The leverage of row i is ℓᵢ = xᵢᵀ(XᵀX)⁻¹xᵢ, with
  Σℓᵢ = d. Exact scores need XᵀX, which costs as much as full OLS, so they are approximated
  (Drineas et al. 2012):
    1. CountSketch Π₁ with r₁ rows: each training row goes, with a random ±1 sign, into one of r₁
       buckets; Π₁X is r₁ × d. QR of Π₁X gives R with RᵀR ≈ XᵀX.
    2. ℓ̃ᵢ = ‖xᵢ R⁻¹ Π₂‖², with Π₂ a d × r₂ Gaussian scaled by 1/√r₂ (Johnson–Lindenstrauss on the
       row norms, so the pass over X multiplies by r₂ columns, not d).
  Then m rows are drawn with replacement with pᵢ = ℓ̃ᵢ/Σℓ̃ and weight 1/(m·pᵢ); repeated draws are
  merged into one row with the summed weight (sample_rows, shared with the coreset).
countsketch_rows (sketch-and-solve). Each training row, with a random ±1 sign, is added into one of
  m buckets, giving (SX, Sy) with m rows; plain OLS on it, no weights. SX is kept sparse: at large m
  a bucket holds a few filings, so most of its 182 entries are 0.

Run as a script for a small, untimed check on a random slice of the training set: approximate vs
exact leverage, unbiased weights, and the CountSketch Gram matrix. Full-size checks and timings
are run separately (they must not run beside another heavy job).
"""
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp

R1_PER_COLUMN = 20  # r₁ = 20·d sketch rows for the QR (PLAN2 3b; checked against exact scores)
R2 = 20  # JL dimension for the row norms


def countsketch(n, r, rng):
    """r × n CountSketch matrix: one random ±1 per column (= per training row)."""
    bucket = rng.integers(0, r, size=n)
    sign = rng.choice(np.array([-1.0, 1.0]), size=n)
    return sp.csr_matrix((sign, (bucket, np.arange(n))), shape=(r, n))


def countsketch_dense(X, r, rng):
    """Π₁X as a dense r × d array, for a CSR X: each non-zero x_ij is added, with its row's sign,
    into cell (bucket of row i, j). Same result as countsketch(n, r) @ X, without the general
    sparse product (0.33 s instead of 0.52 s on the full training matrix)."""
    n, d = X.shape
    bucket = rng.integers(0, r, size=n)
    sign = rng.choice(np.array([-1.0, 1.0]), size=n)
    per_row = np.diff(X.indptr)
    cell = np.repeat(bucket, per_row) * d + X.indices
    return np.bincount(cell, weights=X.data * np.repeat(sign, per_row), minlength=r * d).reshape(r, d)


def approx_leverage(X, rng, r1=None, r2=R2, chunk=None):
    """Approximate leverage scores ℓ̃ (length n) of the rows of a CSR X.
    The scoring pass runs in one block (n × r₂ floats, ~420 MB on the full training set), which
    is faster than slicing X; pass chunk to bound memory instead."""
    n, d = X.shape
    r1 = r1 or R1_PER_COLUMN * d
    R = sl.qr(countsketch_dense(X, r1, rng), mode="r", check_finite=False)[0][:d]
    P2 = rng.standard_normal((d, r2)) / np.sqrt(r2)
    M = sl.solve_triangular(R, P2, check_finite=False)  # R⁻¹ Π₂, d × r₂
    if chunk is None:
        Z = np.asarray(X @ M)
        return np.einsum("ij,ij->i", Z, Z)
    lev = np.empty(n)
    for a in range(0, n, chunk):
        Z = np.asarray(X[a:a + chunk] @ M)
        lev[a:a + chunk] = np.einsum("ij,ij->i", Z, Z)
    return lev


def exact_leverage(X):
    """Exact ℓᵢ = xᵢᵀ(XᵀX)⁺xᵢ, for checks only (as costly as full OLS)."""
    G = (X.T @ X).toarray()
    Gp = np.linalg.pinv(G, hermitian=True)
    return np.asarray(X.multiply(X @ Gp).sum(axis=1)).ravel()


def sample_rows(p, m, rng):
    """m draws with replacement with probabilities p; repeats merged.
    Returns distinct row indices and weights vᵢ = (times drawn)/(m·pᵢ), so Σ vᵢ fᵢ estimates Σ fᵢ."""
    draws = rng.choice(p.size, size=m, replace=True, p=p)
    idx, count = np.unique(draws, return_counts=True)
    return idx, count / (m * p[idx])


def leverage_rows(m, lev, rng):
    return sample_rows(lev / lev.sum(), m, rng)


def countsketch_rows(X, y, m, rng):
    S = countsketch(X.shape[0], m, rng)
    return (S @ X).tocsr(), np.asarray(S @ y).ravel()


def _self_test(n_slice=60_000):
    import json

    from threadpoolctl import threadpool_limits

    from data import OUT
    from model import fit, mse

    X = sp.load_npz(OUT / "X_train.npz").tocsr()
    y = np.load(OUT / "y_train.npy")
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(X.shape[0], n_slice, replace=False))
    X, y = X[rows], y[rows]
    keep = np.flatnonzero(np.diff(X.tocsc().indptr) > 0)  # columns present in the slice
    X = X[:, keep].tocsr()
    n, d = X.shape
    out = {"n_slice": n, "d_slice": d}
    with threadpool_limits(1):
        lev = exact_leverage(X)
        out["sum_exact_leverage"] = float(lev.sum())
        for r1 in (R1_PER_COLUMN * d, 5 * d):
            lt = approx_leverage(X, np.random.default_rng(1), r1=r1)
            ratio = lt / lev
            out[f"r1={r1}"] = {"corr": float(np.corrcoef(lt, lev)[0, 1]), "sum": float(lt.sum()),
                               "ratio_p01_p50_p99": np.quantile(ratio, [0.01, 0.5, 0.99]).round(3).tolist(),
                               "ratio_min_max": [float(ratio.min()), float(ratio.max())]}
        lt = approx_leverage(X, np.random.default_rng(1))
        assert out[f"r1={R1_PER_COLUMN * d}"]["corr"] > 0.9

        # rare rows get high leverage: the rarest column's rows vs the rest
        csc = X.tocsc()
        rare_col = int(np.argmin(np.diff(csc.indptr)))
        rare_rows = csc.indices[csc.indptr[rare_col]:csc.indptr[rare_col + 1]]
        out["rarest_column_rows"] = int(rare_rows.size)
        out["mean_leverage_rarest_rows_vs_all"] = [float(lt[rare_rows].mean()), float(lt.mean())]

        # weights: Σ vᵢ xᵢxᵢᵀ is an unbiased estimate of XᵀX (average over draws)
        G = (X.T @ X).toarray()
        acc = np.zeros_like(G)
        reps = 20
        for k in range(reps):
            idx, v = leverage_rows(5_000, lt, np.random.default_rng(100 + k))
            Xs = X[idx]
            acc += (Xs.T @ sp.diags(v) @ Xs).toarray()
        out["leverage_gram_rel_error_avg20"] = float(np.linalg.norm(acc / reps - G) / np.linalg.norm(G))

        # CountSketch: E[SᵀS] = I, so (SX)ᵀSX estimates XᵀX; OLS on (SX, Sy) approaches full OLS
        beta = fit(X, y)
        opt = mse(beta, X, y)
        out["train_gap_vs_full"] = {}
        for m in (2_000, 20_000):
            SX, Sy = countsketch_rows(X, y, m, np.random.default_rng(7))
            out["train_gap_vs_full"][f"countsketch m={m}"] = mse(fit(SX, Sy), X, y) / opt - 1
            idx, v = leverage_rows(m, lt, np.random.default_rng(7))
            out["train_gap_vs_full"][f"leverage m={m}"] = mse(fit(X[idx], y[idx], v), X, y) / opt - 1
            u = np.random.default_rng(7).integers(0, n, m)
            out["train_gap_vs_full"][f"uniform m={m}"] = mse(fit(X[u], y[u]), X, y) / opt - 1
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    _self_test()

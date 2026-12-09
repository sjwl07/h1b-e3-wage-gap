"""End-term step 6: the experiment (PLAN2.md code structure, 5a, 5b).

Full OLS on the whole training set gives x*, opt = MSE_train(x*) and T_full (median of 5). Then, in
each of 5 repeats with new seeds, for every size m and every method, build the summary (timed),
train the same OLS on it (timed) and record every metric for every method:
  methods: leverage (approximate leverage-score sampling), countsketch (sketch-and-solve),
           coreset (sensitivity sampling), uniform (the one baseline for all plots)
  metrics: test RMSE and R²; Plot 3 gap MSE_train(y*)/opt − 1; Plot 4 gap |MSE_test(y*)/opt − 1|
           (guideline) and |MSE_test(y*)/MSE_test(x*) − 1| (extra panel); Plot 5 ‖y* − x*‖/‖x*‖
           with and without the intercept; distinct rows; rank of the summary; T_build, T_train.

Timing (PLAN2 5b): 1 thread for everything; time.perf_counter; one warm-up of every method first.
T_build of leverage and coreset includes their one-off scoring (approximate leverage; 5 rough fits +
sensitivities), charged in full at every m, plus sampling and extracting the rows. T_build of
uniform = drawing indices + extracting rows; of countsketch = forming (SX, Sy). Loading data and
predicting on the test set are never timed. The test set is only scored.

Seeds: every random step has its own generator, seeded from (repeat, step, m), so results don't
depend on the order of the loops.

Outputs (endterm/results/): results.csv (one row per repeat × m × method), run_summary.json (full
model, roughness α, S, sensitivity distributions, one-off times, machine), lev_rep{r}.npy and
sens_rep{r}.npy (float32 score vectors, for the histogram without rerunning).
"""
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from coreset import N0, coreset, rough_models, sensitivities, sensitivity_summary, uniform_rows
from data import load_model_data
from model import fit, metrics, mse
from rows import approx_leverage, countsketch_rows, leverage_rows

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SIZES = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 250_000]
REPEATS = [1, 2, 3, 4, 5]
METHODS = ["leverage", "countsketch", "coreset", "uniform"]
STEP = {"leverage_scores": 0, "rough_models": 1, "leverage": 2, "countsketch": 3, "coreset": 4, "uniform": 5}


def rng_for(rep, step, m=0):
    return np.random.default_rng([rep, STEP[step], m])


def timed(f):
    t = time.perf_counter()
    r = f()
    return r, time.perf_counter() - t


def machine():
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as fh:
            cpu = next(line.split(":", 1)[1].strip() for line in fh if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    try:
        ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (ValueError, OSError):
        ram_gb = None
    return {"cpu": cpu, "logical_cores": os.cpu_count(), "ram_gb": ram_gb, "python": sys.version.split()[0],
            "numpy": np.__version__, "threads_used": 1}


def build(method, X, y, m, rep, lev=None, s=None):
    """Returns (X_summary, y_summary, weights or None, distinct rows or None)."""
    rng = rng_for(rep, method, m)
    if method == "countsketch":
        SX, Sy = countsketch_rows(X, y, m, rng)
        return SX, Sy, None, None
    if method == "leverage":
        idx, v = leverage_rows(m, lev, rng)
    elif method == "coreset":
        idx, v = coreset(m, s, rng)
    else:
        idx, v = uniform_rows(X.shape[0], m, rng)
    return X[idx], y[idx], v, idx.size


def main(smoke=False):
    sizes, repeats = (SIZES[:2], REPEATS[:2]) if smoke else (SIZES, REPEATS)
    os.makedirs(RESULTS, exist_ok=True)
    X, y, Xt, yt, meta = load_model_data()
    n, d = X.shape

    with threadpool_limits(1):
        blas = [{k: i.get(k) for k in ("internal_api", "num_threads")} for i in threadpool_info()]
        # ---- warm-up: every code path once, untimed, on a random 300k-row slice (rows are stored
        # by year, so a head slice would have empty year columns)
        w = np.sort(rng_for(0, "uniform").choice(n, 300_000, replace=False))
        Xw, yw = X[w], y[w]
        fit(Xw, yw)
        lev_w = approx_leverage(Xw, rng_for(0, "leverage_scores"))
        s_w, _, _ = sensitivities(Xw, yw, rough_models(Xw, yw, rng_for(0, "rough_models")))
        for meth in METHODS:
            Xs, ys, v, _ = build(meth, Xw, yw, 2_000, 0, lev_w, s_w)
            fit(Xs, ys, v)
        del Xw, yw, lev_w, s_w

        # ---- full model
        ts = []
        for _ in range(5):
            beta_full, t = timed(lambda: fit(X, y))
            ts.append(t)
        T_full = float(np.median(ts))
        opt = mse(beta_full, X, y)
        mse_test_full = mse(beta_full, Xt, yt)
        norm_full = float(np.linalg.norm(beta_full))
        norm_full_ni = float(np.linalg.norm(beta_full[1:]))
        print(f"full OLS: T_full={T_full:.3f}s  opt={opt:.5f}  test MSE={mse_test_full:.5f}", flush=True)

        rows, per_rep = [], []
        for rep in repeats:
            lev, T_lev = timed(lambda: approx_leverage(X, rng_for(rep, "leverage_scores")))

            def score_coreset():
                betas = rough_models(X, y, rng_for(rep, "rough_models"))
                return betas, sensitivities(X, y, betas)
            (betas, (s, S, F)), T_sens = timed(score_coreset)

            alphas = [Ft / n / opt for Ft in F]
            per_rep.append({"repeat": rep, "T_leverage_scores": T_lev, "T_coreset_scores": T_sens,
                            "alpha_per_rough_model": alphas, "alpha_max": max(alphas),
                            "leverage_sum": float(lev.sum()), "sensitivity": sensitivity_summary(s, S)})
            np.save(os.path.join(RESULTS, f"lev_rep{rep}.npy"), lev.astype(np.float32))
            np.save(os.path.join(RESULTS, f"sens_rep{rep}.npy"), s.astype(np.float32))
            print(f"rep {rep}: leverage scores {T_lev:.3f}s, coreset scores {T_sens:.3f}s, "
                  f"alpha_max={max(alphas):.4f}, S={S:.3f}", flush=True)

            one_off = {"leverage": T_lev, "coreset": T_sens, "countsketch": 0.0, "uniform": 0.0}
            for m in sizes:
                for meth in METHODS:
                    (Xs, ys, v, distinct), t_sample = timed(lambda: build(meth, X, y, m, rep, lev, s))
                    (b, rank), T_train = timed(lambda: fit(Xs, ys, v, return_rank=True))
                    te = metrics(b, Xt, yt)
                    mse_tr = mse(b, X, y)
                    diff = b - beta_full
                    rows.append({
                        "repeat": rep, "m": m, "method": meth, "distinct_rows": distinct, "rank": rank,
                        "T_build": one_off[meth] + t_sample, "T_sample": t_sample, "T_train": T_train,
                        "test_rmse": te["rmse"], "test_r2": te["r2"], "test_mse": te["mse"], "train_mse": mse_tr,
                        "gap_train": mse_tr / opt - 1,
                        "gap_test": abs(te["mse"] / opt - 1),
                        "gap_test_vs_full_test": abs(te["mse"] / mse_test_full - 1),
                        "rel_l2": float(np.linalg.norm(diff)) / norm_full,
                        "rel_l2_no_intercept": float(np.linalg.norm(diff[1:])) / norm_full_ni,
                    })
                last = [r for r in rows if r["m"] == m and r["repeat"] == rep]
                print(f"  m={m:>7,}: " + "  ".join(f"{r['method']} rmse={r['test_rmse']:.4f} "
                                                    f"gap={r['gap_train']:.4f}" for r in last), flush=True)

    if smoke:
        print("smoke run OK; nothing written except score vectors")
        return
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "results.csv"), index=False)
    summary = {
        "full_model": {"T_full_median": T_full, "T_full_runs": ts, "opt_train_mse": opt,
                       "test_mse": mse_test_full, "test": metrics(beta_full, Xt, yt), "train": metrics(beta_full, X, y),
                       "plot4_reference_gap": abs(mse_test_full / opt - 1), "norm_beta": norm_full,
                       "norm_beta_no_intercept": norm_full_ni, "intercept": float(beta_full[0])},
        "n_train": n, "n_test": Xt.shape[0], "d": d, "sizes": sizes, "repeats": repeats, "methods": METHODS,
        "rough_model_rows": N0, "per_repeat": per_rep, "machine": machine(), "thread_pools": blas,
    }
    with open(os.path.join(RESULTS, "run_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print("wrote results.csv and run_summary.json")


if __name__ == "__main__":
    main(smoke="--smoke" in sys.argv)

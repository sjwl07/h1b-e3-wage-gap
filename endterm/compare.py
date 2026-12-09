"""End-term step 3: comparison model for slide 2 (PLAN2.md 1c).

Full OLS (model.py) beside histogram gradient boosting, both trained on the whole training set and
scored once on the test set. Boosting gets the same rows and features as OLS, as raw columns with
native categorical support (the one-hot matrix would have to be densified: ~3.7 GB).

Tuning, on the training set only (DECISIONS D12):
  fit on the 90% of training rows outside the employer-grouped validation slice (data.py),
  early-stop on the slice, small grid over tree size; all cores (tuning time is not reported).
  Boosting's own early stopping is not used: it holds out a random 10% of rows, and filings of one
  employer are near-copies, so that split would leak and pick too many trees.
Final: refit on the whole training set with the best settings and the number of trees found in
  tuning, no early stopping. Both final fits are timed on 1 thread (PLAN2 5b), so the times are
  comparable; boosting is also timed on all cores, for information.

Outputs: endterm/results/compare.json, compare.md
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from data import CATEGORICAL, OUT, load_model_data
from model import fit, metrics
from config import SEED  # data.py puts src/ on the path

RESULTS = OUT.parent.parent / "endterm" / "results"
GRID = [{"max_leaf_nodes": L, "min_samples_leaf": s} for L in (31, 127, 255) for s in (20, 200)]
LEARNING_RATE = 0.1
MAX_ITER = 1000
N_ITER_NO_CHANGE = 20
CAT = CATEGORICAL + ["quarter"]


def load_gb():
    tr = pd.read_parquet(OUT / "gb_train.parquet")
    te = pd.read_parquet(OUT / "gb_test.parquet")
    for c in CAT:  # categories fixed from the training set; unseen test levels become NaN
        dtype = pd.CategoricalDtype(sorted(tr[c].unique()))
        tr[c], te[c] = tr[c].astype(dtype), te[c].astype(dtype)
    feats = [c for c in tr.columns if c != "y"]
    return tr[feats], tr["y"].to_numpy(), te[feats], te["y"].to_numpy()


def gb(**kw):
    return HistGradientBoostingRegressor(learning_rate=LEARNING_RATE, categorical_features="from_dtype",
                                         random_state=SEED, **kw)


def rmse_r2(y, p):
    m = float(np.mean((y - p) ** 2))
    return {"mse": m, "rmse": m ** 0.5, "r2": 1.0 - m / float(np.var(y))}


def main(smoke=False):
    """smoke=True: one grid point, 20 trees, nothing written; checks the script end to end."""
    global GRID, MAX_ITER
    if smoke:
        GRID, MAX_ITER = GRID[:1], 20
    RESULTS.mkdir(parents=True, exist_ok=True)
    Xtr, ytr, Xte, yte = load_gb()
    val = np.load(OUT / "val_mask.npy")

    # ---- tuning on the training set
    tuning = []
    for params in GRID:
        t = time.perf_counter()
        m = gb(max_iter=MAX_ITER, early_stopping=True, n_iter_no_change=N_ITER_NO_CHANGE, **params)
        m.fit(Xtr[~val], ytr[~val], X_val=Xtr[val], y_val=ytr[val])
        row = {**params, "n_iter": int(m.n_iter_), "val": rmse_r2(ytr[val], m.predict(Xtr[val])),
               "seconds_all_cores": round(time.perf_counter() - t, 1)}
        tuning.append(row)
        print(json.dumps(row))
    best = min(tuning, key=lambda r: r["val"]["rmse"])
    best_params = {k: best[k] for k in ("max_leaf_nodes", "min_samples_leaf")}

    # ---- OLS on the same validation split, for a like-for-like validation number
    X, y, Xt, yt, meta = load_model_data()
    b_val = fit(X[np.flatnonzero(~val)], y[~val])
    ols_val = metrics(b_val, X[np.flatnonzero(val)], y[val])

    # ---- final fits on the whole training set
    with threadpool_limits(1):
        fit(X[:100_000], y[:100_000])  # warm-up
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            beta = fit(X, y)
            ts.append(time.perf_counter() - t)
        t_ols = float(np.median(ts))

        final = gb(max_iter=best["n_iter"], early_stopping=False, **best_params)
        t = time.perf_counter()
        final.fit(Xtr, ytr)
        t_gb_1 = time.perf_counter() - t
    t = time.perf_counter()
    gb(max_iter=best["n_iter"], early_stopping=False, **best_params).fit(Xtr, ytr)
    t_gb_all = time.perf_counter() - t

    out = {
        "ols": {"train": metrics(beta, X, y), "test": metrics(beta, Xt, yt), "validation": ols_val,
                "train_seconds_1_thread": t_ols, "parameters": X.shape[1]},
        "gradient_boosting": {
            "settings": {**best_params, "n_iter": best["n_iter"], "learning_rate": LEARNING_RATE},
            "train": rmse_r2(ytr, final.predict(Xtr)), "test": rmse_r2(yte, final.predict(Xte)),
            "validation": best["val"],
            "train_seconds_1_thread": t_gb_1, "train_seconds_all_cores": t_gb_all},
        "tuning": tuning, "n_train": len(ytr), "n_test": len(yte), "n_val": int(val.sum()),
    }
    assert len(ytr) == meta["n_train"] and len(yte) == meta["n_test"]
    if smoke:
        print(json.dumps({k: out[k] for k in ("ols", "gradient_boosting")}, indent=1))
        return
    (RESULTS / "compare.json").write_text(json.dumps(out, indent=1))

    o, g = out["ols"], out["gradient_boosting"]
    md = ["# Slide 2: full OLS vs gradient boosting (whole training set, scored on the test set)", "",
          "| model | test RMSE | test R² | train R² | validation RMSE | training time, 1 thread |",
          "|---|---|---|---|---|---|",
          f"| OLS, {o['parameters']} coefficients | {o['test']['rmse']:.4f} | {o['test']['r2']:.3f} | "
          f"{o['train']['r2']:.3f} | {o['validation']['rmse']:.4f} | {o['train_seconds_1_thread']:.2f} s |",
          f"| gradient boosting, {g['settings']['n_iter']} trees × {g['settings']['max_leaf_nodes']} leaves | "
          f"{g['test']['rmse']:.4f} | {g['test']['r2']:.3f} | {g['train']['r2']:.3f} | "
          f"{g['validation']['rmse']:.4f} | {g['train_seconds_1_thread']:.1f} s |", "",
          f"RMSE is in log wage, so {o['test']['rmse']:.3f} ≈ a typical miss of "
          f"{100 * (np.exp(o['test']['rmse']) - 1):.0f}% of the wage. Boosting on all {os.cpu_count()} cores: "
          f"{g['train_seconds_all_cores']:.1f} s.", "",
          "## Tuning (fit on 90% of training, early stopping on the employer-grouped 10% validation slice)", "",
          "| max leaves | min samples per leaf | trees | validation RMSE | validation R² | seconds (all cores) |",
          "|---|---|---|---|---|---|"]
    md += [f"| {r['max_leaf_nodes']} | {r['min_samples_leaf']} | {r['n_iter']} | {r['val']['rmse']:.4f} | "
           f"{r['val']['r2']:.3f} | {r['seconds_all_cores']} |" for r in tuning]
    (RESULTS / "compare.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(smoke="--smoke" in sys.argv)

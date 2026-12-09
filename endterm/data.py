"""End-term step 1: cleaned train/test -> OLS model matrix (PLAN2.md, decision 2).

Train = the midterm exploration set (80%), test = the confirmation set (20%): the same
employer-grouped split (seed 42) and the same exploration-fitted cleaning rules, reused unchanged.

Rows
  train: valid log_pw (drops FY2019, IQR wage outliers, invalid or blank wages), a known worksite
         a known employer (74 rows have a blank employer name, so their filing volume is undefined)
         and a known full_time (5 rows; none in test).
  test:  drop FY2019, invalid wages and rows with no worksite, but KEEP the rows flagged as IQR
         outliers (the flag is computed from the test wage, so dropping them would flatter test
         RMSE), scored on their unmasked wage. Only gross errors outside the fixed, pre-set bounds
         $15,000-$1,000,000 a year are dropped.
Columns
  removed: target and target-derived (log_pw, pw_outlier, unit_relabelled), FY2019-only columns,
           case_status and its dummies (decided after the wage is set), worksite_missing (constant
           once rows without a worksite are gone), worksite_region (determined by worksite_state).
  n_identical: recomputed without prevailing_wage, wage_offered_fy2019 and case_status (the
           midterm version groups on the wage itself), within each set; logged like employer volume.
  unit_of_pay: as filed (raw file), not the relabelled one, which was set by looking at the wage.
  one-hot, one reference level each (the most common training level): fiscal_year, visa_class,
           full_time, unit_of_pay, worksite_state, employer_state, soc_group. quarter: Q2-Q4 only
           (blank = FY2017-18 and Q1+..+Q4 = FY2020-22, so both blank and Q1 are dropped).
  numeric: log n_identical and log employer volume, standardised with training mean / SD.
  flags:   same_state, is_senior, is_lead, is_manager, is_junior. Plus an intercept column.
Checks: rank(XᵀX) = d on the training matrix, or the script stops.

Outputs (data/model/): X_train.npz, X_test.npz (CSR), y_train.npy, y_test.npy, val_mask.npy,
gb_train.parquet / gb_test.parquet (the same rows as raw columns, for gradient boosting),
meta.json (sizes, row counts dropped, feature names, reference levels, scaling).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from clean import MAX_ANNUAL, MIN_ANNUAL_FIGURE, PAY_MULT, SOURCE_COLS  # noqa: E402
from config import CONFIRM_PATH, DATA_PROCESSED, EXPLORE_PATH, ROOT, SEED  # noqa: E402

OUT = ROOT / "data" / "model"
VAL_FRACTION = 0.10

CLEAN_COLS = ["fiscal_year", "quarter", "visa_class", "employer_key", "full_time", "worksite_state",
              "employer_state", "soc_group", "prevailing_wage", "unit_of_pay", "log_pw", "pw_outlier",
              "worksite_missing", "same_state", "log_employer_volume",
              "is_senior", "is_lead", "is_manager", "is_junior"]
CATEGORICAL = ["fiscal_year", "visa_class", "full_time", "unit_filed", "worksite_state", "employer_state",
               "soc_group"]
QUARTERS_KEPT = ["Q2", "Q3", "Q4"]
NUMERIC = ["log_n_identical", "log_employer_volume"]
FLAGS = ["same_state", "is_senior", "is_lead", "is_manager", "is_junior"]
GB_COLS = CATEGORICAL + ["quarter"] + NUMERIC + FLAGS
BLANK = "<blank>"
NO_WAGE_FIELDS = [c for c in SOURCE_COLS if c not in ("prevailing_wage", "wage_offered_fy2019", "case_status")]


def load(raw_path, clean_path):
    raw = pd.read_parquet(raw_path, columns=NO_WAGE_FIELDS + ["employer_key"])
    cl = pd.read_parquet(clean_path, columns=CLEAN_COLS)
    key = lambda s: s.astype(str).fillna(BLANK).to_numpy()  # noqa: E731
    assert len(raw) == len(cl) and (raw["fiscal_year"].to_numpy() == cl["fiscal_year"].to_numpy()).all() \
        and (key(raw["employer_key"]) == key(cl["employer_key"])).all(), \
        "raw and cleaned files are not row-aligned"
    # copies of a filing in every source field except wage and decision, counted within this set
    # (exact: the split is grouped by employer, so all of an employer's filings are on one side)
    n_id = raw.groupby(NO_WAGE_FIELDS, observed=True, dropna=False)["fiscal_year"].transform("size")
    cl["log_n_identical"] = np.log(n_id.to_numpy(float))
    cl["unit_filed"] = raw["unit_of_pay"].to_numpy()
    return cl


def select_rows(df, is_test):
    counts = {"rows_in": len(df)}
    keep = df["fiscal_year"] != 2019
    counts["dropped_fy2019"] = int((~keep).sum())
    if not is_test:
        y = df["log_pw"]
        bad = keep & y.isna()
        counts["dropped_no_valid_wage (IQR outlier, invalid or blank)"] = int(bad.sum())
    else:
        # unmasked annual wage: prevailing_wage is NaN only for invalid wages (step 4 of cleaning);
        # unit_of_pay here is the corrected unit, used only to put the target on a yearly scale
        annual = df["prevailing_wage"] * df["unit_of_pay"].astype(str).map(PAY_MULT).astype(float)
        y = np.log(annual)
        invalid = keep & annual.isna()
        gross = keep & annual.notna() & ~annual.between(MIN_ANNUAL_FIGURE, MAX_ANNUAL)
        counts["dropped_invalid_wage"] = int(invalid.sum())
        counts["dropped_outside_fixed_bounds"] = int(gross.sum())
        counts["kept_iqr_outliers"] = int((keep & ~invalid & ~gross & (df["pw_outlier"] == 1)).sum())
        bad = invalid | gross
    keep &= ~bad
    no_ws = keep & (df["worksite_missing"] == 1)
    counts["dropped_no_worksite"] = int(no_ws.sum())
    keep &= ~no_ws
    # blank employer name: filing volume is undefined (the midterm count skips blank keys)
    no_emp = keep & (df["employer_key"].isna() | df["log_employer_volume"].isna())
    counts["dropped_no_employer"] = int(no_emp.sum())
    keep &= ~no_emp
    # blank full_time: 5 training rows, none in test; as its own column it would be absent from
    # almost every summary and only add noise to Plot 5
    no_ft = keep & df["full_time"].isna()
    counts["dropped_no_full_time"] = int(no_ft.sum())
    keep &= ~no_ft
    counts["rows_out"] = int(keep.sum())
    out = df.loc[keep].reset_index(drop=True)
    out["y"] = y[keep].to_numpy(float)
    for c in CATEGORICAL + ["quarter"]:
        out[c] = out[c].astype(str).where(out[c].notna(), BLANK)
    out["same_state"] = out["same_state"].astype("int8")
    return out, counts


def fit_encoding(tr):
    """Levels, reference levels and scaling, all from the training set."""
    enc = {"levels": {}, "reference": {}, "scale": {}}
    for c in CATEGORICAL:
        vc = tr[c].value_counts()
        enc["reference"][c] = vc.index[0]
        enc["levels"][c] = sorted(vc.index[1:])
    for c in NUMERIC:
        enc["scale"][c] = (float(tr[c].mean()), float(tr[c].std()))
    names = ["intercept"]
    names += [f"{c}={lv}" for c in CATEGORICAL for lv in enc["levels"][c]]
    names += [f"quarter={q}" for q in QUARTERS_KEPT] + NUMERIC + FLAGS
    enc["names"] = names
    return enc


def build_matrix(df, enc):
    n = len(df)
    rows, cols, vals = [np.arange(n)], [np.zeros(n, np.int64)], [np.ones(n)]
    col = 1

    def add_onehot(series, levels):
        nonlocal col
        # -1 = reference or unseen level (all zeros in this group)
        code = series.map({lv: i for i, lv in enumerate(levels)}).fillna(-1).to_numpy(np.int64)
        hit = code >= 0
        rows.append(np.flatnonzero(hit))
        cols.append(col + code[hit].astype(np.int64))
        vals.append(np.ones(hit.sum()))
        col += len(levels)

    for c in CATEGORICAL:
        add_onehot(df[c], enc["levels"][c])
    add_onehot(df["quarter"], QUARTERS_KEPT)
    for c in NUMERIC:
        mu, sd = enc["scale"][c]
        rows.append(np.arange(n))
        cols.append(np.full(n, col, np.int64))
        vals.append((df[c].to_numpy(float) - mu) / sd)
        col += 1
    for c in FLAGS:
        v = df[c].to_numpy(float)
        nz = np.flatnonzero(v)
        rows.append(nz)
        cols.append(np.full(len(nz), col, np.int64))
        vals.append(v[nz])
        col += 1
    assert col == len(enc["names"])
    X = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, col))
    X.sum_duplicates()
    X.eliminate_zeros()  # standardised numerics that happen to be exactly 0
    return X


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr, c_tr = select_rows(load(EXPLORE_PATH, DATA_PROCESSED / "explore_clean.parquet"), is_test=False)
    te, c_te = select_rows(load(CONFIRM_PATH, DATA_PROCESSED / "confirm_clean.parquet"), is_test=True)

    enc = fit_encoding(tr)
    X_tr, X_te = build_matrix(tr, enc), build_matrix(te, enc)
    d = X_tr.shape[1]

    G = (X_tr.T @ X_tr).toarray()
    rank = int(np.linalg.matrix_rank(G))
    cond = float(np.linalg.cond(G))
    if rank != d:
        raise SystemExit(f"XᵀX has rank {rank} < d = {d}: a column is collinear with others")

    # validation slice for gradient boosting only, grouped by employer
    gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRACTION, random_state=SEED)
    _, val_idx = next(gss.split(np.zeros(len(tr)), groups=tr["employer_key"].astype(str)))
    val_mask = np.zeros(len(tr), bool)
    val_mask[val_idx] = True

    unseen = {c: int((~te[c].isin(enc["levels"][c] + [enc["reference"][c]])).sum()) for c in CATEGORICAL}

    sp.save_npz(OUT / "X_train.npz", X_tr)
    sp.save_npz(OUT / "X_test.npz", X_te)
    np.save(OUT / "y_train.npy", tr["y"].to_numpy())
    np.save(OUT / "y_test.npy", te["y"].to_numpy())
    np.save(OUT / "val_mask.npy", val_mask)
    tr[GB_COLS + ["y"]].to_parquet(OUT / "gb_train.parquet", index=False)
    te[GB_COLS + ["y"]].to_parquet(OUT / "gb_test.parquet", index=False)

    meta = {
        "n_train": X_tr.shape[0], "n_test": X_te.shape[0], "d": d,
        "nnz_train": int(X_tr.nnz), "nnz_per_row_train": X_tr.nnz / X_tr.shape[0],
        "encoded_cells_train": X_tr.shape[0] * d,
        "rank_XtX": rank, "cond_XtX": cond,
        "rows_train": c_tr, "rows_test": c_te,
        "val_rows": int(val_mask.sum()), "val_employers": int(tr.loc[val_mask, "employer_key"].nunique()),
        "test_rows_with_unseen_level": unseen,
        "y_train_mean_sd": [float(tr["y"].mean()), float(tr["y"].std())],
        "y_test_mean_sd": [float(te["y"].mean()), float(te["y"].std())],
        "columns_per_group": {c: len(enc["levels"][c]) for c in CATEGORICAL}
                             | {"quarter": len(QUARTERS_KEPT), "numeric": len(NUMERIC), "flags": len(FLAGS)},
        "reference_levels": enc["reference"], "scale": enc["scale"], "feature_names": enc["names"],
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    show = {k: v for k, v in meta.items() if k not in ("feature_names", "scale")}
    print(json.dumps(show, indent=1))


def load_model_data():
    """X_train (CSR), y_train, X_test (CSR), y_test, meta: what every later script starts from."""
    meta = json.loads((OUT / "meta.json").read_text())
    return (sp.load_npz(OUT / "X_train.npz").tocsr(), np.load(OUT / "y_train.npy"),
            sp.load_npz(OUT / "X_test.npz").tocsr(), np.load(OUT / "y_test.npy"), meta)


if __name__ == "__main__":
    main()

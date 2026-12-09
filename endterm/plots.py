"""End-term step 7: figures and tables for the slides (PLAN2.md code structure, 4e, 5c, 6).

Reads results/results.csv and results/run_summary.json (nothing is rerun) and writes to
endterm/figures/ and results/:
  plot1_test_rmse.png      slide 3: test RMSE vs m; leverage, CountSketch, uniform; full-model line
  plot2_time.png           slide 4: T_full line; leverage T_train and T_build + T_train;
                           CountSketch and uniform T_build + T_train
  sensitivity_hist.png     slide 5: histogram of sᵢ/S, log x, 5 repeats overlaid, line at 1/n
  plot3_gap_train.png      slide 6: F(P, y*)/opt − 1, coreset vs uniform, log–log, fitted slope
  plot4_gap_test.png       slide 6: |F(P_test, y*)/F(P, x*) − 1| with the full model's gap as a
                           reference line; extra panel |F(P_test, y*)/F(P_test, x*) − 1|
  plot5_params.png         slide 7: ‖y* − x*‖/‖x*‖ (guideline, all coefficients), log–log, fitted
                           slopes beside Plot 3's; the no-intercept version is a constant multiple (D19)
  backup_all_methods.png   backup: Plots 3–5 for all four methods
  results/slides.md        speed-up table, sensitivity table, slopes, conclusion numbers (rule 5c)
Every curve: median of the 5 repeats with min–max bars (guideline). Slopes are fitted to the
log10 medians for m ≥ 10,000 (DECISIONS D18).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figures")

# validated categorical slots (dataviz reference palette, light mode) + neutral baseline
STYLE = {
    "leverage": {"color": "#257de0", "marker": "o", "label": "Leverage sampling"},
    "coreset": {"color": "#f47230", "marker": "s", "label": "Coreset (sensitivity)"},
    "countsketch": {"color": "#00b894", "marker": "^", "label": "CountSketch"},
    "uniform": {"color": "#8a8a8a", "marker": "D", "label": "Uniform (baseline)"},
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SLOPE_FROM = 10_000
RULE_5C = 0.01  # smallest m whose median test RMSE is within 1% of the full model's

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 11, "axes.titlesize": 12,
    "axes.labelsize": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "legend.frameon": False, "lines.linewidth": 2, "lines.solid_capstyle": "round",
})


def k_fmt(x, _):
    return f"{x / 1000:g}k" if x >= 1000 else f"{x:g}"


def setup_logx(ax, sizes):
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.xaxis.set_major_formatter(FuncFormatter(k_fmt))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("rows in the summary, m (log scale)")
    ax.grid(True, which="major", axis="both")
    ax.grid(False, which="minor")


def stats(df, col):
    g = df.groupby("m")[col]
    return g.median(), g.min(), g.max()


def curve(ax, df, method, col, label=None, end_label=True, **kw):
    st = STYLE[method]
    med, lo, hi = stats(df[df["method"] == method], col)
    ax.errorbar(med.index, med.values, yerr=[med.values - lo.values, hi.values - med.values],
                color=st["color"], marker=st["marker"], markersize=7, markeredgecolor="white",
                markeredgewidth=1.2, elinewidth=1.2, capsize=3, label=label or st["label"], zorder=3, **kw)
    if end_label:
        ax.annotate(label or st["label"], (med.index[-1], med.values[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    return med


def slope(med):
    m = med[med.index >= SLOPE_FROM]
    return float(np.polyfit(np.log10(m.index.values), np.log10(m.values), 1)[0])


def save(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(os.path.join(FIGS, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    r = pd.read_csv(os.path.join(RESULTS, "results.csv"))
    s = json.load(open(os.path.join(RESULTS, "run_summary.json")))
    full = s["full_model"]
    sizes = sorted(r["m"].unique())
    T_full = full["T_full_median"]
    rmse_full = full["test"]["rmse"]
    out_md = []

    # ---- Plot 1: test RMSE vs m
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for meth in ["leverage", "countsketch", "uniform"]:
        curve(ax, r, meth, "test_rmse", end_label=False)
    ax.axhline(rmse_full, color=INK, lw=1.2, zorder=2)
    ax.annotate(f"Full OLS ({s['n_train']:,} rows): {rmse_full:.4f}", (sizes[0], rmse_full),
                xytext=(0, 4), textcoords="offset points", va="bottom", fontsize=9, color=INK)
    setup_logx(ax, sizes)
    ax.set_ylabel("test RMSE (log wage)")
    ax.set_title("Plot 1 · Test RMSE vs summary size (median, min–max over 5 repeats)", loc="left")
    ax.legend(loc="upper right")
    ax.set_xlim(sizes[0] / 1.3, sizes[-1] * 1.3)
    save(fig, "plot1_test_rmse.png")

    # ---- Plot 2: time vs m (one log y axis: all quantities are seconds)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    r = r.assign(T_total=r["T_build"] + r["T_train"])
    curve(ax, r, "leverage", "T_total", label="Leverage: build + train")
    st = STYLE["leverage"]
    med, lo, hi = stats(r[r["method"] == "leverage"], "T_train")
    ax.errorbar(med.index, med.values, yerr=[med.values - lo.values, hi.values - med.values], color=st["color"],
                marker="o", markersize=7, markerfacecolor="white", markeredgecolor=st["color"], lw=1.2,
                ls=(0, (1, 1.5)), capsize=3, label="Leverage: train only", zorder=3)
    ax.annotate("Leverage: train only", (med.index[-1], med.values[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=9)
    curve(ax, r, "countsketch", "T_total", label="CountSketch: build + train")
    curve(ax, r, "uniform", "T_total", label="Uniform: build + train")
    ax.axhline(T_full, color=INK, lw=1.2, zorder=2)
    ax.annotate(f"Full OLS: {T_full:.2f} s", (sizes[0], T_full), xytext=(0, 6), textcoords="offset points",
                fontsize=9)
    ax.set_yscale("log")
    setup_logx(ax, sizes)
    ax.set_ylabel("seconds, 1 thread (log scale)")
    ax.set_title("Plot 2 · Training time vs summary size", loc="left")
    ax.set_xlim(sizes[0] / 1.3, sizes[-1] * 4.5)
    save(fig, "plot2_time.png")

    # speed-up table
    med_all = r.groupby(["m", "method"])[["T_build", "T_train", "T_total", "test_rmse", "test_r2"]].median()
    med_all["speedup"] = T_full / med_all["T_total"]
    sp_tab = med_all["speedup"].unstack()[["leverage", "coreset", "countsketch", "uniform"]]
    out_md += ["## Speed-up T_full / (T_build + T_train), median of 5 repeats", "",
               f"T_full = {T_full:.3f} s (median of 5, 1 thread). Build time of leverage and coreset includes "
               "their one-off scoring at every size.", "",
               "| m | " + " | ".join(sp_tab.columns) + " |", "|---" * (len(sp_tab.columns) + 1) + "|"]
    out_md += [f"| {m:,} | " + " | ".join(f"{v:.2f}×" for v in row) + " |" for m, row in sp_tab.iterrows()]
    one_off = pd.DataFrame(s["per_repeat"])[["T_leverage_scores", "T_coreset_scores"]].median()
    out_md += ["", f"One-off scoring (median): leverage {one_off['T_leverage_scores']:.3f} s, "
               f"coreset (5 rough fits + sensitivities) {one_off['T_coreset_scores']:.3f} s.", ""]

    # ---- sensitivity histogram + table
    n = s["n_train"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    sens = [np.load(os.path.join(RESULTS, f"sens_rep{p['repeat']}.npy")).astype(float) for p in s["per_repeat"]]
    allq = np.concatenate([x / x.sum() for x in sens])
    bins = np.logspace(np.log10(allq.min()) - 0.05, np.log10(allq.max()) + 0.05, 70)
    for i, x in enumerate(sens):
        ax.hist(x / x.sum(), bins=bins, histtype="step", lw=1.4, color=STYLE["coreset"]["color"],
                alpha=0.85, label="5 repeats (one outline each)" if i == 0 else None)
    ax.axvline(1 / n, color=INK, lw=1.2)
    ax.annotate("1/n (uniform probability)", (1 / n, ax.get_ylim()[1] * 0.92), xytext=(6, 0),
                textcoords="offset points", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("sampling probability sᵢ / S (log scale)")
    ax.set_ylabel("training rows")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:g}k" if v else "0"))
    ax.set_title("Coreset · distribution of sensitivities sᵢ / S", loc="left")
    ax.legend(loc="upper right", fontsize=9)
    save(fig, "sensitivity_hist.png")

    pr = s["per_repeat"]
    def mmm(vals, f="{:.4g}"):
        v = np.array(vals, float)
        return f"{f.format(np.median(v))} ({f.format(v.min())}–{f.format(v.max())})"
    keys = [("min", "min"), ("median", "median"), ("p90", "90th percentile"), ("p99", "99th percentile"),
            ("p999", "99.9th percentile"), ("max", "max")]
    out_md += ["## Coreset: rough models and sensitivities (median, min–max over 5 repeats)", "",
               f"Rough models: OLS on {s['rough_model_rows']:,} uniformly drawn training rows each, 5 per repeat.", "",
               "| quantity | value |", "|---|---|",
               f"| largest roughness α = F(P, x̃ₜ)/opt | {mmm([p['alpha_max'] for p in pr], '{:.4f}')} |",
               f"| total sensitivity S = Σ sᵢ (bounds 2–6) | {mmm([p['sensitivity']['S'] for p in pr], '{:.3f}')} |",
               f"| uniform probability 1/n | {1 / n:.3g} |"]
    out_md += [f"| sᵢ/S {lab} | {mmm([p['sensitivity'][k] for p in pr])} |" for k, lab in keys]
    out_md += [f"| share of S in the top 1% of rows | "
               f"{mmm([100 * p['sensitivity']['share_of_S_in_top_1pct'] for p in pr], '{:.1f}')}% |",
               f"| max sᵢ/S ÷ 1/n | {mmm([p['sensitivity']['max'] * n for p in pr], '{:.1f}')}× |", ""]

    # ---- Plot 3: training gap, log-log
    slopes = {}
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for meth in ["coreset", "uniform"]:
        med = curve(ax, r, meth, "gap_train", end_label=False)
        slopes[("gap_train", meth)] = slope(med)
        ax.annotate(f"{STYLE[meth]['label']}\nslope {slopes[('gap_train', meth)]:.2f}", (med.index[-1], med.values[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yscale("log")
    setup_logx(ax, sizes)
    ax.set_ylabel("F(P, y*) / opt − 1 (log scale)")
    ax.set_title("Plot 3 · Gap on the training set vs coreset size", loc="left")
    ax.legend(loc="upper right")
    ax.set_xlim(sizes[0] / 1.3, sizes[-1] * 4)
    save(fig, "plot3_gap_train.png")

    # ---- Plot 4: test gap (guideline) + extra panel
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    for meth in ["coreset", "uniform"]:
        curve(ax, r, meth, "gap_test", end_label=False)
    ax.axhline(full["plot4_reference_gap"], color=INK, lw=1.2, zorder=2)
    ax.annotate(f"full model's own gap: {full['plot4_reference_gap']:.3f}", (sizes[0], full["plot4_reference_gap"]),
                xytext=(0, -13), textcoords="offset points", fontsize=9)
    ax.legend(loc="upper right")
    setup_logx(ax, sizes)
    ax.set_ylabel("|F(P_test, y*) / F(P, x*) − 1|")
    ax.set_title("Plot 4 · Gap on the test set (guideline definition)", loc="left")
    ax.set_xlim(sizes[0] / 1.3, sizes[-1] * 1.3)
    ax.set_ylim(0, None)
    ax = axes[1]
    for meth in ["coreset", "uniform"]:
        curve(ax, r, meth, "gap_test_vs_full_test", end_label=False)
    ax.legend(loc="upper right")
    setup_logx(ax, sizes)
    ax.set_ylabel("|F(P_test, y*) / F(P_test, x*) − 1|")
    ax.set_title("Added by us · vs the full model's test loss", loc="left")
    ax.set_xlim(sizes[0] / 1.3, sizes[-1] * 1.3)
    ax.set_ylim(0, None)
    save(fig, "plot4_gap_test.png")

    # ---- Plot 5: parameter difference, log-log. The version without the intercept is the same
    # curve times ‖x*‖/‖x*₋₀‖ (the intercept's error is negligible), so it is a note, not a panel (D19)
    ratio = (r["rel_l2_no_intercept"] / r["rel_l2"]).agg(["min", "max"])
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for meth in ["coreset", "uniform"]:
        med = curve(ax, r, meth, "rel_l2", end_label=False)
        slopes[("rel_l2", meth)] = slope(med)
        slopes[("rel_l2_no_intercept", meth)] = slope(stats(r[r["method"] == meth], "rel_l2_no_intercept")[0])
        ax.annotate(f"{STYLE[meth]['label']}\nslope {slopes[('rel_l2', meth)]:.2f} "
                    f"(Plot 3: {slopes[('gap_train', meth)]:.2f})", (med.index[-1], med.values[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yscale("log")
    setup_logx(ax, sizes)
    ax.set_ylabel("‖y* − x*‖₂ / ‖x*‖₂ (log scale)")
    ax.set_title("Plot 5 · Parameter difference vs coreset size", loc="left")
    ax.text(0.0, -0.2, f"Without the intercept the values are {ratio['min']:.2f}–{ratio['max']:.2f}× these in every run "
            "(same curves, same slopes).", transform=ax.transAxes, fontsize=8.5, color=INK2, va="top")
    ax.legend(loc="upper right")
    ax.set_xlim(sizes[0] / 1.3, sizes[-1] * 5)
    save(fig, "plot5_params.png")
    out_md_plot5 = (f"Plot 5 without the intercept = guideline value × {ratio['min']:.3f}–{ratio['max']:.3f} in every run "
                    "(the intercept's error is negligible), so only the guideline panel is shown.")

    # ---- backup: Plots 3-5 for all four methods
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, col, title, logy in [(axes[0], "gap_train", "Training gap (Plot 3)", True),
                                 (axes[1], "gap_test", "Test gap (Plot 4)", False),
                                 (axes[2], "rel_l2_no_intercept", "Coefficient error, no intercept (Plot 5)", True)]:
        for meth in ["leverage", "coreset", "countsketch", "uniform"]:
            med = curve(ax, r, meth, col, end_label=False)
            slopes.setdefault((col, meth), slope(med))
        if col == "gap_test":
            ax.axhline(full["plot4_reference_gap"], color=INK, lw=1.2)
            ax.set_ylim(0, None)
        if logy:
            ax.set_yscale("log")
        setup_logx(ax, sizes)
        ax.set_title(title, loc="left")
    axes[0].legend(loc="lower left", fontsize=9)
    save(fig, "backup_all_methods.png")

    out_md += ["## Fitted slopes on log–log axes (medians, m ≥ 10,000)", "",
               "Least squares: F(P, y*) − opt = (y* − x*)ᵀXᵀX(y* − x*), so the training gap is quadratic in the "
               "parameter error: expect Plot 3 ≈ −1 and Plot 5 ≈ −½.", "",
               "| quantity | leverage | coreset | CountSketch | uniform |", "|---|---|---|---|---|"]
    for col, lab in [("gap_train", "Plot 3: training gap"), ("rel_l2", "Plot 5: ‖y* − x*‖/‖x*‖"),
                     ("rel_l2_no_intercept", "Plot 5: without intercept")]:
        vals = []
        for meth in ["leverage", "coreset", "countsketch", "uniform"]:
            if (col, meth) not in slopes:
                slopes[(col, meth)] = slope(stats(r[r["method"] == meth], col)[0])
            vals.append(f"{slopes[(col, meth)]:.2f}")
        out_md.append(f"| {lab} | " + " | ".join(vals) + " |")
    out_md += ["", out_md_plot5]

    # ---- conclusion numbers, rule 5c
    rm = med_all["test_rmse"].unstack()
    r2 = med_all["test_r2"].unstack()
    tt = med_all["T_total"].unstack()
    gtr = r.groupby(["m", "method"])["gap_train"].median().unstack()
    pl5 = r.groupby(["m", "method"])["rel_l2_no_intercept"].median().unstack()
    out_md += ["", f"## Conclusion: rule 5c (smallest m with median test RMSE within {RULE_5C:.0%} of full OLS)", "",
               f"Full OLS: test RMSE {rmse_full:.4f}, R² {full['test']['r2']:.4f}, T_full {T_full:.3f} s.", "",
               "| method | m | test RMSE (Δ vs full) | test R² (Δ) | build + train | time saved | speed-up | "
               "uniform at same m: RMSE / speed-up | training gap vs uniform | coefficient error vs uniform |",
               "|---|---|---|---|---|---|---|---|---|---|"]
    chosen = {}
    for meth in ["leverage", "coreset", "countsketch", "uniform"]:
        ok = rm[meth][rm[meth] <= (1 + RULE_5C) * rmse_full]
        m = int(ok.index.min()) if len(ok) else int(rm.index.max())
        chosen[meth] = m
        note = "" if len(ok) else " (rule not met; largest size)"
        out_md.append(
            f"| {meth}{note} | {m:,} | {rm.at[m, meth]:.4f} ({100 * (rm.at[m, meth] / rmse_full - 1):+.2f}%) | "
            f"{r2.at[m, meth]:.4f} ({r2.at[m, meth] - full['test']['r2']:+.4f}) | {tt.at[m, meth]:.3f} s | "
            f"{T_full - tt.at[m, meth]:.3f} s | {T_full / tt.at[m, meth]:.2f}× | "
            f"{rm.at[m, 'uniform']:.4f} / {T_full / tt.at[m, 'uniform']:.1f}× | "
            f"{gtr.at[m, meth] / gtr.at[m, 'uniform']:.2f}× | {pl5.at[m, meth] / pl5.at[m, 'uniform']:.2f}× |")
    out_md += ["", "Ratios < 1× in the last two columns mean the method beats uniform at the same m.", ""]

    with open(os.path.join(RESULTS, "slides.md"), "w") as fh:
        fh.write("# Numbers for the slides (from results.csv and run_summary.json)\n\n" + "\n".join(out_md) + "\n")
    print("\n".join(out_md))
    print("\nfigures:", sorted(os.listdir(FIGS)))


if __name__ == "__main__":
    main()

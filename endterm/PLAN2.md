# End-term plan

## Code structure

```
data.py        cleaned train/test (midterm split + rules) → model matrix (decision 2):
               rows with valid log_pw (test keeps flagged wage outliers); drop target /
               leaky / constant columns; n_identical recomputed without wage or status;
               one level dropped per category (quarter: blank and Q1); rank check;
               numeric columns standardised on train
               → X_train (sparse CSR), y_train, X_test, y_test; validation slice (for GB only)
model.py       fit(X, y, w=None) → β          # OLS: form XᵀWX, XᵀWy, solve; minimum-norm
                                               # least squares if rank-deficient; same everywhere
               predict(β, X)
               point_losses(β, X, y)           # fᵢ = (yᵢ − xᵢᵀβ)²
               mse(β, X, y)                    # F used in Plots 3–4 (mean)
rows.py        (sketching, rows n → m; all columns; training set only)
               approx_leverage(X, rng)         → ℓ̃      # CountSketch Π₁X → QR → R;
                                                         # ℓ̃ᵢ = ‖xᵢ R⁻¹ Π₂‖², Π₂ Gaussian d × r₂
               leverage_rows(n, m, ℓ̃, rng)     → idx, v  # pᵢ = ℓ̃ᵢ/Σℓ̃, m draws with replacement,
                                                         # v = 1/(m·pᵢ), repeats merged
               countsketch_rows(X, y, m, rng)  → SX, Sy  # each row hashed to 1 of m buckets, ±1
coreset.py     (rows, n → m; all columns)
               rough_models(X, y, rng)         → x̃₁..x̃₅ # OLS on 5 uniform samples, n₀ ≈ 10k
               sensitivities(X, y, x̃)          → s, S, α # sᵢ = maxₜ[fᵢ/F + 1/n], F = sum
               coreset(n, m, s, rng)           → idx, v  # m draws with replacement, v = 1/(m·pᵢ),
                                                         # repeats merged with summed weights
               uniform_rows(n, m, rng)         → idx, v  # pᵢ = 1/n; the one uniform baseline,
                                                         # shared by Plot 1 and Plots 3–5
compare.py     gradient boosting on full train (tuned on validation slice) → test RMSE, R², time
run.py         threads fixed to 1; warm-up run
  full OLS: fit on all of train → x*, opt, T_full (median of 5), test RMSE / R²
  for rep in 1..5:
      rng = seed(rep)
      ℓ̃ = approx_leverage(...)                               # full cost charged at every m
      x̃ = rough_models(...); s, S, α = sensitivities(...)   # full cost charged at every m
      for m in [1k, 2k, 5k, 10k, 20k, 50k, 100k, 250k]:
          for method in [leverage, countsketch, coreset, uniform]:
              build (timed) → (weighted) train (timed) → y*
              record: test RMSE, R², T_build, T_train, distinct rows,
                      MSE_train(y*)/opt − 1, |MSE_test(y*)/opt − 1| (Plot 4, guideline),
                      |MSE_test(y*)/MSE_test(x*) − 1| (extra panel),
                      ‖y* − x*‖/‖x*‖ (all coefficients, and without intercept)
              # every metric recorded for every method; the slides use
              # Plot 1–2: leverage, countsketch, uniform; Plots 3–5: coreset, uniform
  → results.csv, lev_rep{1..5}.npy, sens_rep{1..5}.npy (float32), alphas, S
plots.py       results → medians and min–max →
               Plot 1 (test RMSE vs m), Plot 2 (time vs m) + speed-up table,
               sensitivity table + histogram of sᵢ/S (log x, 5 reps overlaid, line at 1/n),
               Plots 3, 5 (log–log, so their slopes can be compared), Plot 4 (log x, linear y,
               reference line at the full model's own gap; extra panel vs MSE_test(x*));
               conclusion-slide numbers at the size chosen by rule 5c
```

## Design decisions

### 1. Target and model

#### 1a. Target — decided: one target, `log_pw` (regression)
- One model and one problem statement, as the guidelines expect (slides 1–2 are singular; all plots are about one model).
- The midterm P1/P2 were inference questions and are done; the end-term problem is prediction plus data reduction.
- Problem statement (draft): predict a filing's prevailing wage from its occupation, worksite and employer state, year, visa class, job-title seniority and employer size.
- Link to the midterm: `visa_class` stays in as a feature (follows from P1).
- Metrics: test RMSE and R², as the guideline asks for regression. RMSE is in log units, so it reads as a relative error: RMSE 0.15 ≈ a typical miss of ~15% of the wage. Say this on slide 2 so the number means something.
- Why log: wages are right-skewed and the effects are percentages (1b); on the raw dollar scale a few high-wage occupations would dominate the squared error.
- Cons we accept: FY2019 has no prevailing wage, so ~17.5% of rows drop out (~2.62M training rows left); R² depends on how well occupation is encoded (decision 2).
- Not chosen: `denied` (0.87% positive, so accuracy is meaningless and F1 is unstable, and denials depend on form errors not in the data); four-way `case_status` (unbalanced, weak signal).

#### 1b. Main model — decided: OLS
- Why it fits the problem (slide 2): DOL sets the prevailing wage from the occupation, the area and the wage level, and wages differ across these by percentages (EDA: +33% FY2017→22, West vs Midwest, senior titles +10%). Percentage effects are additive on the log scale, so OLS on `log_pw` with occupation, place, year and seniority dummies matches how the wage is built. The midterm's models (`src/fe.py`) were also linear in `log_pw`, though with SOC × state × year cell intercepts rather than main effects.
- What it misses: the wage is really set per occupation × area, an interaction OLS with main effects can't fit; gradient boosting (1c) measures how much that costs.
- Pros: exact closed-form solution, no randomness; sketching, leverage-score and coreset theory is written for least squares; Plot 5 can compare coefficients directly.
- Cons we accept: small samples can have one-hot columns that are all zero (rare states, rare occupations), so XᵀX can't be inverted; minimum-norm least squares then sets those coefficients to 0 (the category is treated as the reference), which inflates Plot 5 at small sizes.
- Rank deficiency (a sample loses a category): solve with minimum-norm least squares. It changes only the coefficients the sample can't identify and leaves the full-data model exactly OLS. Not chosen: ridge with a small λ (biases every coefficient, needs λ tuned, and changes the model the guarantees are about).
- Same solver on the full data and on every summary, so training times are comparable ("same model, same settings" in the guideline).
- Not chosen:
  - ridge, lasso / elastic net: with ~2.6M rows and ~180 columns there is nothing to regularise; they add a λ to tune at every summary size;
  - Huber / quantile: no closed form, iterative fits make timings depend on convergence;
  - gradient boosting / random forest / neural network: no parameters to compare in Plot 5 (only predictions), training is randomised and iterative, and row sampling / coreset theory is for losses like least squares. Gradient boosting is still used as the comparison model (1c).
- If asked "why not the better model?": the project is about how far data can be reduced while keeping the full model's accuracy; OLS lets every summary be compared against an exact optimum x*, which Plots 3 and 5 need.

#### 1c. Comparison model — decided: histogram gradient boosting
- Purpose: slide 2 shows the full OLS model's test metrics beside another model trained on the whole training set, to justify choosing OLS. The reduced versions belong to slides 3–7, not here.
- Runs once on the full training set; not part of the sampling / sketching / coreset loop.
- Pros: strong non-linear reference that captures occupation × state interactions; shows how much accuracy OLS gives up; fast for a boosting method.
- Cons we accept: a few minutes of training; needs some tuning on the validation slice; if it clearly beats OLS we must explain the choice (sketching and coresets need a linear model).
- Implementation (sklearn `HistGradientBoostingRegressor` vs LightGBM): decide when implementing. Either way, feed it the ~12 raw columns with native categorical support, not the one-hot matrix (`HistGradientBoostingRegressor` doesn't accept sparse input, and a dense 2.6M × 180 copy is ~3.7 GB). Same rows, same features.
- Not chosen: mean baseline (R² = 0 by construction, says nothing); cell-mean baseline (SOC × state × year means: strong but not a model in the usual sense, and empty cells need a fallback); random forest (slower and usually weaker than boosting at this size); ridge / lasso (same linear family as OLS, so they wouldn't show what OLS misses); k-nearest neighbours (prediction cost grows with n, impractical at 2.6M rows).

### 2. Data prep — decided

Cleaning: reuse the midterm unchanged — same 80/20 employer-grouped stratified split (seed 42), same cleaning rules fitted on the 80%, same saved parameters applied to the 20% test set (`src/split.py`, `src/clean.py`, confirm-set cleaning in `src/inference.py`).

Why not a time-based split, which the guideline asks for with time-ordered data: the task is not forecasting next year's wage but predicting a filing's wage **given** its year (fiscal year is a feature). A time split would leave the test years' dummies unseen in training, so OLS couldn't use them. The split was made before any EDA and is stratified by year × status, so every year has the same share in both sets; it is grouped by employer, so no employer is in both, which is the leak that matters here (an employer's filings are near-copies). Say this in one line on slide 1.

The midterm stopped at a cleaned table (the 210 columns were only counted by `encoded_shape`, never built), so a model-matrix step is added on top:

1. **Rows:**
   - Train: keep only rows with a valid `log_pw` (drops FY2019, 21,579 wage outliers, 101 invalid wages; ~2.62M training rows).
   - Test: drop FY2019 and invalid wages, but **keep the rows flagged as within-SOC IQR outliers**, scored on their unmasked log wage. The IQR flag is computed from the test target, so dropping them would make test RMSE look better than it is.
   - Test, gross errors only: drop rows whose annual wage is outside the midterm's fixed bounds of $15,000–$1,000,000 (`MIN_ANNUAL_FIGURE`, `MAX_ANNUAL` in `src/clean.py`; the raw data goes up to $1e9). These bounds were set in advance, not fitted on any data, so the rule is the same for every row; such values are data-entry errors, not wages a model should be scored on. Say so on slide 1.
   - Both sets: drop the few non-FY2019 rows with no worksite (135 train, 27 test). After FY2019 is gone they are the only rows where `worksite_missing`, the blank `worksite_state` level and a blank `same_state` occur, and those three columns would be identical.
   - Both sets: drop rows with a blank employer name (74 train, 0 test). Their filing volume is undefined: the midterm's per-employer count skips blank keys, so `log_employer_volume` is NaN. Not chosen: setting their volume to 1 (invents a value; 74 rows don't matter).
   - Both sets: drop rows with a blank `full_time` (5 train, 0 test). As its own one-hot column it would have 5 non-zeros, be absent from almost every summary and add only noise to Plot 5. Not chosen: mapping blank to `Y` (imputing a value).
2. **Removed columns:** `log_pw` (target); `log_offered_fy2019`, `offered_outlier` (FY2019 only, empty after step 1); `pw_outlier` (target-derived); the FY2019 dummy (constant); `worksite_missing` (constant after step 1).
3. **Columns that leak the target:**
   - `n_identical` as built in the midterm groups on `SOURCE_COLS`, which include `prevailing_wage` (and `case_status`), and on the test set it is computed from test wages. **Recompute** it over the same columns minus `prevailing_wage`, `wage_offered_fy2019` and `case_status`, within each set (exact, because the split is grouped by employer).
   - `unit_relabelled` is set by looking at the wage value: **dropped**. `unit_of_pay` is taken as filed (from the raw split file, before the relabelling step), not the relabelled one.
4. **`case_status` dropped**, together with its four 0/1 status columns (`certified`, `denied`, `withdrawn`, `certified_withdrawn`): DOL decides the case after the wage is set, so using the decision to predict the wage gets the order backwards.
5. **No collinearity for OLS** (the full matrix must have full column rank, so x* is unique — Plot 5 depends on it):
   - drop one level per one-hot category (dummy-variable trap with the intercept); the dropped (reference) level is the most common training level: FY2021, H-1B, full-time Y, unit Year, California (worksite and employer state), "Software Developers, Applications";
   - `quarter`: the blank level is exactly FY2017 + FY2018 once FY2019 is gone, and Q1 + Q2 + Q3 + Q4 = FY2020 + FY2021 + FY2022. Dropping one level is not enough: drop **both the blank level and Q1**, keeping Q2–Q4 (quarter effects relative to Q1, within FY2020–22 only);
   - drop `worksite_region` (fully determined by `worksite_state`);
   - check: rank of XᵀX = d on the full training matrix; fail loudly if not.
6. **Scaling:** standardise the numeric columns (`log n_identical`, `log_employer_volume`) with training-set mean and SD; 0/1 columns unchanged. `n_identical` is logged first, like employer volume, because the counts are very uneven (1 to hundreds) and a raw count would give the few rows with large counts extreme leverage. Predictions don't change; it keeps the two numeric coefficients on the same scale as the dummies in Plot 5.
7. **Validation slice:** ~10% of the training set, grouped by employer; used only to tune gradient boosting (OLS has nothing to tune). After tuning, gradient boosting is refit on the whole training set; OLS and all summaries always use the whole training set.
8. **Copy rows:** kept, as in the midterm: each row is a separate LCA (one per position), so identical rows are separate filings, not export errors (midterm cleaning log, step 1). Identical rows get identical leverage and sensitivity scores, so sampling treats them consistently.
9. **Features counted within each set** (`n_identical`, `log_employer_volume`): these count an employer's own filings, use no wage and no fitted parameter, and are computed the same way in both sets. Because the split is grouped by employer, every filing of an employer is in the same set, so the test counts are exact. This is feature construction from each filing's own employer record, not scoring or fitting on the test set.

10. **Occupation encoding — decided: keep the midterm's top 50 SOC titles + `Other`.** The full OLS gets test R² 0.50, and `Other` (12% of rows, ~1,000 different jobs) is the likely main loss. Not chosen: top 150 (d ≈ 280, more rare columns, slower XᵀX); gradient boosting on slide 2 shows what the simple encoding gives up.

**Built size (`data.py`, `data/model/meta.json`):** train 2,623,582 × 182 (rank 182, cond(XᵀX) ≈ 3.7·10⁵, 7.6 non-zeros per row; 477,491,924 encoded cells); test 661,238 rows (5,460 IQR-flagged rows kept, 1 row outside the fixed bounds dropped; no unseen category levels). Full OLS, 1 thread: T_full ≈ 1.09 s (almost all forming XᵀX); test RMSE 0.239 (≈ 27% typical miss), R² 0.504; train R² 0.530; Plot 4 floor |MSE_test(x*)/opt − 1| = 0.067. Gradient boosting (`compare.py`, `results/compare.md`; 158 trees × 127 leaves, min 200 per leaf): test RMSE 0.225, R² 0.561, train R² 0.647, 58 s on 1 thread.

### 3. Sketching

#### 3a. Rows or columns — decided: rows (n → m), all columns kept
- Why rows:
  - **Time (Plot 2, conclusion):** X is sparse one-hot (about 10–15 non-zeros per row: ≤ 8 dummies, the intercept, 2 standardised numerics, a few flags), so full OLS costs ~n·nnz_row² to form XᵀX. Dropping columns barely changes that, and a dense projection makes it larger; training on m ≪ n rows cuts T_train by ~n/m. Rows are the only axis where a time saving is possible here.
  - **Guarantee:** leverage-score row sampling has a proven (1 + ε) bound on the least-squares error with about d·log d/ε² rows (d·log d ≈ 940 here), i.e. on the quantity we report. Column-selection guarantees are about approximating X, not about regression error.
  - **Our weak spot:** small uniform samples lose rare categories (rare states, rare occupations, H-1B1 / E-3 in small states), which makes XᵀX singular (1b). A filing in a (non-reference) category with c filings has leverage ≥ 1/c, so its sampling probability is ≥ 1/(c·d), against 1/n under uniform; so leverage sampling keeps rare categories almost surely.
- Not the coreset twice: leverage scores use only X (how unusual a filing's features are) and need no model; the coreset's sensitivities use residuals of 5 rough models (how badly a filing is predicted). The true OLS sensitivity has both parts; the conclusion compares the two importance samplers against uniform.
- All columns kept throughout, so the guideline's "vary one at a time" holds trivially: both the sketching and the coreset vary rows with all ~180 columns fixed. Say so on slide 3.
- Plot 1: x-axis = rows in the summary m, the same grid as the coreset (5a), log scale; y = test RMSE; median with min–max bars; one curve per method (leverage, CountSketch), uniform, full-model line.
- Plot 2 (slide 4): x = m (log); lines: T_full (horizontal); leverage T_train and T_build + T_train (the main method, as the guideline asks); CountSketch T_build + T_train; uniform T_build + T_train. Speed-up table T_full / (T_build + T_train) for each, at the size chosen in 5c.
- Everything is computed on the training set only; the test set is only scored.
- Cons we accept: the time saving is modest, because any data-dependent row method must read all n rows once to score them, and full sparse OLS is itself close to one pass (5b); both reduction parts work on rows, so slide 3 must explain the leverage-vs-sensitivity contrast in one line.
- Not chosen: columns (no speed-up with sparse X, guarantees not about regression error; it was the earlier draft); both (two Plot 1s and two Plot 2s in a 7-minute talk, and the column result is predictably weak; possible backup slide).

#### 3b. Methods — decided: approximate leverage-score sampling (main), CountSketch of rows
- Plot 1 = one curve per method (2) + uniform + full-model line.

**Leverage-score row sampling (main method)**
- Leverage of row i: ℓᵢ = xᵢᵀ(XᵀX)⁻¹xᵢ, its influence on its own fitted value; Σℓᵢ = d.
- Sample m rows with pᵢ = ℓᵢ/d, with replacement, weight vᵢ = 1/(m·pᵢ), repeats merged with summed weights, weighted OLS with the same solver — exactly the coreset's sampling scheme (4b), only the scores differ.
- Exact scores need XᵀX, which costs as much as full OLS, so they are **approximated** (Drineas et al. 2012):
  1. Π₁X with a CountSketch Π₁ of r₁ rows (one pass over nnz(X)); QR → R.
  2. ℓ̃ᵢ = ‖xᵢ R⁻¹ Π₂‖² with Π₂ a d × r₂ Gaussian (r₂ ≈ 20, JL on the row norms); cost nnz(X)·r₂.
  - r₁: start at ~20·d (≈ 3,600; QR in a fraction of a second). Theory asks for ~d² rows for a CountSketch, so check once, offline and untimed, on the training set: correlation of ℓ̃ with exact ℓ and the max ratio. Raise r₁ only if the approximation is poor. Report the check.
- Scores computed once per repeat (new Π₁, Π₂) and reused for every m; full cost charged at every m (5b).
- Leverage is unchanged by rescaling columns, so the standardisation in data-prep step 6 doesn't affect it.
- Pros: guarantee on regression error; uses only X, so it needs no rough model; keeps rare categories; same weighted-OLS machinery as the coreset.
- Cons we accept: ignores y (a filing with ordinary features but an unusual wage is not favoured — that is what the coreset adds); the scoring pass costs about as much as one pass of full OLS, which caps the speed-up.

**CountSketch of rows (sketch-and-solve)**
- Each training row is added, with a random ±1 sign, into one of m buckets: SX (m × d) and Sy; then plain OLS on (SX, Sy), no weights.
- Pros: data-oblivious, one pass over nnz(X), no scores or model needed — the cheapest non-uniform summary; a subspace embedding when m ≳ d² (≈ 33k), so it should be good at the top of the grid.
- Cons we accept: summary rows are signed sums of ~n/m filings, not real filings (not interpretable, can't count distinct rows); below m ≈ d² there is no guarantee, so it may do worse than uniform at small m; SX is dense (m × d, small).
- x-axis for this curve = number of sketched rows m.

- Not chosen: Gaussian row sketch (cost nnz(X)·m, more than full OLS); SRHT (needs dense X, ~3.7 GB); row-norm sampling (one-hot rows all have nearly the same norm, so it is ≈ uniform); sensitivity sampling (that is the coreset).

### 4. Coreset

Fixed by the guideline: 5 rough models; sensitivity sᵢ = maxₜ [fᵢ(x̃ₜ)/F(P, x̃ₜ) + 1/n]; sample with pᵢ = sᵢ/S; weighted training. For OLS, fᵢ = (yᵢ − xᵢᵀβ)². The coreset uses all ~180 columns, the same size grid as the row sketching (5a), and the same uniform runs as its baseline.

Be ready for the question: this is a residual-based proxy, not the true OLS sensitivity (which also depends on each row's leverage — the part the leverage sampling of 3b covers). It works here because a rough model that missed a rare category leaves large residuals on those rows, so they still get high sᵢ.

Time: the coreset build must read all n rows once (residual pass) and fit 5 rough models, so its speed-up is capped at roughly T_full / (5 rough fits + residual pass) — a few times at best when X is sparse. Measure it; don't promise more on the slide.

#### 4a. Rough models — decided: OLS on a small uniform sample
- 5 seeds per repeat, each fitting OLS on a uniform sample of n₀ ≈ 10,000 rows (~0.4% of n).
- Same model and solver as everywhere else; minimum-norm least squares if a sample loses a category.
- Cost: per fit n₀·nnz_row² to form XᵀX on the sample (sparse) + d³ to solve, + one residual pass over all n rows (~5·nnz(X) for all five); counts toward the coreset's T_build.
- Report the largest α = F(P, x̃ₜ)/opt; if it is large, raise n₀.
- Pros: the guideline's own example; same model and solver; tiny cost.
- Cons we accept: a small sample can miss rare categories (rank-deficiency issue from 1b); n₀ must be chosen (too small → large α and noisy sensitivities; too large → coreset loses its time advantage).
- Not chosen: OLS on a row sketch; a few passes of SGD; OLS on a few columns only.

#### 4b. Sampling and weights — decided: m draws with replacement, weight vᵢ = 1/(m·pᵢ)
- `rng.choice(n, m, p=p)`; repeated draws merged into one row with summed weights (same model, smaller matrix).
- Weighted OLS: solve (XᵀVX)β = XᵀVy with the same solver; Σ vᵢfᵢ is an unbiased estimate of F(P).
- Uniform baseline: same scheme with pᵢ = 1/n, so every weight is n/m (a constant weight doesn't change OLS).
- Record the number of distinct rows in each coreset next to m.
- Pros: matches the guideline's wording; the setting coreset guarantees are proved for; one line of code.
- Cons we accept: high-sensitivity points are drawn more than once, so distinct rows < m.
- Not chosen: Poisson sampling without replacement (random coreset size); fixed-size sampling without replacement (1/(m·pᵢ) weights become biased).

#### 4c. Loss definition for Plots 3 and 4 — decided: exactly as the guideline defines them, with F = MSE
- **Plot 3 (train):** F(P, y*)/opt − 1, with opt = F(P, x*). Both on the full training set.
- **Plot 4 (test), the guideline's definition:** |F(T, y*)/F(P, x*) − 1| = |MSE_test(y*)/opt − 1|, with T the test set. The denominator is **opt, the full model's loss on the training set**, as the guideline writes it. (An earlier draft of this plan used F(T, x*) and called it the guideline's definition; it isn't, so it is now only an extra panel.)
- **F = mean (MSE) in both plots, not sum.** In Plot 3 it makes no difference (both terms on the training set). In Plot 4 the numerator is on the test set (~¼ the rows) and the denominator on the training set, so with sums the ratio would sit near 0.75 for every model; with means it compares like with like. State on the slide that F means MSE in the plots. Test RMSE = √(test MSE), consistent with the other metrics.
- **Reference line in Plot 4:** the full model's own gap, |MSE_test(x*)/opt − 1|. This is the floor the summaries approach as m grows; it is not 0.
- **Extra panel in Plot 4:** |MSE_test(y*)/MSE_test(x*) − 1| (both on the test set, full model = 0), labelled as added by us. It isolates how much worse y* is than x* on unseen data.
- Sensitivities keep F as a sum, as their formula requires (fᵢ/F adds up to 1 over all points).
- F(·, y*) is always evaluated without weights, on all points of the set; weights are used only for training.
- Axes: log x, linear y. The absolute value is kept as the guideline writes it, but it never acts here: measured MSE_test(x*) = 0.0572 > opt = 0.0536, so the full model's gap is +0.067 and a worse y* only raises it.

#### 4d. Plot 5 — decided: the guideline's relative L2 difference, one panel (revised after the run, DECISIONS D19)
- **Panel (the guideline's definition):** ‖y* − x*‖₂ / ‖x*‖₂ over **all** coefficients, intercept included; coreset vs uniform, median with min–max.
- **No second panel.** The plan was to add the same ratio without the intercept, because the intercept (11.7) dominates ‖x*‖ (12.06; 2.86 without it). Measured: the no-intercept values are 4.19–4.21× the guideline values in every run, because the intercept's own error is negligible, so the second panel would repeat the same curves and slopes. It is a one-line note under the plot instead.
- Rank-deficient summaries: a coefficient for a category missing from the sample is 0 under minimum-norm least squares, so it contributes its full |x*ⱼ| — seen at small m, mostly for uniform and the coreset (minimum rank at m = 1k: 147 and 163 of 182; leverage 181).
- Slope versus Plot 3 (the guideline asks for it): for least squares F(P, y*) − opt = (y* − x*)ᵀXᵀX(y* − x*), so the training gap is quadratic in the parameter error. Expected on log–log axes: Plot 3 ≈ −1, Plot 5 ≈ −½. Measured (fit over m ≥ 10k, D18): Plot 3 coreset −1.09, uniform −1.00; Plot 5 coreset −0.54, uniform −0.37.

#### 4e. Sensitivity reporting — decided
- **Roughness α:** per repeat, the largest αₜ = F(P, x̃ₜ)/opt over the 5 rough models; report the median and min–max across the 5 repeats.
- **Total sensitivity S = Σ sᵢ:** median and min–max across repeats. Sanity check: S must fall between 2 and 6 (for each rough model fᵢ/F sums to 1, and the 1/n terms sum to 1); outside that range means a bug.
- **Distribution:** table of min, median, 90th / 99th / 99.9th percentiles, max, and the share of S carried by the top 1% of points (how unequal the sensitivities are — why the coreset can beat uniform).
- **Histogram of sᵢ/S, log x-axis:** all 5 repeats overlaid as outline lines (shows stability across seeds), log-spaced bins, vertical line at 1/n (the uniform probability: points to the right are sampled more than uniform would). Expect a cluster at the floor for points every rough model fits almost perfectly: there sᵢ ≈ 1/n, so sᵢ/S ≈ 1/(n·S), left of the line by a factor S (2–6).
- **Saving:** each repeat's sensitivity vector as float32 `.npy` (~10 MB per repeat), so plots never need the experiment rerun.
- Not chosen: median only for α / S; summary numbers only for the distribution; histogram of one repeat or of all repeats pooled.

### 5. Sizes and timing

#### 5a. Size grids — decided
- **Rows m, one grid for everything (Plots 1–5):** 1k, 2k, 5k, 10k, 20k, 50k, 100k, 250k (out of n ≈ 2.6M), plotted on a log x-axis.
  - Starts near d·log d ≈ 940 (where leverage sampling's guarantee begins) and passes d² ≈ 33k (where CountSketch's begins), so both methods are seen below and above their thresholds.
  - Reaches a size where the speed-up nears 1, so the trade-off is shown honestly.
  - The smallest sizes are below the rough-model sample n₀ = 10k (one sentence on the coreset slide).
- One grid means one set of uniform runs serves as the baseline in every plot, and the conclusion compares leverage, coreset and uniform at the same m.
- Workload: 8 sizes × 5 repeats × 4 methods = 160 small fits (≤ 250k rows each; seconds to a minute in total), plus per repeat one leverage scoring pass and one sensitivity pass over all n rows.
- Not chosen: m log-spaced small (500–20k, never reaches "large enough", and 500 rows often miss categories); m as fractions of n; separate grids for the sketching and the coreset.

#### 5b. Timing — decided
1. **What each time includes**
   - T_full: OLS on the full training matrix (form XᵀX and Xᵀy, then solve). T_train: the same on a summary.
   - Left out of every time: loading, cleaning, building and scaling the matrix (shared by all methods), and predicting on the test set.
   - T_build, leverage: Π₁X + QR + the scoring pass (X R⁻¹ Π₂) + sampling + extracting rows and merging repeats.
   - T_build, CountSketch: forming SX and Sy (one pass).
   - T_build, coreset: 5 rough fits + residual passes over all n rows + sensitivities + sampling + extracting rows and merging repeats.
   - T_build, uniform: drawing m indices + extracting rows.
   - Expected: leverage and coreset T_build are each about one pass over X, comparable to T_full itself (full sparse OLS is close to one pass), so their speed-ups are capped at a few times; CountSketch and uniform are cheapest. Measure T_full and one scoring pass first.
2. **One-off work reused across sizes** (leverage scores, sensitivities): full cost charged at every size — the honest end-to-end cost of building one summary. Not chosen: spreading the cost across sizes.
3. **Measurement:** `time.perf_counter`; one warm-up run before timing; T_full measured 5 times, median; each summary run timed once (the 5 repeats give median and min–max).
4. **Threads:** fixed at 1 thread via `threadpoolctl`, recorded. Stable, and speed-ups reflect the actual reduction in work; absolute times longer (T_full measured first; expected seconds to tens of seconds with sparse X). Not chosen: default all cores (noisy; the full model gains more from threads than small summaries, distorting speed-ups).
5. **Storage:** X kept sparse (CSR); the solver works on the small dense d × d matrix XᵀX, so the same code handles sparse and dense input. Sampled summaries stay sparse (row slices of X); the CountSketch summary SX is dense but small (m × d). Not chosen: all dense (~3.7 GB float64, slower).
- Everything on one machine with nothing else running; CPU and RAM recorded for the slide. Gradient boosting timed once, for the slide 2 table only.

#### 5c. Size reported on the time slide and the conclusion — decided before running
- Rule: the **smallest size whose median test RMSE is within 1% of the full model's**, chosen separately for leverage sampling and for the coreset (both in rows m). If no size meets it, report the largest size and say so.
- At that size: change in test RMSE and R² vs the full model, end-to-end time saved (T_full − (T_build + T_train)) and speed-up, and the same numbers for uniform at the same size ("how much the method beats uniform").
- Fixed now, before results, so the size isn't picked to flatter the method. The 1% threshold is a judgment call: a 1% relative increase in the RMSE of log wage, small next to the gap to gradient boosting.

### 6. Slide map — 8 slides (guideline: 6–9, 7 minutes)

| # | Slide | Content |
|---|---|---|
| 1 | Data and problem | Dataset (DOL LCA via Kaggle, FY2017–22), rows and columns after encoding (n_train × d, nnz), split (80/20, employer-grouped, stratified year × status, seed 42; why not a time split), test-row rules, problem statement |
| 2 | Model | OLS on log wage and why it fits (1b); test RMSE / R² of full OLS beside gradient boosting, with training times; RMSE read as % error |
| 3 | Row sampling | Rows, all columns kept; leverage sampling (main) + CountSketch; why it suits our data (rare categories, guarantee, time); leverage vs sensitivity in one line; Plot 1 |
| 4 | Time | Plot 2 + speed-up table at the 5c size |
| 5 | Coreset: rough models and sensitivities | n₀, largest α; S (median, min–max); distribution table; histogram of sᵢ/S |
| 6 | Coreset: gaps | Plot 3 (train) and Plot 4 (test) side by side |
| 7 | Coreset: parameters | Plot 5 (guideline metric; no-intercept version as a note), its slope vs Plot 3's |
| 8 | Conclusion | 5c size for leverage and coreset; change in RMSE and R²; time saved and speed-up; margin over uniform |

Backup slides (for questions only): leverage approximation check (ℓ̃ vs exact); gradient boosting settings; feature list and dropped columns.

### 7. Guideline checklist

| Guideline requirement | Where | Answer if questioned |
|---|---|---|
| Split once, before anything else, fixed seed | 2 (midterm split) | Made before any EDA, seed 42, reused unchanged |
| Time-ordered data → train early, test late | 2 (note) | Year is a feature, not a forecast target; a time split leaves test-year dummies untrained. Grouping by employer blocks the real leak |
| Regression → test RMSE and R² | 1a | Both reported everywhere; RMSE in log units ≈ % error |
| Repeat 5 times at every size, new seeds (sampling, sketching, rough models, training); report medians; split fixed | run.py, 5b | Seeds 1–5; each repeat redraws leverage sketches, rough models and samples; full OLS has no randomness |
| Uniform in every plot, same size; uniform is not the method | 3a, 4b, 5a | One uniform run per (m, repeat) is the baseline in Plots 1–5; methods are leverage, CountSketch, coreset |
| Guideline slide 1: dataset, size after encoding, split, problem | 6 (slide 1), 2 | Size computed when the matrix is built (~2.6M × ~180) |
| Guideline slide 2: model, why it fits, full-model test metrics beside another model | 1b, 1c | Log wage is additive in occupation / place / year effects; gradient boosting shows the cost of no interactions; OLS kept because Plots 3 and 5 need an exact optimum |
| Guideline slide 3: what was sampled, approach, why it suits the data | 3a, 3b | Rows: only axis that saves time with sparse X; leverage keeps rare categories and has a regression guarantee |
| Plot 1: ≥ 5 sizes, small to large, test RMSE, median + min–max, full-model line, one curve per approach, uniform | 3a, 5a | 8 sizes 1k–250k, spanning d·log d and d² |
| Plot 2: T_full line; method T_train and T_build + T_train; uniform T_build + T_train; speed-up T_full / (T_build + T_train) | 3a, 5b | Build includes one-off scoring at every size; single thread; perf_counter, warm-up |
| Coreset 1: 5 cheap rough models per repeat; report largest α | 4a, 4e | OLS on 5 uniform samples of 10k (the guideline's example); raise n₀ if α is large |
| Coreset 2: sᵢ = maxₜ[fᵢ/F + 1/n]; report S, distribution, histogram of sᵢ/S on log x | 4, 4e | Formula as given (no clusters, so 1/n); S must be in [2, 6]; table + overlaid histograms |
| Coreset 3: sample with pᵢ = sᵢ/Σs, weights, train → y* | 4b | With replacement, vᵢ = 1/(m·pᵢ), unbiased; repeats merged |
| Plot 3: median train gap F(P, y*)/opt − 1, coreset vs uniform | 4c | Unweighted, full training set; mean vs sum doesn't matter |
| Plot 4: median test gap \|F(P_test, y*)/F(P, x*) − 1\|, coreset vs uniform | 4c | Exactly as defined: denominator is opt (training loss of x*); F = MSE so test and training sizes are comparable; reference line at the full model's own gap; extra panel vs F(P_test, x*) |
| Plot 5: median ‖y* − x*‖/‖x*‖, coreset vs uniform, slope vs Plot 3 | 4d | Exactly as defined (all coefficients), one panel; without the intercept it is the same curve × 4.2 (D19). Measured slopes −0.54 / −0.37 vs Plot 3's −1.09 / −1.00: the training gap is quadratic in the parameter error |
| Conclusion (guideline slide 6, our slide 8): chosen size, change in each metric, time saved, margin over uniform | 5c | Rule fixed before running: smallest m within 1% of full-model RMSE |
| Test set only for scoring; tune on part of training | 2 (rows, step 7, step 9) | Test never sampled, sketched, trained or tuned on; n₀ and r₁ chosen on training; per-employer counts use no wage and no fitted parameter; test filtering uses fixed bounds set in advance |
| Same model, same settings everywhere; weights for unequal probabilities | 1b, 3b, 4b | One solver (minimum-norm least squares) for full data and every summary; leverage and coreset samples weighted, CountSketch and uniform need none |
| Rows and columns both? vary one at a time | 3a | Only rows are varied; all columns kept in every part |

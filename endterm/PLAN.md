# End-term plan

## Code structure

```
data.py        cleaned train/test (midterm split + rules) → model matrix (decision 2):
               rows with valid log_pw; drop target / leaky / constant columns; one level
               dropped per category; numeric columns standardised on train
               → X_train (sparse CSR), y_train, X_test, y_test; validation slice (for GB only)
model.py       fit(X, y, w=None) → β          # OLS: form XᵀWX, XᵀWy, solve; minimum-norm
                                               # least squares if rank-deficient; same everywhere
               predict(β, X)
               point_losses(β, X, y)           # fᵢ = (yᵢ − xᵢᵀβ)²
               mse(β, X, y)                    # F used in Plots 3–4 (mean)
columns.py     (sketching, d → k; chosen on train, same applied to test)
               approx_svd(X, rng)              → V      # SVD of a small row-sketch of X
               leverage(X, k, rng, V)          → cols   # rank-k column leverage, no repeats
               gaussian(X, k, rng)             → G      # X·G
               countsketch(X, k, rng)          → H      # hash columns into k buckets, signs
               uniform_cols(X, k, rng)         → cols
coreset.py     (rows, n → m; all columns)
               rough_models(X, y, rng)         → x̃₁..x̃₅ # OLS on 5 uniform samples, n₀ ≈ 10k
               sensitivities(X, y, x̃)          → s, S, α # sᵢ = maxₜ[fᵢ/F + 1/n], F = sum
               coreset(n, m, s, rng)           → idx, v  # m draws with replacement, v = 1/(m·pᵢ),
                                                         # repeats merged with summed weights
               uniform_rows(n, m, rng)         → idx, v  # pᵢ = 1/n
compare.py     gradient boosting on full train (tuned on validation slice) → test RMSE, R², time
run.py         threads fixed to 1; warm-up run
  full OLS: fit on all of train → x*, opt, T_full (median of 5), test RMSE / R²
  for rep in 1..5:
      rng = seed(rep)
      V = approx_svd(...)                     # once per rep; full cost charged at every k
      for k in [10, 20, 40, 60, 80, 120, 160]:
          for method in [leverage, gaussian, countsketch, uniform_cols]:
              build (timed) → train (timed) → test RMSE, R², T_build, T_train
      x̃ = rough_models(...); s, S, α = sensitivities(...)   # full cost charged at every m
      for m in [1k, 2k, 5k, 10k, 20k, 50k, 100k, 250k]:
          for method in [coreset, uniform_rows]:
              build (timed) → weighted train (timed) → y*
              record: MSE_train(y*)/opt − 1, |MSE_test(y*)/opt − 1|,
                      ‖y* − x*‖/‖x*‖, distinct rows, test RMSE, R², T_build, T_train
  → results_columns.csv, results_coreset.csv, sens_rep{1..5}.npy (float32), alphas, S
plots.py       results → medians and min–max →
               Plot 1 (test RMSE vs k), Plot 2 (time vs k) + speed-up table,
               sensitivity table + histogram of sᵢ/S (log x, 5 reps overlaid, line at 1/n),
               Plots 3, 4 (with full-model reference line), 5
```

## Design decisions

### 1. Target and model

#### 1a. Target — decided: one target, `log_pw` (regression)
- One model and one problem statement, as the guidelines expect (slides 1–2 are singular; all plots are about one model).
- The midterm P1/P2 were inference questions and are done; the end-term problem is prediction plus data reduction.
- Problem statement (draft): predict a filing's prevailing wage from its job, location, year, visa and employer size.
- Link to the midterm: `visa_class` stays in as a feature (follows from P1).
- Metrics: test RMSE and R².
- Cons we accept: FY2019 has no prevailing wage, so ~17% of rows drop out (~2.62M training rows left); R² depends on how well occupation is encoded (decision 2).
- Not chosen: `denied` (0.87% positive, so accuracy is meaningless and F1 is unstable, and denials depend on form errors not in the data); four-way `case_status` (unbalanced, weak signal).

#### 1b. Main model — decided: OLS (for now)
- Pros: exact closed-form solution, no randomness; sketching, leverage-score and coreset theory is written for least squares; Plot 5 can compare coefficients directly.
- Cons we accept: small samples can have one-hot columns that are all zero (rare states, rare occupations), so XᵀX can't be inverted; those coefficients become arbitrary, which can spoil Plot 5 at small sizes.
- Rank deficiency (a sample loses a category): solve with minimum-norm least squares. Not chosen: switching to ridge with a small λ.
- Same solver on the full data and on every summary, so training times are comparable.
- Not chosen: ridge; lasso / elastic net; Huber / quantile; gradient boosting / random forest; neural network.

#### 1c. Comparison model — decided: histogram gradient boosting
- Purpose: slide 2 shows the full OLS model's test metrics beside another model trained on the whole training set, to justify choosing OLS. The reduced versions belong to slides 3–5, not here.
- Runs once on the full training set; not part of the sampling / sketching / coreset loop.
- Pros: strong non-linear reference that captures occupation × state interactions; shows how much accuracy OLS gives up; fast for a boosting method.
- Cons we accept: a few minutes of training; needs some tuning on the validation slice; if it clearly beats OLS we must explain the choice (sketching and coresets need a linear model).
- Implementation (sklearn `HistGradientBoostingRegressor` vs LightGBM): decide when implementing.
- Not chosen: mean baseline; cell-mean baseline; random forest; ridge / lasso; k-nearest neighbours.

### 2. Data prep — decided

Cleaning: reuse the midterm unchanged — same 80/20 employer-grouped stratified split (seed 42), same cleaning rules fitted on the 80%, same saved parameters applied to the 20% test set (`src/split.py`, `src/clean.py`, confirm-set cleaning in `src/inference.py`).

The midterm stopped at a cleaned table (the 210 columns were only counted by `encoded_shape`, never built), so a model-matrix step is added on top:

1. **Rows:** keep only rows with a valid `log_pw` (drops FY2019, 21,579 wage outliers, 101 invalid wages; ~2.62M training rows). Same filter on the test set.
2. **Removed columns:** `log_pw` (target); `log_offered_fy2019`, `offered_outlier` (FY2019 only, empty after step 1); `pw_outlier` (always 0 after step 1); the FY2019 dummy (constant). Check `worksite_missing` and drop it if constant.
3. **`case_status` dropped:** DOL decides the case after the wage is set, so using the decision to predict the wage gets the order backwards.
4. **No collinearity for OLS:** drop one level per one-hot category (dummy-variable trap with the intercept); drop `worksite_region` (fully determined by `worksite_state`).
5. **Scaling:** standardise the numeric columns (`n_identical`, `log_employer_volume`) with training-set mean and SD; 0/1 columns unchanged. Predictions don't change; it keeps Plot 5's ‖y* − x*‖/‖x*‖ from being dominated by one coefficient.
6. **Validation slice:** ~10% of the training set, grouped by employer; used only to tune gradient boosting (OLS has nothing to tune).
7. **Copy rows:** kept, as in the midterm.

Expected size: somewhat under 210 columns (~180); exact number computed when the matrix is built.

### 3. Sketching

#### 3a. Rows or columns — decided: columns (d → k)
- Why: the coreset already shrinks rows, so sketching on columns covers the other axis and the two parts complement each other.
- Plot 1: x-axis = number of columns kept k (≥5 values, e.g. 10, 20, 40, 80, 120, 160 of ~180); uniform baseline = k columns chosen uniformly at random.
- Plot 2: time vs k; OLS cost falls from n·d² to n·k².
- Columns / projection chosen on the training set only, the same ones applied to the test set.
- Plots 3–5 are coreset-only (rows), so column reduction doesn't affect them.
- Pros: complementary to the coreset; suits our data (a few groups — occupation, state, year, seniority — likely explain most of the wage, so a good method should beat random columns clearly); dropping a one-hot column just merges that category into the reference group; training time drops with k².
- Cons we accept: small absolute speed-ups (full OLS takes seconds, so the build step must stay cheap); projections create columns that mix categories (not interpretable, and least squares on projected columns adds bias); guarantees are for low-rank approximation of X, not directly for regression error; small k can drop a whole category group.
- Not chosen: rows; both.

#### 3b. Methods — decided: column leverage-score sampling (main), Gaussian JL projection, CountSketch
- Plot 1 = one curve per method (3) + uniform + full-model line (the guideline asks for one curve per approach tried).

**Column leverage-score sampling (main method)**
- Sample k columns with probability ∝ column leverage score (contribution to X's top singular directions); keep real columns, so the result stays interpretable.
- Sample without repeats (a duplicated column makes OLS singular); intercept always kept, not counted in k.
- No column weights: rescaling a column doesn't change OLS predictions.
- Pros: the standard column-selection method with guarantees for low-rank approximation; favours columns carrying independent information.
- Cons we accept: ignores y (keeps columns that describe X, not necessarily those that predict wage); needs an SVD of X (exact costs ~n·d², as much as full OLS); rare categories tend to score low and get dropped.
- SVD: approximate, from an SVD of a small row-sketch of X (an exact SVD costs about as much as full OLS, which would wipe out the speed-up).
- Rank: leverage scores computed for rank = k (scores columns against the top-k directions); the SVD is done once per repeat, only the scoring changes with k.


**Gaussian JL projection**
- X·G, where G is d × k with random normal entries; the same G applied to X_test.
- Pros: the textbook sketch; cost nnz(X)·k, cheap for us.
- Cons we accept: every new column mixes all categories (not interpretable); least squares on projected columns adds bias; the projected matrix is dense (~2.6M × k floats).

**CountSketch / sparse JL on columns**
- Each column is added, with a random sign, into one of k buckets; the same hashing applied to X_test.
- Pros: one pass, result stays sparse; it is the "hashing trick" used for categorical features, which suits one-hot data.
- Cons we accept: unrelated categories share a bucket (e.g. a state with an occupation), so accuracy at small k is poor; not interpretable.

- Not chosen: column-norm sampling; sampling by relevance to y; low-rank projection (truncated SVD).

### 4. Coreset

Fixed by the guideline: 5 rough models; sensitivity sᵢ = maxₜ [fᵢ(x̃ₜ)/F(P, x̃ₜ) + 1/n]; sample with pᵢ = sᵢ/S; weighted training. For OLS, fᵢ = (yᵢ − xᵢᵀβ)². The coreset uses all ~180 columns (independent of the column sketching).

#### 4a. Rough models — decided: OLS on a small uniform sample
- 5 seeds per repeat, each fitting OLS on a uniform sample of n₀ ≈ 10,000 rows (~0.4% of n).
- Same model and solver as everywhere else; minimum-norm least squares if a sample loses a category.
- Cost: n₀·d² per fit + one residual pass over all n rows (~5·nnz(X) for all five); counts toward the coreset's T_build.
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

#### 4c. Loss definition for Plots 3 and 4 — decided: mean (MSE) in the plot ratios, sum inside the sensitivities
- Sensitivities keep F as a sum, as their formula requires (fᵢ/F adds up to 1 over all points).
- Plots 3 and 4 use F = mean squared error: Plot 3 is unchanged by this; Plot 4 then compares test MSE with training MSE instead of being ~0.75 everywhere from the test set being ~¼ the size.
- F(P, y*) is always evaluated on the full training set without weights; weights are used only for training.
- Plot 4 gets a horizontal reference line for the full model's own gap, |MSE_test(x*)/MSE_train(x*) − 1|.
- Pros: Plot 4 compares like with like; test RMSE = √(test MSE), consistent with the other metrics.
- Cons we accept: must state on the slide that F means MSE in the plots; Plot 4 has a floor above zero (the full model's own train-to-test gap).
- Not chosen: sum everywhere (Plot 4 meaningless); sum rescaled by n_train/n_test (same numbers as the mean, explained less directly).

#### 4d. Sensitivity reporting — decided
- **Roughness α:** per repeat, the largest αₜ = F(P, x̃ₜ)/opt over the 5 rough models; report the median and min–max across the 5 repeats.
- **Total sensitivity S = Σ sᵢ:** median and min–max across repeats. Sanity check: S must fall between 2 and 6 (for each rough model fᵢ/F sums to 1, and the 1/n terms sum to 1); outside that range means a bug.
- **Distribution:** table of min, median, 90th / 99th / 99.9th percentiles, max, and the share of S carried by the top 1% of points (how unequal the sensitivities are — why the coreset can beat uniform).
- **Histogram of sᵢ/S, log x-axis:** all 5 repeats overlaid as outline lines (shows stability across seeds), log-spaced bins, vertical line at 1/n (the uniform probability: points to the right are sampled more than uniform would). Expect a cluster at the floor (sᵢ ≈ 1/n) for points every rough model fits almost perfectly.
- **Saving:** each repeat's sensitivity vector as float32 `.npy` (~10 MB per repeat), so plots never need the experiment rerun.
- Not chosen: median only for α / S; summary numbers only for the distribution; histogram of one repeat or of all repeats pooled.

### 5. Sizes and timing

#### 5a. Size grids — decided
- **Columns k:** 10, 20, 40, 60, 80, 120, 160 (out of d ≈ 180; k stays below d). Dense at small k where the methods should differ most from uniform, still covers the top of the range.
- **Coreset rows m:** 1k, 2k, 5k, 10k, 20k, 50k, 100k, 250k (out of n ≈ 2.6M), plotted on a log x-axis. Reaches a size where the speed-up nears 1, so the trade-off is shown honestly. The smallest sizes are below the rough-model sample n₀ = 10k (one sentence on the slide).
- Workload: columns 7 × 5 repeats × 4 curves = 140 OLS fits on n × k (a few minutes); coreset 8 × 5 × 2 = 80 small weighted fits (seconds).
- Not chosen: k evenly spaced (20–160) or log-spaced (5–160); m log-spaced small (500–20k, never reaches "large enough", and 500 rows often miss categories) or as fractions of n.

#### 5b. Timing — decided
1. **What each time includes**
   - T_full: OLS on the full training matrix (form XᵀX and Xᵀy, then solve). T_train: the same on a summary.
   - Left out of every time: loading, cleaning, building and scaling the matrix (shared by all methods), and predicting on the test set.
   - T_build, column methods: leverage = row-sketch + SVD + leverage scores + sampling + slicing; Gaussian = forming X·G; CountSketch = applying the hashing; uniform = drawing indices + slicing.
   - T_build, coreset: 5 rough fits + residual passes over all n rows + sensitivities + sampling + extracting rows and merging repeats; uniform = drawing m indices + extracting rows.
2. **One-off work reused across sizes** (SVD, sensitivities): full cost charged at every size — the honest end-to-end cost of building one summary. Not chosen: spreading the cost across sizes.
3. **Measurement:** `time.perf_counter`; one warm-up run before timing; T_full measured 5 times, median; each summary run timed once (the 5 repeats give median and min–max).
4. **Threads:** fixed at 1 thread via `threadpoolctl`, recorded. Stable, and speed-ups reflect the actual reduction in work; absolute times longer (full OLS tens of seconds). Not chosen: default all cores (noisy; the full model gains more from threads than small summaries, distorting speed-ups).
5. **Storage:** X kept sparse (CSR); the solver works on the small dense d × d matrix XᵀX, so the same code handles sparse and dense input. Each summary keeps its natural form (Gaussian projection is dense — part of that method's cost). Not chosen: all dense (~3.7 GB float64, slower).
- Everything on one machine with nothing else running; CPU and RAM recorded for the slide. Gradient boosting timed once, for the slide 2 table only.

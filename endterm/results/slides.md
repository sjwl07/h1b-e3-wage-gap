# Numbers for the slides (from results.csv and run_summary.json)

## Speed-up T_full / (T_build + T_train), median of 5 repeats

T_full = 1.174 s (median of 5, 1 thread). Build time of leverage and coreset includes their one-off scoring at every size.

| m | leverage | coreset | countsketch | uniform |
|---|---|---|---|---|
| 1,000 | 2.07× | 3.67× | 2.17× | 307.54× |
| 2,000 | 2.06× | 3.65× | 1.97× | 263.53× |
| 5,000 | 2.05× | 3.63× | 1.74× | 209.48× |
| 10,000 | 2.04× | 3.59× | 1.51× | 148.28× |
| 20,000 | 2.02× | 3.51× | 1.26× | 94.53× |
| 50,000 | 1.95× | 3.36× | 0.99× | 44.59× |
| 100,000 | 1.86× | 3.05× | 0.88× | 27.61× |
| 250,000 | 1.65× | 2.46× | 0.70× | 10.84× |

One-off scoring (median): leverage 0.540 s, coreset (5 rough fits + sensitivities) 0.294 s.

## Coreset: rough models and sensitivities (median, min–max over 5 repeats)

Rough models: OLS on 10,000 uniformly drawn training rows each, 5 per repeat.

| quantity | value |
|---|---|
| largest roughness α = F(P, x̃ₜ)/opt | 1.0284 (1.0266–1.0313) |
| total sensitivity S = Σ sᵢ (bounds 2–6) | 2.240 (2.231–2.254) |
| uniform probability 1/n | 3.81e-07 |
| sᵢ/S min | 1.701e-07 (1.691e-07–1.708e-07) |
| sᵢ/S median | 2.508e-07 (2.494e-07–2.51e-07) |
| sᵢ/S 90th percentile | 6.577e-07 (6.567e-07–6.614e-07) |
| sᵢ/S 99th percentile | 2.229e-06 (2.219e-06–2.273e-06) |
| sᵢ/S 99.9th percentile | 5.323e-06 (5.245e-06–5.391e-06) |
| sᵢ/S max | 1.665e-05 (1.639e-05–1.898e-05) |
| share of S in the top 1% of rows | 9.5 (9.3–9.5)% |
| max sᵢ/S ÷ 1/n | 43.7 (43.0–49.8)× |

## Fitted slopes on log–log axes (medians, m ≥ 10,000)

Least squares: F(P, y*) − opt = (y* − x*)ᵀXᵀX(y* − x*), so the training gap is quadratic in the parameter error: expect Plot 3 ≈ −1 and Plot 5 ≈ −½.

| quantity | leverage | coreset | CountSketch | uniform |
|---|---|---|---|---|
| Plot 3: training gap | -1.02 | -1.09 | -1.02 | -1.00 |
| Plot 5: ‖y* − x*‖/‖x*‖ | -0.51 | -0.54 | -0.56 | -0.37 |
| Plot 5: without intercept | -0.51 | -0.54 | -0.56 | -0.37 |

Plot 5 without the intercept = guideline value × 4.187–4.211 in every run (the intercept's error is negligible), so only the guideline panel is shown.

## Conclusion: rule 5c (smallest m with median test RMSE within 1% of full OLS)

Full OLS: test RMSE 0.2392, R² 0.5043, T_full 1.174 s.

| method | m | test RMSE (Δ vs full) | test R² (Δ) | build + train | time saved | speed-up | uniform at same m: RMSE / speed-up | training gap vs uniform | coefficient error vs uniform |
|---|---|---|---|---|---|---|---|---|---|
| leverage | 10,000 | 0.2407 (+0.64%) | 0.4980 (-0.0063) | 0.575 s | 0.599 s | 2.04× | 0.2428 / 148.3× | 0.99× | 0.36× |
| coreset | 10,000 | 0.2414 (+0.94%) | 0.4949 (-0.0094) | 0.327 s | 0.847 s | 3.59× | 0.2428 / 148.3× | 0.64× | 0.93× |
| countsketch | 20,000 | 0.2402 (+0.43%) | 0.5000 (-0.0043) | 0.932 s | 0.241 s | 1.26× | 0.2408 / 94.5× | 0.76× | 1.00× |
| uniform | 20,000 | 0.2408 (+0.67%) | 0.4976 (-0.0067) | 0.012 s | 1.161 s | 94.53× | 0.2408 / 94.5× | 1.00× | 1.00× |

Ratios < 1× in the last two columns mean the method beats uniform at the same m.


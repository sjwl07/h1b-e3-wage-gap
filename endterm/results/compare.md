# Slide 2: full OLS vs gradient boosting (whole training set, scored on the test set)

| model | test RMSE | test R² | train R² | validation RMSE | training time, 1 thread |
|---|---|---|---|---|---|
| OLS, 182 coefficients | 0.2392 | 0.504 | 0.530 | 0.2254 | 1.10 s |
| gradient boosting, 158 trees × 127 leaves | 0.2252 | 0.561 | 0.647 | 0.2112 | 58.0 s |

RMSE is in log wage, so 0.239 ≈ a typical miss of 27% of the wage. Boosting on all 8 cores: 40.1 s.

## Tuning (fit on 90% of training, early stopping on the employer-grouped 10% validation slice)

| max leaves | min samples per leaf | trees | validation RMSE | validation R² | seconds (all cores) |
|---|---|---|---|---|---|
| 31 | 20 | 246 | 0.2129 | 0.541 | 32.8 |
| 31 | 200 | 382 | 0.2125 | 0.542 | 45.4 |
| 127 | 20 | 169 | 0.2116 | 0.546 | 36.0 |
| 127 | 200 | 158 | 0.2112 | 0.548 | 35.4 |
| 255 | 20 | 89 | 0.2117 | 0.545 | 29.6 |
| 255 | 200 | 155 | 0.2117 | 0.545 | 45.6 |

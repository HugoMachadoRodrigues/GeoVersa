# Fit DB-TARF and predict a test set

DB-TARF (Design-Based Targeted Adaptive Residual Forest) fits a
random-forest base learner on `train_df` and adds a cross-fitted,
out-of-fold-selected residual correction, then predicts `test_df`. A
correction is adopted only when it lowers the out-of-fold RMSE of the
calibration sample.

## Usage

``` r
dbtarf_train_predict(
  train_df,
  test_df,
  response_name,
  predictor_names = NULL,
  coord_names = "auto",
  ...
)
```

## Arguments

- train_df:

  A data frame with the response, predictors and (optionally) coordinate
  columns.

- test_df:

  A data frame with the same predictor (and coordinate) columns as
  `train_df`.

- response_name:

  Character; name of the response column in `train_df`.

- predictor_names:

  Character vector of predictor column names, or `NULL` (default) to
  infer them from `train_df`.

- coord_names:

  Length-2 character vector of coordinate column names, or `"auto"`
  (default) to detect them.

- ...:

  Further arguments passed to the internal training routine (e.g.
  `n_folds`, `lambda_grid`, `rf_tune`, `train_seed`), and the top-k
  profile-ensemble controls `ensemble_top_k` (integer \\\ge 1\\, default
  `1`: the single best profile, i.e. no blending), `ensemble_weighting`
  (`"softmax"`, `"inverse"` or `"uniform"`) and `ensemble_temperature`
  (positive, default `0.75`); see `dbtarf_default_params`. The ensemble
  blends the top-k RF profiles (ranked by out-of-fold RMSE) and only
  activates when `fair_profile_search` is `TRUE`, (`rf_tune` or
  `resid_rf_tune`) is `TRUE` and `ensemble_top_k > 1`.

## Value

A list with the test predictions (`pred_test`), the base-RF predictions
(`pred_test_base`), conformal prediction-interval half-widths (`pi_q90`,
`pi_q95`), per-run `diagnostics` and the `candidate_table`. When
`ensemble_top_k > 1` the `diagnostics` additionally record
`ensemble_applied`, `ensemble_size`, `ensemble_weighting`,
`ensemble_temperature`, `ensemble_profiles`, `ensemble_profile_oof_rmse`
and `ensemble_weights`, and `candidate_table` gains `ensemble_member`,
`ensemble_rank` and `ensemble_weight` columns. Note that when the
ensemble is applied the conformal half-widths (`pi_q90`, `pi_q95` and
the `_w`/`_sp` variants) are inherited from the single best (top-ranked
OOF) profile and are *not* recalibrated against the blended `pred_test`;
the conformal coverage guarantee therefore pertains to the best single
profile, not to the blended point estimate
(`diagnostics$ensemble_pi_from_best` flags this).

## Examples

``` r
set.seed(1)
n <- 120
tr <- data.frame(y = rnorm(n), a = rnorm(n), b = rnorm(n))
te <- tr[1:15, ]
out <- dbtarf_train_predict(tr, te, "y", c("a", "b"),
                            coord_names = NULL, rf_tune = FALSE,
                            fair_profile_search = FALSE)
#> [DBTARF] cross-fitting residual candidates (n=120, folds=5)...
#> [DBTARF] OOF RF RMSE=0.934 | selected=quadratic_cal lambda=NA OOF RMSE=0.878
#> [DBTARF] cross-fitting residual candidates (n=96, folds=4)...
#> [DBTARF] OOF RF RMSE=0.930 | selected=linear_cal lambda=NA OOF RMSE=0.883
#> [DBTARF] cross-fitting residual candidates (n=96, folds=4)...
#> [DBTARF] OOF RF RMSE=0.981 | selected=quadratic_cal lambda=NA OOF RMSE=0.901
#> [DBTARF] cross-fitting residual candidates (n=96, folds=4)...
#> [DBTARF] OOF RF RMSE=0.969 | selected=linear_cal lambda=NA OOF RMSE=0.835
#> [DBTARF] cross-fitting residual candidates (n=96, folds=4)...
#> [DBTARF] OOF RF RMSE=0.946 | selected=linear_cal lambda=NA OOF RMSE=0.878
#> [DBTARF] cross-fitting residual candidates (n=96, folds=4)...
#> [DBTARF] OOF RF RMSE=0.995 | selected=linear_cal lambda=NA OOF RMSE=0.889
head(out$pred_test)
#> [1] 0.18707230 0.06027845 0.19263833 0.29087873 0.05978326 0.19147811
```

# Methods

## Models

- **Naive / seasonal naive**: repeat the last value / last season.
- **Mean / drift**: historical mean; last value plus average historical slope.
- **Moving average**: mean of the last `window` observations.
- **SES**: level updated as `α·y + (1−α)·level`.
- **Holt**: level + trend exponential smoothing.
- **Holt-Winters (additive)**: level + trend + seasonal indices, initialized
  from the first two seasons.
- **Linear trend**: OLS of value on time index.
- **AR(p)**: OLS with intercept on lagged values, solved via Gaussian
  elimination on the normal equations (ridge 1e-8 for stability), forecast
  recursively.
- **Ensemble**: mean/median/trimmed-mean combination of base models.

## Intervals

Residual sigma from in-sample one-step residuals; normal intervals widen as
`z·σ·sqrt(1+0.05(h−1))`. Quantile and split-conformal variants are available
in `intervals.py`.

## Evaluation

Rolling-origin backtesting: train on `values[:t]`, forecast `horizon` steps,
advance by `step`, aggregate MAE/RMSE/MAPE/sMAPE/MASE/bias/R²/directional
accuracy across folds. Model selection ranks by aggregate RMSE.

## Decomposition

Classical centered-moving-average trend, per-position seasonal indices
(centered to sum to zero for additive), residual remainder. Seasonal
strength follows the Hyndman formulation `max(0, 1 − Var(R)/Var(S+R))`.

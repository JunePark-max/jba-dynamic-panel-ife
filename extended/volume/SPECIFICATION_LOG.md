# Stock volume and volatility: rules fixed before estimation (2026-12-23)
Data: daily S&P 500 constituents file, 2013-02 to 2018-02 (public GitHub copy). Only stocks with all 1,259 trading days and valid prices.
Split: stocks are divided at random (seed 2026) into an exploration half and a confirmation half.
Exploration: any pair (y, lagged x) among log volume (V), log range volatility (S), return (R), absolute return (A); periods of 5, 10 and 20 trading days. All combinations are counted and disclosed.
Criteria: the five criteria of UK_Specification.md, same thresholds, factor number by the joint criterion, also at r-1 and r+1.
Only one specification, the best on the exploration half, is taken to the confirmation half. JBA and all comparison estimators are run only if it passes there; everything is then reported.

## Frozen after exploration, before the confirmation half was used
Explored on the first half: 36 pairs of raw series; 45 specifications with AR(2) surprises; 8 with longer-memory filters (81 + 8 = 89 in total).
Chosen: weekly data (5 trading days). y = log volume. x = volatility surprise of the previous week.
The surprise is the forecast error of log range volatility from unit regressions on the last week and the mean of the last four weeks, estimated on past data only (80 initial weeks), less five common components with loadings from past data only.
Reason: the only specification with a disturbance-feedback share above 5% that passed all criteria at the selected factor number with a two-term filter.
The confirmation half must pass at the selected r. Results at r-1 and r+1 are reported as well.

## Confirmation: passed at r-1, r and r+1. Estimation plan, fixed before any JBA run
Samples: confirmation half (main), exploration half, all stocks. r by the joint criterion.
K=1: volatility surprise. K=2: adds the return surprise. K=3: adds the absolute-return surprise. All filters as above (return: AR(2) with five components).
Estimators: JBA, JBA with Pi=0, IFE, MW, IV2, DCCEP with four and T^(1/3) lags. All are reported.

## Short-window validation, fixed before it was run (after the long-panel JBA estimates had been seen)
The fitted feedback extends slightly beyond two lags, so the long-panel JBA estimate of phi may be biased upward.
Benchmark: MW on the full 169 weeks of the same half of stocks (long T, small bias, not our method).
Windows: 4 non-overlapping windows of 42 weeks and 8 of 21 weeks, both halves. r is the full-sample value. Same y and x series.
Report: mean deviation and root mean squared deviation from the benchmark, for JBA, JBA with Pi=0, IFE, MW, IV2, DCCEP. All windows are reported whatever the result.

## Extension fixed before running: the same short-window comparison for K=2 and K=3; benchmark MW on 169 weeks of the same sample, r by the joint criterion on that sample. A second benchmark (IFE on 169 weeks) is reported to check dependence on the benchmark.

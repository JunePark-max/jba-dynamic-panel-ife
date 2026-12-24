# Extended model: simulations and applications (December 2026)

```
y_it = φ y_i,t-1 + x_it'β + λ_i'f_t + u_it
x_it = Δ_i'f_t + A x_i,t-1 + κ y_i,t-1 + Σ_j γ_j u_i,t-j + v_it
```

The original model sets A = 0 and κ = 0. The JBA estimator is not included. Its archived
estimates are, so every comparison below can be recomputed.

## Contents

| Folder | Content |
|---|---|
| `volume/` | Stock application: data preparation, sample split, specification log, plan for the later period, window estimates of all estimators, specification checks |
| `monte_carlo/` | Data-generating process, estimates for all 22,300 panels (`all_panels.csv.gz`), cell summary |
| `producer_prices/` | Extended-model estimates for the European producer-price panel |
| `figures/` | Figure in the main README and its script |
| `bench.py` | IFE, MW, IV2 and dynamic CCE, using `code/benchmarks` |

In the files, `JBA` or `JBA-X` is the extended estimator and `JBA0` or `JBA-R` the version with A = 0 and κ = 0.

## Stock application

Outcome: log weekly trading volume. Regressor: last week's volatility surprise, built from past data only.
A volume shock and a volatility shock usually arrive together, so the regressor responds to last week's
outcome disturbance. This share is 11–13% here and at most 0.25% in the producer-price panel.

| | 2013–2018 | 2018–2023 (specification unchanged) |
|---|---|---|
| JBA persistence, samples A / B | 0.518 / 0.519 | 0.523 / 0.520 |
| JBA volatility coefficient | −0.113 / −0.126 | −0.108 / −0.124 |
| JBA closer than bias-corrected IFE | 33 of 36 | 32 of 36 |
| closer than IFE / IV2 / dynamic CCE | 34 / 23 / 24 | 31 / 29 / 16 |
| failed JBA windows | 3 of 72 | 12 of 72 |

Samples A and B are random halves of the stocks. In 2013–2018, B was used to choose the specification and A to check it.

**Limits**
- The 169-week benchmark is an estimate. The 36 comparisons are correlated and are not a test.
- The disturbance feedback lasts longer than the two lags the model assumes, so standard errors are descriptive.
- With known coefficients (simulated windows), JBA was much better at 21 weeks but not at 42 weeks.
- 89 specifications were explored on half of the stocks before one was fixed. Several other data sets were screened and rejected.
- Only stocks that survived to the end of each period are included.

## Simulation

- 90 main designs (K = 1, 2, 3; N = 100, 300; T = 20, 50, 100), 200 replications each, plus stress and calibrated designs.
- Persistence: lower RMSE than IFE, MW, IV2 and dynamic CCE (where computable) in every main design. First slope: lower than MW in 84 of 90.
- 95% intervals for persistence cover only 78% when T = 20 and persistence is 0.8.
- If a second lag of x is wrongly omitted, JBA is clearly worse than MW.

## Reproduce

```bash
python extended/monte_carlo/check_benchmarks.py            # five of 22,300 panels
python extended/volume/get_data.py                         # downloads the 2013-2018 file, checks its hash
python extended/volume/prepare_volume.py extended/volume/all_stocks_5yr.csv panels
python extended/volume/compare_windows.py earlier panels   # benchmarks in 72 windows, then the counts
python extended/volume/compare_windows.py later            # counts for 2018-2023 from the archive
```

Both checks reproduce the archived benchmark estimates (largest difference below 1e-8).

## Data

- 2013–2018: Kaggle dataset `camnugent/sandp500`, read from the public copy in `plotly/datasets`.
- 2018–2023: Yahoo Finance through `yfinance`. The raw data are not redistributed. `volume/later_period/download.py`
  shows how they were obtained; check Yahoo's terms before using it.

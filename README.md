# Regressor–Disturbance Dependence in Dynamic Panels with Interactive Fixed Effects

Results, data and benchmark code for the paper by **June Park** (2026).
The paper and its supplementary material are in [`paper/`](paper/) and on SSRN.

The paper proposes **JBA (joint bias averaging)**, an estimator for dynamic panel
models with interactive fixed effects in which the regressors may respond to past
idiosyncratic shocks of the outcome:

```
y_it = φ y_i,t-1 + x_it'β + λ_i'f_t + u_it
x_it = Δ_i'f_t + Σ_j γ_j u_i,t-j + v_it
```

> **Code availability.** The JBA estimator and its inference code are not included
> in this repository; they are kept private until the method is published. Everything else is here: archived JBA results, the data, the
> data-generating process, all benchmark estimators, and the scripts that rebuild
> every table of the paper.

## Update, December 2026: extended model and a stock-market application

The model now also lets the regressors depend on their own lags and on the lagged
outcome. Results, data preparation and benchmark code are in [`extended/`](extended/).
They are newer than the paper in `paper/`, which covers the original model.

- **Application.** Weekly trading volume and volatility of about 400–470 US stocks,
  2013–2023. The specification was fixed on data up to February 2018 and then applied
  once, unchanged, to the next five years. The estimates were almost the same: JBA
  persistence 0.52 in all four samples, and a volatility coefficient between −0.13 and −0.11.
- **Short samples.** Estimates from 21- and 42-week windows were compared with a 169-week
  estimate. JBA was closer than bias-corrected IFE in 33 of 36 comparisons in the first
  period and 32 of 36 in the second. Dynamic CCE was as close or closer in many cases.
- **Simulation (22,300 panels).** Lower persistence RMSE than IFE and its bias correction in
  all 90 main designs. The known failures are reported too, most importantly when a lag is
  missing from the regressor equation.

![Short-window estimates against the long sample](extended/figures/short_windows.png)

*Smaller is better. One regressor (K = 1). The 169-week value is a bias-corrected IFE estimate, not a known true value.*

## Main findings of the paper (original model)

- **Simulation (16,000 panels; K = 1, 2, 3 regressors; T = 10–100).** JBA has a lower
  RMSE than the Moon–Weidner (2017) bias-corrected IFE estimator in all 64
  coefficient comparisons. With bias-adjusted JBA inference, average 95% coverage
  of the first slope is 94–95% in every (φ, T) cell, and coverage of the
  persistence coefficient is 92–95% for φ = 0.5 and for T ≥ 50. In short,
  highly persistent panels it is lower (about 71% at φ = 0.8, T = 10, and 86% at
  T = 20).
- **Comparison with a Bai (2024)-type quasi-FIML benchmark.** On matched panels JBA
  has a lower persistence RMSE in all 12 short-panel and all 12 longer-panel cells.
  The benchmark is an independent implementation, not Bai's program.
- **Empirical application (355 EU country–industry units, 2009Q2–2025Q4).** Lagged
  innovations in firms' selling-price expectations are positively associated with
  producer-price inflation (JBA coefficient 0.082–0.086 across K = 1, 2, 3). A matrix
  serial-dependence diagnostic flags departures from the auxiliary assumptions, so
  standard errors are reported as conditional on the working model.

## Repository layout

```
paper/        paper with supplementary material (PDF)
data/         frozen panel, parsed survey balances, pre-registration, data sources
code/
  dgp/              simulation data-generating process (seeded as in the paper)
  benchmarks/       IFE, MW, DCCEP, IV2, agLasso, Bai (2024)-type quasi-FIML
  simulation/       re-run the benchmark estimators on the paper's panels
  empirical/        data construction and empirical benchmark estimates
  bai_comparison/   JBA vs Bai-type quasi-FIML comparison (T = 10, 20)
  bai2024_table2/   approximate replication of Bai (2024), Table 2
  tables/           rebuild every table of the paper from archived results
extended/     December 2026 update: extended model, stock application, 22,300-panel study
results/
  simulation/raw/        replication-level results, 160,000 rows (all estimators, incl. JBA)
  simulation/summaries/  cell summaries
  bai_comparison/        Bai comparison results (short and longer panels)
  empirical/             empirical estimates, diagnostics, IC2, feedback strength
tables/       LaTeX tables as they appear in the paper
```

## Reproducing

Python 3.12 or later.

```bash
pip install -r requirements.txt

# 1. Rebuild all tables of the paper from the archived results (seconds)
python code/tables/make_simulation_tables.py
python code/tables/make_empirical_tables.py
python code/tables/make_bai_table.py

# 2. Re-estimate archived panels with the benchmark estimators (seconds)
python code/simulation/run_benchmarks.py --check

# 3. Empirical data construction and benchmark estimates (about a minute)
#    (optional first step: download the EC archive into data_raw/ and run
#     python code/empirical/get_survey.py to rebuild data/survey_subsectors.csv)
python code/empirical/build_panel.py
python code/empirical/run_benchmarks_empirical.py

# 4. Bai comparison and Bai (2024) Table 2 smoke tests (a few minutes)
cd code/bai_comparison && python run_compare.py --smoke && cd ../..
cd code/bai2024_table2 && python run_table2.py --smoke && cd ../..
```

Checks run before release: the table scripts reproduce the paper's tables exactly;
re-estimated benchmark panels match the archived results to within 1e-9; the
empirical IC2 selects r = 8 for every K and the benchmark estimates match the
archived ones to within 1e-9; both smoke tests pass.

## Notes on the benchmark implementations

IV2 (following Norkute, Sarafidis, Yamagata and Cui, 2021), the agLasso estimators
(partial implementation in the style of Lu and Su, 2016) and the Bai (2024)-type
quasi-FIML are independent implementations written for this study; none is the
original authors' code. The Bai-type estimator parameterizes the paper's structural
system directly and is not Bai's original estimator.

## Use of AI tools

ChatGPT (OpenAI) and Claude (Anthropic) were used in this project, including for
theoretical derivations, code, simulations, data analysis and drafting. The author
directed the work and is responsible for its content.

## Citation

June Park (2026). *Regressor–Disturbance Dependence in Dynamic Panels with
Interactive Fixed Effects.* Working paper, SSRN.

# Out-of-period check: fixed 2026-12-23 before any post-2018 data were obtained
Nothing in the model is chosen again. Code: prepare_volume.py (V3), and the window code of V3.
Data: daily high, low, close and volume of S&P 500 stocks after 7 February 2018 (the last day used in V3).
Period: the first 1,259 trading days after that date, the same length as in V3 (about February 2018 to February 2023), so T=169 weeks after the 80-week start.
Stocks: complete and valid records on all days. Split into two random halves with seed 2026. Both halves are reported with the same status.
Same definitions, filters, SD rule, factor criterion, criteria, windows (4 x 42 and 8 x 21 weeks), K=1,2,3, estimators and benchmark (full-sample MW). The six V3 tickers get no special treatment; any stock with a close-to-close log change above .5 is listed and one run without such stocks is reported.
Run once. The result is reported in the paper whatever it is: the five criteria, lags 3-4 of the disturbance, the 36 comparisons against MW, IFE, IV2, DCCEP and the failures.
The period contains the 2020 market stress, so the homoskedasticity assumption is less plausible than in V3. This is noted now, not as an explanation afterwards.
Data source rule: the first source found that has adjusted or unadjusted daily OHLCV for at least 400 S&P 500 stocks over the whole period. Coverage and dates may be inspected before the run; estimates may not.

## Added before any data were obtained: source and universe
Source: Yahoo Finance through the yfinance package, run by the author. Unadjusted for dividends (auto_adjust=False); Yahoo already adjusts prices and volume for splits.
Universe: the 505 tickers of the V3 file, i.e. the index around February 2018, the start of the new period. Known ticker changes are followed. Stocks without complete valid records are dropped, so the sample is conditional on survival to February 2023.
If fewer than 400 stocks remain, the run is still made and the number is reported.

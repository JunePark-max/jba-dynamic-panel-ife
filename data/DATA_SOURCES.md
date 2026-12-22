# Data sources

| File | Content | Source |
|---|---|---|
| `panel.csv` | Monthly industrial producer price indices and selling-price expectations (Q6), 355 country–industry units, 2005-01 to 2025-12 (frozen extract used in the paper) | Eurostat, short-term business statistics (industrial producer prices); European Commission, DG ECFIN Business and Consumer Surveys |
| `survey_subsectors.csv` | Q2 (order-book levels), Q5 (production expectations) and Q6 balances parsed from the EC archive (industry, NACE Rev. 2 sub-sectors, seasonally adjusted; file `industry_subsectors_sa_nace2.zip` from the DG ECFIN subsector data download page) by `code/empirical/get_survey.py`; to rebuild, place that zip in `data_raw/` | derived |
| `PREREGISTRATION.txt` | Empirical specification recorded before the Q2/Q5 series were downloaded (verbatim; its SHA256 is in `results/empirical/manifest.json`) | author |

Eurostat and European Commission data are reused under the European Commission's
reuse policy (Commission Decision 2011/833/EU), with acknowledgement of the source.
The original raw Eurostat PPI extraction is not included; `panel.csv` is the frozen
processed panel.

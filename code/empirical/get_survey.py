"""Download and parse the DG ECFIN industry survey, NACE 2 sub-sectors, seasonally adjusted.

Output: data/survey_subsectors.csv with columns country, industry, month, q2, q5, q6
  q2 = Q2 assessment of order-book levels (balance), q5 = Q5 production expectations (balance),
  q6 = Q6 selling price expectations (balance; used only to validate the parse against panel.csv).
Also writes results/data_report.txt (source URL, SHA256, parse and validation statistics).

The zip is looked for first in data_raw/ (manual download), then downloaded from the EC site.
Manual download page (if the automatic download fails):
  https://economy-finance.ec.europa.eu/economic-forecast-and-surveys/business-and-consumer-surveys/download-business-and-consumer-survey-data/subsector-data_en
  -> "Industry, seasonally adjusted" zip; put it in data_raw/ without renaming it.
"""
import datetime as dt
import hashlib
import io
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data_raw'
OUT = ROOT / 'data' / 'build_logs'
BASE = 'https://ec.europa.eu/economy_finance/db_indicators/surveys/documents/series/nace2_ecfin_{}/industry_subsectors_sa_nace2.zip'
QUESTIONS = {2: 'q2', 5: 'q5', 6: 'q6'}
COUNTRY_ALIAS = {'GR': 'EL', 'GB': 'UK'}


def candidate_urls(today=None):
    d = today or dt.date.today()
    y, m = d.year, d.month
    for _ in range(18):
        yield BASE.format(f'{y % 100:02d}{m:02d}')
        m -= 1
        if m == 0:
            y, m = y - 1, 12


def get_zip(report):
    RAW.mkdir(exist_ok=True)
    local = sorted(RAW.glob('*.zip'))
    if local:
        report.append(f'source: local file {local[-1].name}')
        return local[-1].read_bytes()
    for url in candidate_urls():
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (research download)'})
            with urllib.request.urlopen(req, timeout=60) as r:
                b = r.read()
            if b[:2] == b'PK':
                name = RAW / f"{url.split('/')[-2]}_industry_subsectors_sa_nace2.zip"
                name.write_bytes(b)
                report.append(f'source: {url}')
                return b
        except Exception as e:  # try the previous month's release
            report.append(f'  not available: {url} ({type(e).__name__})')
    raise SystemExit('Automatic download failed. Download the zip manually (see top of get_survey.py), '
                     'put it in the data_raw folder and run again.')


def parse_code(code, countries, industries):
    """Return (country, nace, question) for a BS series code, else None. Token order is not assumed."""
    if not isinstance(code, str):
        return None
    tok = [t for t in re.split(r'[.\s_:/-]+', code.strip().upper()) if t]
    if 'INDU' not in tok or 'BS' not in tok:
        return None
    cty = [COUNTRY_ALIAS.get(t, t) for t in tok if COUNTRY_ALIAS.get(t, t) in countries]
    nace = [int(m.group(1)) for t in tok for m in [re.fullmatch(r'C?(\d{2})', t)] if m and int(m.group(1)) in industries]
    qs = [int(m.group(1)) for t in tok for m in [re.fullmatch(r'Q?([1-9])', t)] if m]
    if len(cty) == 1 and len(nace) == 1 and len(qs) == 1:
        return cty[0], nace[0], qs[0]
    return None


def to_month(v):
    if isinstance(v, (dt.datetime, dt.date, pd.Timestamp)):
        return f'{v.year:04d}-{v.month:02d}'
    if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v) and 20000 < v < 60000:
        d = dt.date(1899, 12, 30) + dt.timedelta(days=int(v))
        return f'{d.year:04d}-{d.month:02d}'
    if isinstance(v, str):
        s = v.strip()
        m = re.fullmatch(r'(\d{4})[-/.M]?(\d{1,2})(?:[-/.]\d{1,2})?(?:\s.*)?', s)
        if m and 1 <= int(m.group(2)) <= 12:
            return f'{int(m.group(1)):04d}-{int(m.group(2)):02d}'
        try:
            t = pd.to_datetime(s, dayfirst=False)
            return f'{t.year:04d}-{t.month:02d}'
        except Exception:
            return None
    return None


def sheets_from_zip(b):
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        for name in z.namelist():
            low = name.lower()
            data = z.read(name)
            if low.endswith(('.xlsx', '.xlsm', '.xls')):
                for sh, df in pd.read_excel(io.BytesIO(data), sheet_name=None, header=None).items():
                    yield f'{name}:{sh}', df
            elif low.endswith('.csv'):
                yield name, pd.read_csv(io.BytesIO(data), header=None, sep=None, engine='python')


def parse(b, countries, industries, report):
    long, seen = [], {}
    listing = []
    for label, df in sheets_from_zip(b):
        top = df.head(20)
        counts = [sum(parse_code(c, countries, industries) is not None for c in row) for _, row in top.iterrows()]
        listing.append(f'{label}: shape {df.shape}; first cells {[str(c)[:30] for c in df.iloc[0, :4].tolist()]}')
        if not counts or max(counts) == 0:
            continue
        h = int(np.argmax(counts))
        months = df.iloc[h + 1:, 0].map(to_month)
        for j, code in enumerate(df.iloc[h]):
            key = parse_code(code, countries, industries)
            if key is None or key[2] not in QUESTIONS:
                continue
            vals = pd.to_numeric(df.iloc[h + 1:, j], errors='coerce')
            s = pd.Series(vals.values, index=months.values)
            s = s[s.index.notna()]
            if key in seen:
                a = seen[key].reindex(s.index)
                ok = np.allclose(a.values, s.values, equal_nan=True)
                if not ok:
                    raise SystemExit(f'Conflicting duplicate series {key} in {label}')
                continue
            seen[key] = s
            long.append(pd.DataFrame(dict(country=key[0], industry=key[1], question=QUESTIONS[key[2]],
                                          month=s.index, value=s.values)))
    (OUT / 'survey_file_listing.txt').write_text('\n'.join(listing), encoding='utf-8')
    if not long:
        raise SystemExit('No usable series codes were found. Check data/build_logs/survey_file_listing.txt.')
    d = pd.concat(long)
    report.append(f'parsed series: {len(seen)} (q2 {sum(k[2]==2 for k in seen)}, q5 {sum(k[2]==5 for k in seen)}, q6 {sum(k[2]==6 for k in seen)})')
    return d.pivot_table(index=['country', 'industry', 'month'], columns='question', values='value').reset_index()


def main():
    OUT.mkdir(exist_ok=True)
    report = [f'run: {dt.datetime.now().isoformat(timespec="seconds")}']
    panel = pd.read_csv(ROOT / 'data' / 'panel.csv')
    countries = set(panel.country); industries = set(panel.industry)
    b = get_zip(report)
    report.append(f'zip SHA256: {hashlib.sha256(b).hexdigest()}  bytes: {len(b)}')
    s = parse(b, countries, industries, report)
    for q in QUESTIONS.values():
        if q not in s:
            s[q] = np.nan
    # validation: the downloaded Q6 must reproduce the frozen price-expectation balances in panel.csv
    m = panel.merge(s, on=['country', 'industry', 'month'], how='left')
    ok = m[['price_expectations', 'q6']].dropna()
    units_matched = m.dropna(subset=['q6']).groupby(['country', 'industry']).ngroups
    corr = np.corrcoef(ok.price_expectations, ok.q6)[0, 1] if len(ok) > 10 else np.nan
    mad = float(np.median(np.abs(ok.price_expectations - ok.q6))) if len(ok) else np.nan
    report.append(f'Q6 validation vs panel.csv: matched units {units_matched}/355, pooled corr {corr:.4f}, '
                  f'median |diff| {mad:.3f} balance points, share exactly equal (|diff|<0.05) '
                  f'{np.mean(np.abs(ok.price_expectations - ok.q6) < .05):.3f}')
    s.to_csv(ROOT / 'data' / 'survey_subsectors.csv', index=False)
    (OUT / 'data_report.txt').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print('\n'.join(report))
    if not (units_matched >= 0.9 * 355 and corr >= 0.95):
        raise SystemExit('VALIDATION FAILED: the parsed file does not reproduce Q6 in panel.csv. '
                         'Check the report in data/build_logs. No estimation was run.')
    print('validation passed')


if __name__ == '__main__':
    main()

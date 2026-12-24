"""Downloads the 2013-2018 file from the public mirror and checks its hash.  python get_data.py"""
import urllib.request,hashlib; from pathlib import Path
U='https://raw.githubusercontent.com/plotly/datasets/0c447c47b757ad74edecab31f0d72f849d2e67c2/all_stocks_5yr.csv'; f=Path(__file__).resolve().parent/'all_stocks_5yr.csv'
if not f.exists(): urllib.request.urlretrieve(U,f)
assert hashlib.sha256(f.read_bytes()).hexdigest()=='6aea253cd19de60b568143991aaf1fa482456565c389205658d236e595e716cf','hash differs from the file used in the paper'; print('OK',f)

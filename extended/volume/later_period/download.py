"""Downloads daily prices and volume from Yahoo Finance and writes stock_data_2018_2023.csv.gz. No estimation is done here."""
import sys,time,json,datetime as dt; from pathlib import Path; import pandas as pd
R=Path(__file__).resolve().parent; START,END='2018-01-02','2023-04-01'; OUT=R/'stock_data_2018_2023.csv.gz'
# company continues under a new symbol
ALT={'FB':'META','ANTM':'ELV','CTL':'LUMN','HCP':'DOC','PCLN':'BKNG','WYN':'TNL','LUK':'JEF','SYMC':'GEN','UTX':'RTX','BBT':'TFC','HRS':'LHX','JEC':'J','ABC':'COR','TMK':'GL','WLTW':'WTW','DISCA':'WBD','FBHS':'FBIN','BLL':'BALL','KORS':'CPRI','DPS':'KDP','BHGE':'BKR','HCN':'WELL','ADS':'BFH','GPS':'GAP','PKI':'RVTY','RE':'EG','FISV':'FI','FLT':'CPAY','MYL':'VTRS','LB':'BBWI','CBG':'CBRE','DWDP':'DD','NCLH':'NCLH','PEAK':'DOC','COG':'CTRA','WLTW':'WTW','INFO':'INFO','VIAB':'PARA','CBS':'PARA'}
def fetch(sy,yf):
    got={}
    for i in range(0,len(sy),25):
        b=sy[i:i+25]
        for k in range(4):
            miss=[s for s in b if s not in got]
            if not miss: break
            try:
                d=yf.download(miss,start=START,end=END,auto_adjust=False,actions=False,group_by='ticker',progress=False,threads=4)
                for s in miss:
                    if s in d.columns.get_level_values(0):
                        q=d[s][['Open','High','Low','Close','Volume']].dropna(how='all')
                        if len(q): got[s]=q
            except Exception as e: print('  retry',repr(e)[:80])
            if k<3 and any(s not in got for s in b): time.sleep(3*(k+1))
        print(f'{min(i+25,len(sy))}/{len(sy)} requested, {len(got)} received',flush=True)
    return got
def main(yf):
    t=[x for x in (R/'tickers.txt').read_text().split() if x]; y=lambda s:s.replace('.','-'); got=fetch([y(s) for s in t],yf); full=max(len(q) for q in got.values()) if got else 0; need=[ALT[s] for s in t if s in ALT and len(got.get(y(s),[]))<full]; alt=fetch(sorted(set(need)),yf) if need else {}
    L=[]; used=[]; seen=set()
    for s in t:
        q,sym=got.get(y(s)),y(s)
        if (q is None or len(q)<full) and s in ALT and ALT[s] in alt and len(alt[ALT[s]])>(0 if q is None else len(q)): q,sym=alt[ALT[s]],ALT[s]
        if q is None or sym in seen: continue
        seen.add(sym); q=q.copy(); q.columns=['open','high','low','close','volume']; q.insert(0,'date',pd.to_datetime(q.index).strftime('%Y-%m-%d')); q['Name']=s; q['symbol']=sym; L.append(q.round(4)); used.append(len(q))
    if not L: return False,'No data received. Send a photo of this window to Claude.'
    pd.concat(L).to_csv(OUT,index=False,compression='gzip'); n=sum(u==full for u in used); (R/'download_info.json').write_text(json.dumps(dict(when=dt.datetime.now().isoformat(),yfinance=yf.__version__,start=START,end=END,tickers=len(t),received=len(used),complete=n,days=full)))
    return n>=300,f'{len(used)} of {len(t)} stocks received, {n} with all {full} days.\nFile: {OUT.name} ({OUT.stat().st_size/1e6:.1f} MB)\n'+('DONE. Send this file to Claude.' if n>=300 else 'Too few stocks. Wait 30 minutes and run RUN.bat again.')
if __name__=='__main__':
    try: import yfinance as yf; ok,msg=main(yf)
    except Exception as e: ok,msg=False,f'STOPPED: {e!r}\nSend a photo of this window to Claude.'
    print('\n'+msg)
    try: import ctypes; ctypes.windll.user32.MessageBoxW(0,msg,'JBA stock data',(0x40 if ok else 0x10)|0x40000|0x10000)
    except Exception: pass

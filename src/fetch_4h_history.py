import sys,pickle; sys.path.insert(0,'src'); import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from fetch import crypto
a=pickle.load(open(sys.argv[1],'rb')); b=pickle.load(open(sys.argv[2],'rb')); seen=set(a)|set(b); mode=sys.argv[3]; U=[s for s in crypto.universe()]
S=[s for s in U if s not in seen] if mode=='rest' else U
t0,t1=(pd.Timestamp('2021-06-01'),pd.Timestamp('2027-01-01')) if mode=='rest' else (pd.Timestamp('2017-08-01'),pd.Timestamp('2022-04-10'))
def get(s):
    t=int(t0.timestamp()*1e3); L=[]
    try:
        while t<t1.timestamp()*1e3:
            d=crypto.klines(s,'4h',start_ms=t)
            if not len(d): break
            L.append(d); t=int(d.datetime.iloc[-1].timestamp()*1e3)+14400000
            if len(d)<999: break
    except Exception as e: return s,None
    if not L: return s,None
    d=pd.concat(L,ignore_index=True); return s,d[d.datetime<t1].reset_index(drop=True)
with ThreadPoolExecutor(6) as ex: o={s:d for s,d in ex.map(get,S) if d is not None and len(d)>3000}
pickle.dump(o,open(sys.argv[4],'wb')); print(mode,len(S),'asked',len(o),'kept',sum(map(len,o.values())),'bars')

import requests,time,sys,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
S=requests.Session(); U="https://data-api.binance.vision/api/v3/klines"
def get(sym):
    t=int(pd.Timestamp('2018-01-01').timestamp()*1e3); out=[]
    while True:
        r=S.get(U,params=dict(symbol=sym,interval='1h',startTime=t,limit=1000),timeout=20).json()
        if not r: break
        out+=[(q[0],*map(float,q[1:5])) for q in r]; t=r[-1][0]+3600000
        if len(r)<1000: break
    d=pd.DataFrame(out,columns=list('tohlc')); d['t']=pd.to_datetime(d.t,unit='ms'); return sym,d
SY=['BTCUSDT','ETHUSDT','BNBUSDT','XRPUSDT','ADAUSDT','LTCUSDT','LINKUSDT','SOLUSDT']
with ThreadPoolExecutor(4) as ex: D=dict(ex.map(get,SY))
def weeks(d):
    d=d.set_index('t'); wk=d.index.to_period('W-SUN'); G=[g for _,g in d.groupby(wk)]; R=[]; rng=[]
    for g in G:
        full=len(g)>=160
        o=g.o.iloc[0]; sig=np.mean(rng[-8:]) if len(rng)>=8 else np.nan
        ks=[k for k in (12,36,60,84,108,132)] if full else [len(g)-1]
        for k in ks:
            if len(g)<=k: continue
            a,b=g.iloc[:k+1],g.iloc[k+1:]; p=a.c.iloc[-1]; hi,lo=a.h.max(),a.l.min()
            R.append(dict(w=g.index[0],k=k,full=full,o=o,p=p,sig=sig,x=(p-o)/o,uh=(hi-p)/p,dl=(p-lo)/p,first=a.l.values.argmin()<a.h.values.argmax(),
              up=(b.h.max()-p)/p if full else np.nan,dn=(p-b.l.min())/p if full else np.nan,green=g.c.iloc[-1]>o))
        if full: rng.append((g.h.max()-g.l.min())/o)
    return pd.DataFrame(R).dropna(subset=['sig'])
W={s:weeks(d) for s,d in D.items()}
def pin(y,q,t): return np.maximum(t*(y-q),(t-1)*(y-q))
res=[]; low=[]
for s,w in W.items():
    f=w[w.full]
    for k,g in f.groupby('k'):
        g=g.sort_values('w').reset_index(drop=True); X=np.c_[g.x/g.sig,g.uh/g.sig,g.dl/g.sig]
        for i in range(104,len(g)):
            h=g.iloc[:i]; r=g.iloc[i]; nn=np.argsort(((X[:i]-X[i])**2).sum(1))[:60]
            for side in ('up','dn'):
                y=r[side]
                for reach in (.8,.6,.4):
                    t=1-reach; q=dict(raw=h[side].quantile(t),vol=(h[side]/h.sig).quantile(t)*r.sig,similar=(h[side].iloc[nn]/h.sig.iloc[nn]).quantile(t)*r.sig)
                    res+= [(s,k,r.w,side,reach,m,y>=v,pin(y,v,t)/r.sig,v/r.sig) for m,v in q.items()]
            inn=(h.dn<=h.dl); y=float(r.dn<=r.dl); low.append((s,k,r.w,y,inn.mean(),inn.iloc[nn].mean()))
R=pd.DataFrame(res,columns='s k w side reach m hit loss q'.split()); L=pd.DataFrame(low,columns='s k w y base sim'.split())
print('weeks out of sample',R.w.nunique(),'coins',R.s.nunique(),'from',R.w.min().date())
print('\nHOW OFTEN THE TARGET WAS REACHED\n',(100*R.groupby(['m','side','reach']).hit.mean()).unstack().round(1))
print('\nworst vs best volatility third (80% target)'); 
sg=pd.concat([w.assign(s=s)[['s','k','w','sig']] for s,w in W.items()]); R2=R[R.reach==.8].merge(sg,on=['s','k','w']); R2['v']=R2.groupby('s').sig.transform(lambda z:pd.qcut(z,3,labels=['calm','mid','wild']))
print((100*R2.groupby(['m','v'],observed=True).hit.mean()).unstack().round(1))
P=R.groupby(['w','m']).loss.mean().unstack(); g=np.random.default_rng(0)
def ci(d): 
    d=d.values; b=[d[g.integers(0,len(d),len(d))].mean() for _ in range(2000)]; return np.percentile(b,[2.5,97.5]).round(2)
for a,b in (('raw','vol'),('vol','similar')): d=100*(P[a]-P[b])/P[a].mean(); print(f'accuracy gain {b} over {a}: {d.mean():+.2f}%',ci(d))
L['e0']=(L.y-L.base)**2; L['e1']=(L.y-L.sim)**2; q=L.groupby('w')[['e0','e1']].mean(); d=100*(q.e0-q.e1)/q.e0.mean(); print(f'\n"low already in": accuracy gain of similar weeks over day-of-week average {d.mean():+.1f}%',ci(d))
L['b']=pd.cut(L.sim,[0,.2,.4,.6,.8,1.01],include_lowest=True); print(L.groupby('b',observed=True).agg(said=('sim','mean'),was=('y','mean'),n=('y','size')).round(2))
print('\nTHIS WEEK')
for s in ('BTCUSDT','ETHUSDT','LINKUSDT'):
    w=W[s]; r=w.iloc[-1]; k=min((12,36,60,84,108,132),key=lambda z:abs(z-r.k)); h=w[w.full&(w.k==k)]; X=np.c_[h.x/h.sig,h.uh/h.sig,h.dl/h.sig]; c=np.array([r.x,r.uh,r.dl])/r.sig; nn=np.argsort(((X-c)**2).sum(1))[:60]; m=h.iloc[nn]
    print(s,'week',r.w.date(),'hour',r.k,'price',r.p,'low in %d%%'%(100*(m.dn<=m.dl).mean()),'high in %d%%'%(100*(m.up<=m.uh).mean()),'up 80/60/40:',[round(r.p*(1+(m.up/m.sig).quantile(1-z)*r.sig),4) for z in (.8,.6,.4)],'down:',[round(r.p*(1-(m.dn/m.sig).quantile(1-z)*r.sig),4) for z in (.8,.6,.4)])

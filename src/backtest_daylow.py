# Brighter Data's worked example as a rule, on daily events, hourly bars, using only earlier days.
# 8h checkpoint, similar low (distance open->low so far, in recent-range units, nearest 25%), outcome = low taken out.
import sys,io,numpy as np,pandas as pd
src=io.open(__file__.replace('daylow','reach'),encoding='utf-8').read().split('def weeks')[0].replace("SY=['BTCUSDT','ETHUSDT','BNBUSDT','XRPUSDT','ADAUSDT','LTCUSDT','LINKUSDT','SOLUSDT']","SY=['BTCUSDT','ETHUSDT','SOLUSDT','LINKUSDT']").replace("'2018-01-01'","'2021-01-01'")
exec(src); rows=[]
for s,d in D.items():
    d=d.copy(); d['day']=d.t.dt.floor('D'); G=[g for _,g in d.groupby('day') if len(g)==24]
    A=np.array([[g.o.values,g.h.values,g.l.values,g.c.values] for g in G]); o=A[:,0,0]; rg_=(A[:,1].max(1)-A[:,2].min(1))/o
    sig=pd.Series(rg_).rolling(14).mean().shift(1).values; day=np.array([g.day.iloc[0] for g in G])
    for flip in (0,1):   # 0: low taken out -> short.  1: mirror, high taken out -> long
        for cp in (4,8,12):
            p=A[:,3,cp-1]; lo=A[:,2,:cp].min(1); hi=A[:,1,:cp].max(1); fl=A[:,2,cp:].min(1); fh=A[:,1,cp:].max(1); cl=A[:,3,-1]
            if flip: near,far=(hi-o)/o/sig,(o-lo)/o/sig; taken=fh>hi; ext=(np.maximum(hi,fh)-o)/o/sig; room=(hi-p)/p/sig
            else: near,far=(o-lo)/o/sig,(hi-o)/o/sig; taken=fl<lo; ext=(o-np.minimum(lo,fl))/o/sig; room=(p-lo)/p/sig
            for i in range(300,len(G)):
                a=slice(max(14,i-730),i); w=np.abs(near[a]-near[i]); k=np.argsort(w)[:max(60,int(.25*len(w)))]
                T=taken[a][k]; pr=T.mean(); k2=np.argsort(np.abs(room[a]-room[i]))[:max(60,int(.25*len(w)))]; pr2=taken[a][k2].mean()
                e80=np.quantile(ext[a][k][T],.2) if T.sum()>15 else np.nan
                tgt=o[i]*(1+e80*sig[i]) if flip else o[i]*(1-e80*sig[i])
                stop=(hi[i]+.05*sig[i]*o[i]) if not flip else (lo[i]-.05*sig[i]*o[i]); sd=1 if flip else -1
                risk=sd*(p[i]-stop); 
                if not np.isfinite(tgt) or risk<=0: continue
                r=None; hit=False
                for h_ in range(cp,24):
                    H,L_=A[i,1,h_],A[i,2,h_]
                    if (L_<=stop if flip else H>=stop): r=-1.; break
                    if (H>=tgt if flip else L_<=tgt): r=sd*(tgt-p[i])/risk; hit=True; break
                if r is None: r=sd*(cl[i]-p[i])/risk
                reached=(max(hi[i],fh[i])>=tgt) if flip else (min(lo[i],fl[i])<=tgt)
                rows.append((s,day[i],flip,cp,pr,pr2,taken[i],reached,r-.0010*p[i]/risk,r,sd*(tgt-p[i])>0))
X=pd.DataFrame(rows,columns='s day flip cp said room taken reached net gross ok'.split()); X['b']=pd.cut(X.said,[0,.4,.5,.6,.7,.8,1])
print(len(X),'day-checks',X.day.min().date(),X.day.max().date())
print(X.groupby('b',observed=True).agg(n=('said','size'),said=('said','mean'),was=('taken','mean'),target80_given_taken=('reached',lambda z:z[X.loc[z.index,'taken']].mean()),target80_all=('reached','mean')).round(2))
for nm,q in (('similar low/high (theirs)','said'),('distance from price only','room')): print('Brier',nm,round(((X[q]-X.taken)**2).mean(),4))
rng=np.random.default_rng(0)
def ci(g,col='net'):
    m=g.groupby(g.day.dt.to_period('M'))[col].agg(['sum','size']).values; b=[m[rng.integers(0,len(m),len(m))].sum(0) for _ in range(1000)]; return np.percentile([v[0]/v[1] for v in b],[2.5,97.5]).round(3)
Y=X[X.ok]
print('\ntrade: enter at checkpoint, stop beyond the opposite extreme, 80% target, else day close')
for lo in (0,.5,.6,.7): g=Y[Y.said>=lo]; print(f'said>={lo}: n={len(g)} gross {g.gross.mean():+.3f}R net {g.net.mean():+.3f}R',ci(g),f'win {100*(g.net>0).mean():.0f}%')
Y=Y.assign(v=Y.said-Y.room); g=Y[Y.v>.1]; print(f'their number 10pts above what distance alone implies: n={len(g)} gross {g.gross.mean():+.3f} net {g.net.mean():+.3f}R',ci(g))

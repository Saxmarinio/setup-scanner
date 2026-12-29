import sys; from backtest_plan import Bench; import pandas as pd
B=Bench(sys.argv[1]); T=B.T; I=(T.place!='edge')&(T.how=='touch')&(T.phase=='new swing'); k=(T.tdssD>0)&(T.tehlD>0)
def say(n,X):
    r,b,f=(X[X.arm==a] for a in ('real','random','fake'))
    if len(r)<40: return print(n,len(r),'too few')
    M=r.groupby('m').R.agg(['sum','size']).values; q=sorted((lambda z:z[:,0].sum()/z[:,1].sum())(M[B.rng.integers(0,len(M),len(M))]) for _ in range(1000)); v=B.vs(r,b); w=B.vs(r,f)
    print(f"{n:30s} n={len(r):5d} coins {r.sym.nunique():3d} win {100*(r.R>0).mean():2.0f}% R {r.R.mean():+.3f} [{q[25]:+.3f},{q[975]:+.3f}] | vs random {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}] | vs fake {w[0]:+.3f} [{w[1]:+.3f},{w[2]:+.3f}] | "+' '.join(f"{y}:{g.mean():+.2f}" for y,g in r.groupby(r.date.dt.year).R))
print(T.date.min().date(),T.date.max().date()); say('fresh swing, no filter',B.run(I)); L=B.run(I&k); say('FROZEN RULE',L); say('  longs',L[L.side>0]); say('  shorts',L[L.side<0]); say('  0.5 only',L[L.place=='0.5']); say('  0.31 only',L[L.place=='0.31']); say('  stop at half distance',B.run(I&k,stop=.5)); say('  4H both under 20 as well',L[(T.dss4[L.index]<=20)&(T.ehl4[L.index]<=20)]); say('fresh swing, NOT turned',B.run(I&~k))
a = T.loc[L.index, "gap"]
for w, q in (("swing ended 0-5 days ago", a <= 5), ("6-15 days", (a > 5) & (a <= 15)), ("16-40 days", (a > 15) & (a <= 40)), ("over 40 days", a > 40)): say("  " + w, L[q])

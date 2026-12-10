import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
import sys, numpy as np, pandas as pd, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'kits', 'natc_robust_kit'))
import mic_stage1 as m1
t0=time.time()
P=os.path.join(os.environ.get('NATC_DATA', '.'), 'pairs') + '/'
E=pd.read_pickle(P+'edge_data_new.pkl'); N=pd.read_pickle(P+'node_data_new.pkl')
R=np.vstack([np.asarray(x,float).ravel() for x in N['in_silico_resp'].to_numpy()]); pos={int(n):k for k,n in enumerate(N['nucleus_id'].to_numpy())}
E=E[E['pre_nucleus_id'].isin(pos)&E['post_nucleus_id'].isin(pos)]
base=[c for c in m1.BASE if c in E.columns]
E=E.dropna(subset=['dend_len']+base); E=E[E['dend_len']>0].reset_index(drop=True)
i=np.array([pos[int(n)] for n in E['pre_nucleus_id']]); j=np.array([pos[int(n)] for n in E['post_nucleus_id']])
Rr=np.clip(R,0,None); Rn=m1.rule_predictors(Rr); print('predictors', time.time()-t0, flush=True)
pv=m1.pair_values(Rn,i,j,Rr); print('pair values', time.time()-t0, {k:v.shape for k,v in pv.items()}, flush=True)
np.savez('pv.npz', **pv, y=E['n_synapses'].to_numpy(float), pre=E['pre_nucleus_id'].to_numpy(), dend=E['dend_len'].to_numpy(float))
y=E['n_synapses'].to_numpy(float)
def rz(v):
    r=pd.Series(v).rank().to_numpy(); return (r-0.5)/len(r)
b=rz(pv['BCM']); h=rz(pv['HEBB']); c=rz(pv['COV'])
S=np.minimum((h*5).astype(int),4)*5+np.minimum((c*5).astype(int),4)   # 25 strata
D=np.minimum((b*10).astype(int),9)
df=pd.DataFrame(dict(S=S,D=D,y=y,pre=E['pre_nucleus_id'].to_numpy()))
# within-stratum BCM decile: recompute decile within each stratum
df['Ds']=df.groupby('S')['y'].transform(lambda s: 0)  # placeholder
bs=pd.Series(b); df['Ds']=bs.groupby(S).rank(pct=True).to_numpy(); df['Ds']=np.minimum((df['Ds']*10).astype(int),9)
def ratios(d):
    g=d.groupby(['S','Ds'])['y'].agg(['mean','count']).reset_index(); sm=d.groupby('S')['y'].mean(); g['ratio']=g['mean']/g['S'].map(sm)
    out=g.groupby('Ds').apply(lambda x: np.average(x['ratio'],weights=x['count'])); return out.reindex(range(10)).to_numpy()
r0=ratios(df); print('ratios', np.round(r0,3), flush=True)
rng=np.random.default_rng(1); pres=df['pre'].unique(); B=[]
grp={k:v.index.to_numpy() for k,v in df.groupby('pre')}
for bb in range(100):
    sel=rng.choice(pres,len(pres),replace=True); idx=np.concatenate([grp[p] for p in sel]); B.append(ratios(df.iloc[idx]))
    if bb%20==0: print('boot',bb,time.time()-t0,flush=True)
B=np.array(B); lo=np.nanpercentile(B,2.5,0); hi=np.nanpercentile(B,97.5,0)
cnt=df.groupby('Ds')['y'].agg(['count','mean']).reindex(range(10))
json.dump(dict(ratio=r0.tolist(),lo=lo.tolist(),hi=hi.tolist(),count=cnt['count'].tolist(),mean=cnt['mean'].tolist(),n_pairs=int(len(df)),n_pre=int(len(pres))),open('fig4a.json','w'))
print('done',time.time()-t0)

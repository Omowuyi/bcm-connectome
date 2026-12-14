"""ed_new_data.py -- the data of Extended Data Figs 8 and 9 (descriptive, post hoc; no new test).
The raw-count dependence of the paper (pairs matched on their Hebbian and covariance drives, 25 strata of quintile x quintile,
deciles of the BCM drive within each stratum, exactly as rawdep.py) computed within subsets of the held-out table defined by
where the two neurons are: the target's layer and visual area, the axon's layer and area, the co-travel length, and the target's
position in the volume (lateral thirds x layer).  Summary per subset: the matched ratio of synapses per pair in the top three BCM
deciles to the bottom three (as Extended Data Fig. 5a), averaged over strata with weights equal to the subset's pair counts, with
2.5th and 97.5th percentiles over 200 bootstrap resamples of presynaptic neurons (seed 20261211).  Also the connection
probability in an 8 x 8 x 8 grid of equal-count bins of the three rank-normal drives ('cube'). The grid was examined and is
not shown in the paper, because bins of the BCM drive taken over the whole table are confounded with the other two drives;
the matched analysis above bins the BCM drive within strata of the other two instead.
Reads the held-out pair table and the per-pair drive values used by the test (pv.npz, row order of the filtered table) and the
published node table (positions, layers, areas); writes ed_new.json."""
import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'); os.makedirs(OUT, exist_ok=True)

import sys, json, time, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'kits', 'natc_robust_kit')); import mic_stage1 as m1
t0 = time.time()
P = os.path.join(DATA, 'pairs') + os.sep
E = pd.read_pickle(P + 'edge_data_new.pkl'); Nr = pd.read_pickle(P + 'node_data_new.pkl')
pos = {int(n): k for k, n in enumerate(Nr['nucleus_id'].to_numpy())}
E = E[E['pre_nucleus_id'].isin(pos) & E['post_nucleus_id'].isin(pos)]
base = [c for c in m1.BASE if c in E.columns]
E = E.dropna(subset=['dend_len'] + base); E = E[E['dend_len'] > 0].reset_index(drop=True)
V = np.load(os.path.join(DATA, 'fig4', 'pv.npz'))
assert len(E) == len(V['y']) and (E['n_synapses'].to_numpy(float) == V['y']).all() and (E['pre_nucleus_id'].to_numpy() == V['pre']).all()
y = V['y']; pre = V['pre']; post = E['post_nucleus_id'].to_numpy(); dend = V['dend']
print('aligned', len(y), time.time() - t0, flush=True)
Nd = pd.read_csv(os.path.join(RESULTS, 'fig1_export', 'ding_nodes.csv')).set_index('nucleus_id')
miss_post = int((~pd.Index(post).isin(Nd.index)).sum()); miss_pre = int((~pd.Index(np.unique(pre)).isin(Nd.index)).sum())
print('node table coverage: posts missing', miss_post, 'pre cells missing', miss_pre, flush=True)
def col(ids, c): return Nd[c].reindex(ids).to_numpy()
t_layer, t_area = col(post, 'layer'), col(post, 'brain_area'); p_layer, p_area = col(pre, 'layer'), col(pre, 'brain_area')
tx, ty, tz = (col(post, c).astype(float) / 1000.0 for c in ('nucleus_x', 'nucleus_y', 'nucleus_z'))   # micrometres; y is depth

def rz(v): return stats.norm.ppf((stats.rankdata(v) - 0.5) / len(v))
rb, rc, rh = rz(V['BCM']), rz(V['COV']), rz(V['HEBB'])
qh = np.clip(np.searchsorted(np.percentile(rh, [20, 40, 60, 80]), rh, side='right'), 0, 4)
qc = np.clip(np.searchsorted(np.percentile(rc, [20, 40, 60, 80]), rc, side='right'), 0, 4)
S = qh * 5 + qc; D = np.zeros(len(y), int)
for s in range(25):
    m = S == s; r = stats.rankdata(rb[m]); D[m] = np.minimum(((r - 0.5) / m.sum() * 10).astype(int), 9)
grp = np.where(D <= 2, 0, np.where(D >= 7, 1, -1))          # bottom three, top three deciles
upre, pidx = np.unique(pre, return_inverse=True)

def top_bottom(mask, w):
    """matched ratio: per stratum mean y (top three deciles) / mean y (bottom three), weighted over strata by subset pair counts"""
    k = mask & (grp >= 0); idx = S[k] * 2 + grp[k]
    n = np.bincount(idx, weights=w[k], minlength=50).reshape(25, 2); s = np.bincount(idx, weights=(w * y)[k], minlength=50).reshape(25, 2)
    ok = (n[:, 0] > 0) & (n[:, 1] > 0) & (s[:, 0] > 0)
    r = (s[ok, 1] / n[ok, 1]) / (s[ok, 0] / n[ok, 0]); wt = n[ok].sum(1)
    return float((r * wt).sum() / wt.sum()) if wt.sum() > 0 else float('nan')

def summarise(mask, nb=200):
    w1 = np.ones(len(y)); pt = top_bottom(mask, w1); rng = np.random.default_rng(20261211); B = []
    for b in range(nb):
        mult = np.bincount(rng.integers(0, len(upre), len(upre)), minlength=len(upre)).astype(float); B.append(top_bottom(mask, mult[pidx]))
    B = np.array(B); B = B[np.isfinite(B)]
    return dict(ratio=pt, lo=float(np.percentile(B, 2.5)), hi=float(np.percentile(B, 97.5)), pairs=int(mask.sum()),
                connected=int((y[mask] > 0).sum()), synapses=int(y[mask].sum()), axons=int(len(np.unique(pre[mask]))), targets=int(len(np.unique(post[mask]))))

out = {'all': summarise(np.ones(len(y), bool))}; print('all', out['all'], time.time() - t0, flush=True)
sub = {}
for L in ('L2/3', 'L4', 'L5'): sub['target layer ' + L] = t_layer == L
for A in ('V1', 'RL', 'AL'): sub['target area ' + A] = t_area == A
for L in ('L2/3', 'L4', 'L5'): sub['axon layer ' + L] = p_layer == L
for A in ('V1', 'RL', 'AL'): sub['axon area ' + A] = p_area == A
qd = np.percentile(dend, [100 / 3, 200 / 3])
sub['co-travel lower third'] = dend <= qd[0]; sub['co-travel middle third'] = (dend > qd[0]) & (dend <= qd[1]); sub['co-travel upper third'] = dend > qd[1]
out['subsets'] = {}
for k, m in sub.items():
    out['subsets'][k] = summarise(m); print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in out['subsets'][k].items()}, round(time.time() - t0), flush=True)
out['codetravel_edges_um'] = (qd / 1000.0).tolist()
# volume map: lateral thirds of x and of z (equal-count among targets) x target layer
cx = np.percentile(tx[~np.isnan(tx)], [100 / 3, 200 / 3]); cz = np.percentile(tz[~np.isnan(tz)], [100 / 3, 200 / 3])
gx = np.searchsorted(cx, tx); gz = np.searchsorted(cz, tz); cells = []
for i in range(3):
    for j in range(3):
        for L in ('L2/3', 'L4', 'L5'):
            m = (gx == i) & (gz == j) & (t_layer == L)
            if m.sum() < 20000: continue
            r = summarise(m, nb=100); r.update(ix=i, iz=j, layer=L,
                     x=float(np.nanmedian(tx[m])), z=float(np.nanmedian(tz[m])), depth=float(np.nanmedian(ty[m]))); cells.append(r)
    print('volume column', i, round(time.time() - t0), flush=True)
out['volume'] = cells; out['volume_edges_um'] = dict(x=cx.tolist(), z=cz.tolist())
# somata for the 3D panels (targets and axons with their layer and area)
ut, ti = np.unique(post, return_index=True)
out['targets'] = dict(x=tx[ti].tolist(), y=ty[ti].tolist(), z=tz[ti].tolist(), layer=[str(v) for v in t_layer[ti]], area=[str(v) for v in t_area[ti]])
pp = np.unique(pre); out['axons'] = dict(x=(col(pp, 'nucleus_x').astype(float) / 1000).tolist(), y=(col(pp, 'nucleus_y').astype(float) / 1000).tolist(),
                                         z=(col(pp, 'nucleus_z').astype(float) / 1000).tolist(), layer=[str(v) for v in col(pp, 'layer')], area=[str(v) for v in col(pp, 'brain_area')])
# data cube: 8 x 8 x 8 equal-count bins of the three rank-normal drives; connection probability and synapses per pair
def q8(v): return np.clip(np.searchsorted(np.percentile(v, np.linspace(12.5, 87.5, 7)), v, side='right'), 0, 7)
bh, bc, bb = q8(rh), q8(rc), q8(rb); cid = (bh * 8 + bc) * 8 + bb
n = np.bincount(cid, minlength=512); conn = np.bincount(cid, weights=(y > 0).astype(float), minlength=512); syn = np.bincount(cid, weights=y, minlength=512)
out['cube'] = dict(n=n.tolist(), conn=conn.tolist(), syn=syn.tolist())
out['n_pairs'] = int(len(y)); out['n_axons'] = int(len(upre)); out['n_targets'] = int(len(ut)); out['missing'] = dict(posts=miss_post, pre_cells=miss_pre)
os.makedirs(os.path.join(RESULTS, 'ed89'), exist_ok=True); json.dump(out, open(os.path.join(RESULTS, 'ed89', 'ed_new.json'), 'w'))
print('done', round(time.time() - t0))

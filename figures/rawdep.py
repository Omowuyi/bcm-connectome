import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
"""rawdep.py -- raw-count and raw-geometry dependence on the BCM drive within strata matched on the Hebbian and covariance drives.
For each of 25 strata (quintile x quintile of the rank-normal Hebbian and covariance drives) and each within-stratum decile of the
rank-normal BCM drive: the ratio of the decile mean to the stratum mean, averaged over strata with pair-count weights, for five
quantities: synapses per pair (y), connection probability (y > 0), synapses per connected pair (y | y > 0), co-travel length
(dend, nm) and synapses per micrometre of co-travel (y / dend).  Intervals: 2.5th and 97.5th percentiles over 200 bootstrap
resamples of presynaptic neurons (an axon drawn with all its pairs).  Also: per-quintile decile curves (Fig. 4c,d) and the
raw binned means against the rank-normal BCM drive.  Reads pv.npz (the test's own pair values); writes rawdep.json."""
import numpy as np, json, time
from scipy import stats
t0 = time.time()
V = np.load(os.path.join(DATA, 'fig4', 'pv.npz')); y = V['y']; dend = V['dend']; pre = V['pre']
def rz(v): return stats.norm.ppf((stats.rankdata(v) - 0.5) / len(v))
rb, rc, rh = rz(V['BCM']), rz(V['COV']), rz(V['HEBB'])
qh = np.clip(np.searchsorted(np.percentile(rh, [20, 40, 60, 80]), rh, side='right'), 0, 4)
qc = np.clip(np.searchsorted(np.percentile(rc, [20, 40, 60, 80]), rc, side='right'), 0, 4)
S = qh * 5 + qc
# within-stratum decile of the BCM drive
D = np.zeros(len(y), int)
for s in range(25):
    m = S == s; r = stats.rankdata(rb[m]); D[m] = np.minimum(((r - 0.5) / m.sum() * 10).astype(int), 9)
cell = S * 10 + D
Q = {'y': y, 'conn': (y > 0).astype(float), 'ycond': np.where(y > 0, y, np.nan), 'dend': dend, 'perum': y / (dend / 1000.0)}
upre, pidx = np.unique(pre, return_inverse=True)
def ratios(w):
    """w: weight per pair (axon multiplicity). returns dict quantity -> 10 decile ratios (count-weighted over strata)"""
    out = {}
    cnt_cell = np.bincount(cell, weights=w, minlength=250); cnt_s = cnt_cell.reshape(25, 10).sum(1)
    for k, v in Q.items():
        ok = ~np.isnan(v); vv = np.where(ok, v, 0.0); ww = w * ok
        sum_cell = np.bincount(cell, weights=ww * vv, minlength=250); n_cell = np.bincount(cell, weights=ww, minlength=250)
        mean_cell = (sum_cell / np.maximum(n_cell, 1e-9)).reshape(25, 10); mean_s = (sum_cell.reshape(25, 10).sum(1) / np.maximum(n_cell.reshape(25, 10).sum(1), 1e-9))
        ratio = mean_cell / mean_s[:, None]; wcell = n_cell.reshape(25, 10)
        out[k] = (ratio * wcell).sum(0) / wcell.sum(0)
    return out
w1 = np.ones(len(y)); r0 = ratios(w1); print('point', time.time() - t0, flush=True)
rng = np.random.default_rng(20261210); B = {k: [] for k in Q}
for b in range(200):
    mult = np.bincount(rng.integers(0, len(upre), len(upre)), minlength=len(upre)).astype(float); w = mult[pidx]
    rb_ = ratios(w)
    for k in Q: B[k].append(rb_[k])
    if b % 50 == 0: print('boot', b, time.time() - t0, flush=True)
res = {k: {'ratio': r0[k].tolist(), 'lo': np.percentile(np.array(B[k]), 2.5, 0).tolist(), 'hi': np.percentile(np.array(B[k]), 97.5, 0).tolist()} for k in Q}
# per-quintile curves of y (Fig. 4c,d): ratio within each (quintile) group, deciles recomputed within the strata of that group
for name, q in [('byH', qh), ('byC', qc)]:
    curves = []
    for g in range(5):
        m = q == g; cnt_cell = np.bincount(cell[m], minlength=250); sum_cell = np.bincount(cell[m], weights=y[m], minlength=250)
        mean_cell = (sum_cell / np.maximum(cnt_cell, 1)).reshape(25, 10); n_s = cnt_cell.reshape(25, 10).sum(1); mean_s = sum_cell.reshape(25, 10).sum(1) / np.maximum(n_s, 1)
        wcell = cnt_cell.reshape(25, 10); ratio = mean_cell / np.where(mean_s[:, None] > 0, mean_s[:, None], np.nan)
        wr = np.where(np.isnan(ratio), 0, ratio * wcell); curves.append((wr.sum(0) / np.where(wcell.sum(0) > 0, (wcell * ~np.isnan(ratio)).sum(0), np.nan)).tolist())
    res[name] = curves
# raw binned means against the rank-normal BCM drive (20 bins) for y, dend, conn
edges = np.percentile(rb, np.linspace(0, 100, 21)); idx = np.clip(np.searchsorted(edges, rb, side='right') - 1, 0, 19)
res['bins'] = {'mid': (0.5 * (edges[:-1] + edges[1:])).tolist()}
for k in ['y', 'conn', 'dend']:
    v = Q[k]; res['bins'][k] = [float(v[idx == j].mean()) for j in range(20)]; res['bins'][k + '_se'] = [float(v[idx == j].std() / np.sqrt((idx == j).sum())) for j in range(20)]
res['n_pairs'] = int(len(y)); res['n_pre'] = int(len(upre)); res['n_boot'] = 200
json.dump(res, open(os.path.join(RESULTS, 'fig4', 'rawdep.json'), 'w'))
print('done', time.time() - t0, {k: np.round(res[k]['ratio'], 3).tolist() for k in Q})

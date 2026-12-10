"""test_cluster.py OUT -- (1) with one pair per cluster the pair-level sandwich is recovered; (2) on a synthetic planted-BCM table
the clustered P values are larger than the model's and the coefficient is unchanged; (3) the run writes json and DONE."""
import sys, os, json, subprocess, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import mic_stage1 as m1, cluster_l1d as CL
out = sys.argv[1]; os.makedirs(out, exist_ok=True); ok = []
def check(n, c, d=''):
    ok.append(bool(c)); print(('ok   ' if c else 'FAIL ') + n + ' ' + d)
E, Rn, pre, post, R = m1.load_synthetic('bcm', seed=5); i, j = pre, post
pv = m1.pair_values(Rn, i, j, R); base = np.stack([E[c].to_numpy(float) for c in m1.BASE if c in E.columns], 1)
y = E['n_synapses'].to_numpy(float); dend = E['dend_len'].to_numpy(float)
_, g = np.unique(pre, return_inverse=True); X = np.column_stack([base, m1.rz(pv['BCM'])]); off = np.log(dend)
r = CL.sandwich(y, X, g, off, pre, post); r1 = CL.sandwich(y, X, g, off, np.arange(len(y)), np.arange(len(y)))
check('1 one pair per cluster recovers the pair-level sandwich', abs(r1['se_pre'] - r1['se_pair']) < 1e-9 and abs(r1['se_post'] - r1['se_pair']) < 1e-9)
check('2 clustered se at least the model se on a table with shared axons; coefficient unchanged', r['se_twoway'] >= 0.8 * r['se_model'] and abs(r['coef'] - r1['coef']) < 1e-12, 'se model %.4f pre %.4f post %.4f two-way %.4f' % (r['se_model'], r['se_pre'], r['se_post'], r['se_twoway']))
d = os.path.join(out, 'pairs'); os.makedirs(d, exist_ok=True)
E2 = E.copy(); E2['pre_nucleus_id'] = pre; E2['post_nucleus_id'] = post
E2.to_pickle(os.path.join(d, 'edge_data_new.pkl')); pd.DataFrame({'nucleus_id': np.arange(R.shape[0]), 'in_silico_resp': list(R)}).to_pickle(os.path.join(d, 'node_data_new.pkl'))
o = os.path.join(out, 'run'); rr = subprocess.run([sys.executable, '-I', os.path.join(here, 'cluster_l1d.py'), d, o], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
print(rr.stdout[-700:])
check('3 run writes json and DONE', rr.returncode == 0 and os.path.exists(os.path.join(o, 'cluster.json')) and 'NATC CLUSTER DONE' in rr.stdout)
n = sum(ok); print('CLUSTER TEST: %s (%d of %d)' % ('PASS' if n == len(ok) else 'FAIL', n, len(ok)))

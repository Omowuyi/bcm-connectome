#!/usr/bin/env python3
"""test_robust.py OUT -- no network: the windowed threshold equals the session mean when the window is the whole session;
a synthetic table with planted BCM through every variant at 2 replicates: each variant reports, the real decision (a) is GO
under the full-window variants, json and the DONE line are written.  Last line 'ROBUST TEST: PASS (n of n)'."""
import sys, os, json, subprocess, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import mic_stage1 as m1, robust_l1d as RB
out = sys.argv[1]; os.makedirs(out, exist_ok=True); ok = []
def check(n, c, d=''):
    ok.append(bool(c)); print(('ok   ' if c else 'FAIL ') + n + ' ' + d)
E, Rn, pre, post, R = m1.load_synthetic('bcm', seed=5)
i, j = pre[:2000], post[:2000]
pv0 = m1.pair_values(Rn, i, j, R); pvw = RB.pair_values_window(Rn, i, j, R, R.shape[1] * 10)
check('1 window >= session (the expanding mean) gives a BCM drive correlated with the session-mean one',
      np.corrcoef(pv0['BCM'], pvw['BCM'])[0, 1] > 0.7, '%.3f' % np.corrcoef(pv0['BCM'], pvw['BCM'])[0, 1])
pvs = RB.pair_values_window(Rn, i, j, R, 20)
check('2 a short window gives a different BCM drive but the same HEBB and COV', np.allclose(pvs['HEBB'], pv0['HEBB']) and np.allclose(pvs['COV'], pv0['COV']) and not np.allclose(pvs['BCM'], pv0['BCM']))
d = os.path.join(out, 'pairs'); os.makedirs(d, exist_ok=True)
E2 = E.copy(); E2['pre_nucleus_id'] = pre; E2['post_nucleus_id'] = post; E2['post_cc_max'] = 0.5; E2['post_cc_abs'] = 0.3
E2.loc[E2.index[:len(E2) // 3], 'post_cc_max'] = 0.1
posts = sorted(set(post)); pd.DataFrame({'nucleus_id': posts, 'classification_system': ['excitatory_neuron' if k % 2 == 0 else 'inhibitory_neuron' for k in range(len(posts))], 'cell_type': '23P'}).to_csv(os.path.join(d, 'celltypes.csv'), index=False)
E2.to_pickle(os.path.join(d, 'edge_data_new.pkl')); pd.DataFrame({'nucleus_id': np.arange(R.shape[0]), 'in_silico_resp': list(R)}).to_pickle(os.path.join(d, 'node_data_new.pkl'))
o = os.path.join(out, 'run')
r = subprocess.run([sys.executable, os.path.join(here, 'robust_l1d.py'), d, o, '--procs', '2', '--reps', '2'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
log = open(os.path.join(o, 'robust.log')).read() if os.path.exists(os.path.join(o, 'robust.log')) else ''
print(r.stdout[-1200:])
check('3 runs to the end', r.returncode == 0, r.stdout[-300:])
check('4 every variant reports', all(('== %s:' % v) in log for v in RB.VARIANTS))
res = json.load(open(os.path.join(o, 'robust.json')))
cc = [x for x in res if x['variant'] == 'ccfilter'][0]; full = [x for x in res if x['variant'] == 'theta_w1000'][0]
check('5 the cc filter removes the low-cc pairs', cc['n_pairs'] < full['n_pairs'], '%d < %d' % (cc['n_pairs'], full['n_pairs']))
check('6 planted BCM: real (a) GO under theta_w1000 and sigcorr_only', full['real']['a'] and [x for x in res if x['variant'] == 'sigcorr_only'][0]['real']['a'])
exc = [x for x in res if x['variant'] == 'exc_only'][0]; exg = [x for x in res if x['variant'] == 'exc_only_cotravel'][0]
check('6b exc_only keeps about half the pairs and reports; the geometric variant reports on the same pairs', 0.3 < exc['n_pairs'] / full['n_pairs'] < 0.7 and exg['n_pairs'] == exc['n_pairs'], '%d %d %d' % (exc['n_pairs'], exg['n_pairs'], full['n_pairs']))
check('7 DONE line', log.strip().splitlines()[-1].split('] ', 1)[1].startswith('NATC ROBUST DONE'))
n = sum(ok); print('ROBUST TEST: %s (%d of %d)' % ('PASS' if n == len(ok) else 'FAIL', n, len(ok)))

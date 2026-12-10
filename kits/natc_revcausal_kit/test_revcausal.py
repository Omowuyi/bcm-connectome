"""test_revcausal.py OUT -- no network: (1) the invariance: per-cell rate scaling leaves COV and BCM drives unchanged; (2) the
imprint changes the targets' response shapes; (3) a synthetic table through the control at 2 cortices per strength runs to the
DONE line and writes json.  Last line 'REVCAUSAL TEST: PASS (n of n)'."""
import sys, os, json, subprocess, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import mic_stage1 as m1, revcausal_l1d as RC
out = sys.argv[1]; os.makedirs(out, exist_ok=True); ok = []
def check(n, c, d=''):
    ok.append(bool(c)); print(('ok   ' if c else 'FAIL ') + n + ' ' + d)
E, Rn, pre, post, R = m1.load_synthetic('bcm', seed=5); i, j = pre[:2000], post[:2000]
pv0 = m1.pair_values(Rn, i, j, R); f = np.exp(np.random.default_rng(1).normal(0, 0.5, R.shape[0])); Rs = R * f[:, None]
pv1 = m1.pair_values(m1.rule_predictors(Rs), i, j, Rs)
check('1 per-cell rate scaling leaves BCM and COV drives unchanged', np.allclose(pv0['BCM'], pv1['BCM']) and np.allclose(pv0['COV'], pv1['COV']), '%.1e' % np.abs(pv0['BCM'] - pv1['BCM']).max())
y = np.random.default_rng(2).poisson(0.3, len(i)).astype(float)
Rp, n = RC.imprint(R, Rn, i, j, y, 0.5, R.shape[0])
check('2 the imprint changes the targets with input and no other cell', n > 0 and not np.allclose(Rp[np.unique(j[y > 0])], R[np.unique(j[y > 0])]) and np.allclose(np.delete(Rp, np.unique(j[y > 0]), 0), np.delete(R, np.unique(j[y > 0]), 0)), '%d targets' % n)
pv2 = m1.pair_values(m1.rule_predictors(Rp), i, j, Rp)
check('3 the imprint moves the BCM drive', not np.allclose(pv2['BCM'], pv0['BCM']))
d = os.path.join(out, 'pairs'); os.makedirs(d, exist_ok=True)
E2 = E.copy(); E2['pre_nucleus_id'] = pre; E2['post_nucleus_id'] = post
E2.to_pickle(os.path.join(d, 'edge_data_new.pkl')); pd.DataFrame({'nucleus_id': np.arange(R.shape[0]), 'in_silico_resp': list(R)}).to_pickle(os.path.join(d, 'node_data_new.pkl'))
o = os.path.join(out, 'run')
r = subprocess.run([sys.executable, os.path.join(here, 'revcausal_l1d.py'), d, o, '--procs', '2', '--reps', '2'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
print(r.stdout[-1500:])
check('4 runs to the end', r.returncode == 0)
log = open(os.path.join(o, 'revcausal.log')).read() if os.path.exists(os.path.join(o, 'revcausal.log')) else ''
check('5 invariance line and both strengths reported', 'invariance:' in log and 'strength 0.25' in log and 'strength 0.5' in log)
check('6 DONE line and json', log.strip().splitlines()[-1].split('] ', 1)[1].startswith('NATC REVCAUSAL DONE') and os.path.exists(os.path.join(o, 'revcausal.json')))
n = sum(ok); print('REVCAUSAL TEST: %s (%d of %d)' % ('PASS' if n == len(ok) else 'FAIL', n, len(ok)))

#!/usr/bin/env python3
"""test_cotravel.py OUT -- no network.  1. ols_fe against numpy's full least squares with explicit group dummies (same
coefficients, same RSS); 2. a synthetic table (mic_stage1.load_synthetic) whose co-travel lengths are regenerated with a
planted BCM effect through the kit's own generator at drift 0.4: the real decision must be GO with a positive coefficient, and
the same lengths regenerated with NO rule must give NO GO at (a); 3. confirm_cotravel.py end to end at a tiny replicate count:
log, sim and real json, verdict line.  Last line 'COTRAVEL TEST: PASS (n of n)'."""
import sys, os, json, subprocess
import numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import mic_stage1 as m1, pilot_l1d as L, confirm_cotravel as CT
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
ok = []
def check(name, cond, detail=''):
    ok.append(bool(cond)); print(('ok   ' if cond else 'FAIL ') + name + ' ' + detail)
rng = np.random.default_rng(1)
# 1
n, ng, p = 500, 7, 3
g = rng.integers(0, ng, n); X = rng.standard_normal((n, p)); y = X @ np.array([0.5, -1.0, 2.0]) + rng.standard_normal(ng)[g] + 0.3 * rng.standard_normal(n)
b, se, rss, ll = CT.ols_fe(y, X, g)
D = np.column_stack([X, np.eye(ng)[g]]); bb, res, _, _ = np.linalg.lstsq(D, y, rcond=None)
check('1 ols_fe equals full least squares with group dummies', np.allclose(b, bb[:p], atol=1e-8) and abs(rss - float(res[0])) < 1e-6, '%s vs %s' % (b.round(4), bb[:p].round(4)))
# 2
E, Rn, pre, post, R = m1.load_synthetic('none', seed=3)
E = E[E['dend_len'] > 0].reset_index(drop=True); keep = (m1.load_synthetic('none', seed=3)[0]['dend_len'] > 0).to_numpy()
pre, post = pre[keep], post[keep]
pv = m1.pair_values(Rn, pre, post, R); base = np.stack([E[c].to_numpy(float) for c in m1.BASE], 1); dend = E['dend_len'].to_numpy(float)
w = L.World1b(pv, base, dend, pre, post, y_real=E['n_synapses'].to_numpy(float))
ct = CT.CoTravel(w, np.log(dend))
yb = ct.generate('BCM', 0.4, np.random.default_rng(11)); rb = ct.decide(yb, full=True)
yn = ct.generate('NONE', 0.4, np.random.default_rng(12)); rn = ct.decide(yn, full=True)
check('2 planted BCM lengths at drift 0.4: GO with a positive coefficient', rb['go_tight'] and rb['coef'] > 0, '%s coef %.3f p %.2g e %s f %s g %s' % (rb['go_tight'], rb['coef'], rb['p_a'], rb['e'], rb['f'], rb['g']))
check('2 no-rule lengths: (a) does not pass', not rn['a'], 'coef %.3f p %.2g' % (rn['coef'], rn['p_a']))
# 3
d = os.path.join(out, 'pairs'); os.makedirs(d, exist_ok=True)
E2 = E.copy(); E2['pre_nucleus_id'] = pre; E2['post_nucleus_id'] = post; E2['dend_len'] = np.exp(yb)
E2[['pre_nucleus_id', 'post_nucleus_id', 'n_synapses', 'synapse_size', 'dend_len'] + m1.BASE].to_pickle(os.path.join(d, 'edge_data_new.pkl'))
pd.DataFrame({'nucleus_id': np.arange(R.shape[0]), 'in_silico_resp': list(R)}).to_pickle(os.path.join(d, 'node_data_new.pkl'))
o = os.path.join(out, 'run')
r = subprocess.run([sys.executable, os.path.join(here, 'confirm_cotravel.py'), d, o, '--procs', '2', '--reps-scale', '0.01'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
log = open(os.path.join(o, 'cotravel.log')).read() if os.path.exists(os.path.join(o, 'cotravel.log')) else ''
print(r.stdout[-800:])
check('3 runs to the end', r.returncode == 0, r.stdout[-300:])
check('3 identifiability table, bar line, json files', 'identifiability of the co-travel test' in log and 'bar at drifts' in log and os.path.exists(os.path.join(o, 'cotravel_sim.json')) and os.path.exists(os.path.join(o, 'cotravel_real.json')))
check('3 last line is the NATC COTRAVEL verdict', log.strip().splitlines()[-1].split('] ', 1)[1].startswith('NATC COTRAVEL:'), log.strip().splitlines()[-1][-100:])
n = sum(ok); print('COTRAVEL TEST: %s (%d of %d)' % ('PASS' if n == len(ok) else 'FAIL', n, len(ok)))

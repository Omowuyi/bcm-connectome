#!/usr/bin/env python3
"""test_confirm.py OUT -- no network: a synthetic new-axon table with a planted BCM effect (mic_stage1.load_synthetic('bcm')),
written in natc_pairs_kit's schema with only two Ding et al. terms (no readout_similarity_cvt), through confirm_l1d.py at a
tiny replicate count.  Checks: the loader drops pairs with dend_len <= 0 and counts them; the covariate note is printed; the
identifiability table and bar lines appear; confirm_real.json and confirm_sim.json exist; the last line is a NATC CONFIRM verdict;
on a planted BCM table the real decision (a) is GO with a positive coefficient.  Last line 'CONFIRM TEST: PASS (n of n)'."""
import sys, os, json, subprocess
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mic_stage1 as m1
out = sys.argv[1]; os.makedirs(out, exist_ok=True); d = os.path.join(out, 'pairs'); os.makedirs(d, exist_ok=True)
E, Rn, pre, post, R = m1.load_synthetic('bcm', seed=7)
ok = []
def check(name, cond, detail=''):
    ok.append(bool(cond)); print(('ok   ' if cond else 'FAIL ') + name + ' ' + detail)
E2 = pd.DataFrame({'pre_nucleus_id': pre, 'post_nucleus_id': post, 'n_synapses': E['n_synapses'], 'synapse_size': E['synapse_size'], 'dend_len': E['dend_len'],
                   'axon_len': E['dend_len'], 'in_silico_sig_corr_cvt': E['in_silico_sig_corr_cvt'], 'readout_location_distance_cvt': E['readout_location_distance_cvt']})
E2.to_pickle(os.path.join(d, 'edge_data_new.pkl'))
pd.DataFrame({'nucleus_id': np.arange(R.shape[0]), 'in_silico_resp': list(R)}).to_pickle(os.path.join(d, 'node_data_new.pkl'))
o = os.path.join(out, 'run'); r = subprocess.run([sys.executable, '-I', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'confirm_l1d.py'), d, o, '--procs', '2', '--reps-scale', '0.01'],
                                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
log = open(os.path.join(o, 'confirm.log')).read() if os.path.exists(os.path.join(o, 'confirm.log')) else ''
print(r.stdout[-1500:])
n_use = int((E2['dend_len'] > 0).sum())
check('runs to the end', r.returncode == 0, r.stdout[-300:])
check('pairs with dend_len <= 0 are dropped and counted', ('%d of %d pairs usable' % (n_use, len(E2))) in log)
check('the covariate note is printed when readout_similarity_cvt is absent', 'readout_similarity_cvt is absent' in log)
check('identifiability table and bar lines', 'identifiability on this table' in log and 'bar at drifts' in log)
check('sim and real json written', os.path.exists(os.path.join(o, 'confirm_sim.json')) and os.path.exists(os.path.join(o, 'confirm_real.json')))
real = json.load(open(os.path.join(o, 'confirm_real.json')))['real']
check('planted BCM: real decision (a) GO with a positive coefficient', real['a'] and real['coef'] > 0, '%s %.3f' % (real['a'], real['coef']))
check('last line is the NATC CONFIRM verdict', log.strip().splitlines()[-1].split('] ', 1)[1].startswith('NATC CONFIRM:'), log.strip().splitlines()[-1][-120:])
n = sum(ok); print('CONFIRM TEST: %s (%d of %d)' % ('PASS' if n == len(ok) else 'FAIL', n, len(ok)))

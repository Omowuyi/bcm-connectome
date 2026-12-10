"""confirm_l1d.py PAIRS_DIR OUT_DIR [--procs P] [--reps-scale x]

Nature candidate C, the pre-registered confirmatory test on the NEW axons (natc_pairs_kit's edge_data_new.pkl and
node_data_new.pkl: the axon-proofread cells with a digital-twin response that are not among Ding et al.'s 148; the test has
never seen their counts).  The test is level 1d, unchanged: the same models, the same decision (a, b, d, e, f, g), the same
rank-normal hinge basis (QR), the same bar.  Two things are fixed here, before any result:
  1. The covariates are the Ding et al. terms the new table holds (in_silico_sig_corr_cvt, readout_location_distance_cvt, and
     readout_similarity_cvt when the node table carried the 512-d readout weights); pairs with any covariate missing or
     dend_len <= 0 are left out and counted.
  2. The identifiability check is repeated on THIS table (its own cells, pairs, covariates, base rates and dispersion; no
     resampling of axons: the real axon set is the cortex), 400 fresh cortices per rule at drifts 0.2 to 0.5 (seed 20261207),
     with level 1b's bar: BCM GO at least 90% and every other rule's one-sided 95% upper bound at most 5% at every drift.
     The real counts are tested LAST, once, and written to confirm_real.json; nothing about them is printed before the
     identifiability table.
Verdict, last line of OUT_DIR/confirm.log:
  "NATC CONFIRM: identifiability PASS; real counts GO"        the discovery is confirmed on held-out data
  "NATC CONFIRM: identifiability PASS; real counts NO GO"     it does not replicate
  "NATC CONFIRM: identifiability FAIL (...); real counts (sealed, not shown)"   the test does not separate the rules on this
     table; the real result is in confirm_real.json but does not count and is not printed."""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mic_stage1 as m1
import pilot_l1 as P1
import pilot_l1d as L

RULES = L.RULES
GRID = {0.1: 100, 0.15: 100, 0.2: 400, 0.25: 400, 0.3: 400, 0.4: 400, 0.5: 400, 1.0: 100}
BAR_DS = L.BAR_DS
SEED = 20261207
LOG = None


def say(m):
    line = '[%s] %s' % (time.strftime('%m-%d %H:%M:%S'), m)
    print(line, flush=True)
    if LOG:
        LOG.write(line + '\n'); LOG.flush()


def load_new(d):
    N = pd.read_pickle(os.path.join(d, 'node_data_new.pkl')); E = pd.read_pickle(os.path.join(d, 'edge_data_new.pkl'))
    base_cols = [c for c in m1.BASE if c in E.columns]
    need = ['pre_nucleus_id', 'post_nucleus_id', 'n_synapses', 'dend_len'] + base_cols
    n0 = len(E)
    E = E.dropna(subset=need); E = E[E['dend_len'] > 0]
    R = np.vstack([np.asarray(x, float).ravel() for x in N['in_silico_resp'].to_numpy()])
    pos = {int(n): k for k, n in enumerate(N['nucleus_id'].to_numpy())}
    E = E[E['pre_nucleus_id'].isin(pos) & E['post_nucleus_id'].isin(pos)].reset_index(drop=True)
    i = np.array([pos[int(n)] for n in E['pre_nucleus_id']]); j = np.array([pos[int(n)] for n in E['post_nucleus_id']])
    return E, m1.rule_predictors(R), i, j, np.clip(R, 0, None), base_cols, n0


W = {}


def task(args):
    rule, D, rep = args
    rng = np.random.default_rng([SEED, RULES.index(rule), int(round(D * 1e6)), rep])
    w = W['N']
    r = w.decide(w.generate(rule, D, rng))
    r.update({'rule': rule, 'D': D, 'rep': rep})
    return r


def main(argv):
    global LOG
    pairs_dir, out = argv[1], argv[2]
    os.makedirs(out, exist_ok=True)
    LOG = open(os.path.join(out, 'confirm.log'), 'a')
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    procs = int(opt('--procs', 32)); scale = float(opt('--reps-scale', 1.0))
    grid = {d: max(1, int(round(n * scale))) for d, n in GRID.items()}
    E, Rn, i, j, R, base_cols, n0 = load_new(pairs_dir)
    say('confirmatory test start (level 1d, unchanged; seed %d): table %s; %d of %d pairs usable (dend_len > 0, covariates present); '
        'covariates %s; %d cortices per rule at drifts %s; %d processes' % (SEED, pairs_dir, len(E), n0, base_cols, grid[0.2], sorted(grid), procs))
    if 'readout_similarity_cvt' not in base_cols:
        say('  NOTE: readout_similarity_cvt is absent (no 512-d readout weights in the node table); the test runs with the two other Ding et al. terms')
    pv = m1.pair_values(Rn, i, j, R)
    base = np.stack([E[c].to_numpy(float) for c in base_cols], 1)
    dend = E['dend_len'].to_numpy(float); pre = E['pre_nucleus_id'].to_numpy(); post = E['post_nucleus_id'].to_numpy()
    y_real = E['n_synapses'].to_numpy(float)
    w = L.World1b(pv, base, dend, pre, post, y_real=y_real)
    W['N'] = w
    say('the cortex: %d candidate pairs from %d presynaptic cells onto %d postsynaptic cells; %d synapses; base-model dispersion phi %.3f (s2 %.3f)'
        % (w.n, w.n_pre, len(np.unique(post)), int(y_real.sum()), w.phi, w.s2))
    corr = {a + '/' + b: float(np.corrcoef(w.F[a], w.F[b])[0, 1]) for a in RULES[:3] + ['COVHEBB'] for b in RULES[:3] + ['COVHEBB'] if a < b}
    say('  correlations of the standardised drives over the pairs: %s' % ', '.join('%s %.3f' % kv for kv in corr.items()))
    tasks = [(r, d, k) for d, n in grid.items() for r in RULES for k in range(n)]
    res = []; t0 = time.time()
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(procs) as pool:
            for n, r in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
                res.append(r)
                if (n + 1) % max(1, len(tasks) // 40) == 0:
                    say('  %d of %d simulated cortices tested (%.0f s)' % (n + 1, len(tasks), time.time() - t0))
    else:
        res = [task(t) for t in tasks]
    json.dump({'corr': corr, 'grid': grid, 'seed': SEED, 'base_cols': base_cols, 'results': res}, open(os.path.join(out, 'confirm_sim.json'), 'w'))
    tab = {}
    for d in grid:
        for r in RULES:
            sel = [x for x in res if x['rule'] == r and x['D'] == d]
            tab[(r, d)] = (len(sel), sum(x['go_tight'] for x in sel), float(np.mean([x['coef'] for x in sel])))
    say('identifiability on this table, level-1d test, GO k/n by the rule that made the cortex (others: 95%% upper bound; BCM: the share):')
    for d in sorted(grid):
        say('  drift %-5g ' % d + '  '.join('%s %d/%d (%.3f)' % (r, tab[(r, d)][1], tab[(r, d)][0],
                                                               L.cp_upper(tab[(r, d)][1], tab[(r, d)][0]) if r != 'BCM' else tab[(r, d)][1] / tab[(r, d)][0]) for r in RULES))
    others = [r for r in RULES if r != 'BCM']
    bar = {d: (tab[('BCM', d)][1] / tab[('BCM', d)][0] >= 0.90 and all(L.cp_upper(tab[(r, d)][1], tab[(r, d)][0]) <= 0.05 for r in others)) for d in BAR_DS}
    ident = all(bar.values())
    say('  bar at drifts %s: %s' % (BAR_DS, ', '.join('%g %s' % (d, 'met' if ok else 'NOT met') for d, ok in bar.items())))
    say('  mean BCM coefficient in BCM-made cortices by drift: %s' % ', '.join('%g: %.4f' % (d, tab[('BCM', d)][2]) for d in sorted(grid)))
    # the real counts, last and once
    real = w.decide(y_real, full=True)
    json.dump({'real': real, 'identifiability_pass': ident, 'bar': {str(k): v for k, v in bar.items()}}, open(os.path.join(out, 'confirm_real.json'), 'w'))
    if ident:
        say('the real counts of the new axons (%d pairs, %d presynaptic cells): (a) BCM %.4f p %.2g %s; (b) folds better %d %s; (d) beyond COV %.4f p %.2g %s; '
            '(e) beyond HEBB %.4f p %.2g %s; (f) beyond COV and HEBB %.4f p %.2g %s; (g) beyond COVHEBB %.4f p %.2g %s'
            % (w.n, w.n_pre, real['coef'], real['p_a'], real['a'], real['folds_better'], real['b'], real['coef_d'], real['p_d'], real['d'],
               real['coef_e'], real['p_e'], real['e'], real['coef_f'], real['p_f'], real['f'], real['coef_g'], real['p_g'], real['g']))
        say('NATC CONFIRM: identifiability PASS; real counts %s' % ('GO' if real['go_tight'] else 'NO GO'))
    else:
        say('NATC CONFIRM: identifiability FAIL (bar not met at %s); real counts (sealed in confirm_real.json, not shown, do not count)'
            % ', '.join('%g' % d for d, ok in bar.items() if not ok))


if __name__ == '__main__':
    main(sys.argv)

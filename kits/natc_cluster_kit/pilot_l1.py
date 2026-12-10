#!/usr/bin/env python3
"""pilot_l1.py DATA_DIR OUT_DIR [--reps N] [--procs P] [--npre-c K] [--ds d1,d2,...]   |   --synthetic OUT_DIR [same options]

Nature candidate C, identifiability pilot, level 1 (software only, open loop).  Written Dec 3, before any result.

QUESTION.  Candidate C would test the count signature of the BCM rule (candidate B's criteria (a), (b) and (d) on synapse
counts) on presynaptic cells B never saw.  Before that test is pre-registered: if cortex's wiring had been made by a different
local rule, would the test still say BCM?  And how much development does the BCM rule need before the test finds it at C's
sample size?  This is "the rules separate; the shortest separating period known", in drift units (level 1).  Converting the
drift to simulated seconds, and the closed-loop spiking version (wiring changing the responses), are level 2.

DATA.  Candidate B's public tables (MICrONS functional connectomics release v1, the files Ding et al. 2025 analysed, already used
by B): the digital-twin responses of every cell and, for 148 proofread presynaptic cells, every candidate pair (axon-dendrite
co-travel length dend_len > 0) with its synapse count and Ding et al.'s three terms.  mic_stage1.py is a byte copy of B's v3
test (md5 26348f2824b0835e10d8888f759c1fc1); its loading, rule predictors, Poisson fits and held-out folds are used unchanged.

GENERATOR (one simulated cortex per replicate).  Expected count of pair (i, j) with no rule: lambda0 = candidate B's model M0
fitted to the real counts (one intercept per presynaptic cell, Ding et al.'s three terms, log dend_len offset).  Each pair has
potential sites (Poisson, mean 2 lambda0), each with a weight w0 ~ U(0, 1); during development every site of the pair drifts
by the rule with soft bounds (dw = D F (1 - w) when F > 0, dw = D F w when F < 0, integrated exactly); a site survives if its
weight ends above 1/2.  With D = 0 that gives lambda0.  Counts: Poisson(lambda0 x 2 P(survive) x exp(s e - s^2/2)), e ~ N(0, 1)
per pair, s^2 = log(1 + phi), phi the real counts' overdispersion about M0 (so the simulated counts are as noisy as the real
ones).  D (the drift: learning rate x developmental time, in units of the drive's standard deviation) is swept.
Drives F (each divided by its standard deviation over the pairs; responses r scaled to unit mean as in B):
  BCM   <r_pre r_post (r_post - theta_post)>, theta_post = <r_post^2>        (B's BCM predictor; the rate limit of triplet STDP)
  COV   <(r_pre - <r_pre>)(r_post - <r_post>)>                               (covariance rule)
  HEBB  <R_pre R_post> on unscaled responses, minus its mean over the postsynaptic cell's candidate partners (Hebb with
        subtractive normalisation; without it every weight grows and the rule selects nothing)
  NONE  0 (wiring = M0: like-to-like by Ding et al.'s terms, no rule)

TEST (candidate C as described: B's count criteria, no size criteria).  On each simulated cortex, with B's code:
  (a) the BCM pair term against M0 + the postsynaptic mean of BCM: likelihood ratio p < 0.01 and coefficient > 0
  (b) held-out Poisson deviance better on at least 4 of 5 folds (folds by postsynaptic cell)
  (d) with COV (pair and postsynaptic mean) in the model, BCM still adds: likelihood ratio p < 0.01, coefficient > 0
  GO if (a), (b) and (d); (b) is skipped (counted as failed) when (a) fails, since GO is then impossible.

SIZES.  B: the 148 presynaptic cells as they are.  C: 749 presynaptic cells (the census: new axons with responses whose
synapses reach cells with responses), drawn with replacement from the 148 (fixed draw, seed 2026), each draw a cell of its own.
This approximates C's sample size, not C's cells; C's own pairs need co-travel lengths for the new axons, not yet computed.

BAR, fixed here before any result (proposed; yours to change before the run):
  at size C, the rules separate at drift D if the test says GO in at least 90% of BCM-made cortices and in at most 5% of the
  cortices made by each of COV, HEBB and NONE (50 replicates each, so at most 2 of 50); D* = the smallest grid D at which they
  separate, and at every larger grid D.  Level 1 passes if D* exists.
  Reported, not part of the bar: the same at size B; the drift the real counts imply if BCM made them (D_real: the D at which
  the mean BCM coefficient of BCM-made cortices at size B equals the real counts' coefficient), and whether D_real >= D*.
Last line of OUT_DIR/pilot1.log: "PILOT1: PASS (...)" or "PILOT1: FAIL (...)"."""
import json
import os
import sys
import time
import numpy as np
from scipy import stats
import mic_stage1 as m1

RULES = ['BCM', 'COV', 'HEBB', 'NONE']
B_COUNTS = {'coef': 0.10534070162534642, 'coef_d': 0.104572315275668}   # candidate B's Nov 30 run (v2), stage1_result.json:
# the BCM pair coefficient of M_rule and the beyond-COV coefficient, both unchanged in v3 (v3 changed only the reference model)
DS_DEFAULT = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
LOG = None


def say(m):
    line = '[%s] %s' % (time.strftime('%m-%d %H:%M:%S'), m)
    print(line, flush=True)
    if LOG:
        LOG.write(line + '\n')
        LOG.flush()


def mult(D, F):
    """2 P(survive): the factor development multiplies the no-rule expected count by (1 at D = 0, 0..2)"""
    x = D * F
    up = np.minimum(1.0, 0.5 * np.exp(np.minimum(x, 50.0)))
    dn = np.maximum(0.0, 1.0 - 0.5 * np.exp(np.minimum(-x, 50.0)))
    return 2.0 * np.where(x >= 0, up, dn)


class World:
    """everything fixed across replicates for one sample size"""

    def __init__(self, pv, base, dend, pre, post, y_real=None, lam0=None, s2=None, F=None):
        z = lambda v: (v - v.mean()) / (v.std() if v.std() > 0 else 1.0)
        self.Xb = np.stack([z(base[:, k]) for k in range(base.shape[1])], 1)
        self.off = np.log(dend)
        _, self.g = np.unique(pre, return_inverse=True)
        self.post = post
        _, pg = np.unique(post, return_inverse=True)
        pm = lambda v: (np.bincount(pg, v) / np.bincount(pg))[pg]
        self.n = len(dend)
        self.n_pre = int(self.g.max() + 1)
        self.Xref = np.column_stack([self.Xb, m1.rz(pm(pv['BCM']))])
        self.Xfull = np.column_stack([self.Xref, m1.rz(pv['BCM'])])
        self.Xc = np.column_stack([self.Xb, m1.rz(pm(pv['COV'])), m1.rz(pm(pv['BCM'])), m1.rz(pv['COV'])])
        self.Xcb = np.column_stack([self.Xc, m1.rz(pv['BCM'])])
        if lam0 is None:
            b0, _, _, a0 = m1.poisson_fe(y_real, self.Xb, self.g, self.off)
            lam0 = np.exp(self.Xb @ b0 + self.off + a0[self.g])
            phi = float(np.sum((y_real - lam0) ** 2 - y_real) / np.sum(lam0 ** 2))
            s2 = float(np.log1p(max(phi, 0.0)))
            h = pv['HEBB'] - pm(pv['HEBB'])
            F = {'BCM': pv['BCM'] / pv['BCM'].std(), 'COV': pv['COV'] / pv['COV'].std(), 'HEBB': h / h.std(),
                 'NONE': np.zeros(len(dend))}
            self.phi = phi
        self.lam0, self.s2, self.F = lam0, s2, F

    def generate(self, rule, D, rng):
        s = np.sqrt(self.s2)
        mu = self.lam0 * mult(D, self.F[rule]) * np.exp(s * rng.standard_normal(self.n) - self.s2 / 2)
        return rng.poisson(mu).astype(float)

    def decide(self, y):
        _, _, llr, _ = m1.poisson_fe(y, self.Xref, self.g, self.off)
        b, se, llf, _ = m1.poisson_fe(y, self.Xfull, self.g, self.off)
        pa = float(stats.chi2.sf(max(2 * (llf - llr), 0), 1))
        a_ok = bool(b[-1] > 0 and pa < 0.01)
        better = -1
        if a_ok:
            d0 = m1.heldout_dev(y, self.Xref, self.g, self.off, self.post)
            d1 = m1.heldout_dev(y, self.Xfull, self.g, self.off, self.post)
            better = int(sum(x1 < x0 for x1, x0 in zip(d1, d0)))
        _, _, llc, _ = m1.poisson_fe(y, self.Xc, self.g, self.off)
        bc, sec, llcb, _ = m1.poisson_fe(y, self.Xcb, self.g, self.off)
        pd = float(stats.chi2.sf(max(2 * (llcb - llc), 0), 1))
        d_ok = bool(bc[-1] > 0 and pd < 0.01)
        return {'coef': float(b[-1]), 'se': float(se[-1]), 'p_a': pa, 'a': a_ok, 'folds_better': better, 'b': better >= 4,
                'coef_d': float(bc[-1]), 'p_d': pd, 'd': d_ok, 'go': bool(a_ok and better >= 4 and d_ok), 'n_syn': int(y.sum())}


W = {}


def task(args):
    size, rule, D, rep = args
    rng = np.random.default_rng([20261203, ['B', 'C'].index(size), RULES.index(rule), int(round(D * 1e6)), rep])
    w = W[size]
    r = w.decide(w.generate(rule, D, rng))
    r.update({'size': size, 'rule': rule, 'D': D, 'rep': rep})
    return r


def load(argv):
    if argv[1] == '--synthetic':
        E, Rn, i, j, R = m1.load_synthetic('none')
        return E, Rn, i, j, R, argv[2]
    E, Rn, i, j, R = m1.load_real(argv[1])
    return E, Rn, i, j, R, argv[2]


def main(argv):
    global LOG
    E, Rn, i, j, R, out = load(argv)
    os.makedirs(out, exist_ok=True)
    LOG = open(os.path.join(out, 'pilot1.log'), 'a')
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    reps = int(opt('--reps', 50))
    procs = int(opt('--procs', 16))
    npre_c = int(opt('--npre-c', 749))
    ds = [float(x) for x in opt('--ds', ','.join(str(d) for d in DS_DEFAULT)).split(',')]
    say('pilot level 1 start: %s, %d replicates, drifts %s, %d processes, size C %d presynaptic cells'
        % ('synthetic data' if argv[1] == '--synthetic' else 'MICrONS v1 tables in ' + argv[1], reps, ds, procs, npre_c))
    keep = E['dend_len'].to_numpy() > 0                       # as mic_stage1.analyse
    E = E[keep]
    i, j = i[keep], j[keep]
    pv = m1.pair_values(Rn, i, j, R)
    base = np.stack([E[c].to_numpy(float) for c in m1.BASE], 1)
    dend = E['dend_len'].to_numpy(float)
    pre = E['pre_nucleus_id'].to_numpy()
    post = E['post_nucleus_id'].to_numpy()
    y_real = E['n_synapses'].to_numpy(float)
    del Rn, R
    wb = World(pv, base, dend, pre, post, y_real=y_real)
    real = wb.decide(y_real)
    say('size B: %d candidate pairs, %d presynaptic cells, %d synapses; overdispersion phi %.3f (s^2 %.3f); the real counts: '
        'BCM coefficient %.4f (p %.2g), folds better %d, beyond COV %.4f (p %.2g), decision %s'
        % (wb.n, wb.n_pre, int(y_real.sum()), wb.phi, wb.s2, real['coef'], real['p_a'], real['folds_better'], real['coef_d'],
           real['p_d'], 'GO' if real['go'] else 'NO GO'))
    if argv[1] != '--synthetic':
        rep_ok = abs(real['coef'] - B_COUNTS['coef']) < 1e-8 and abs(real['coef_d'] - B_COUNTS['coef_d']) < 1e-8
        say('  reproduction of candidate B on the same counts (Nov 30 run: BCM pair coefficient %.10f, beyond COV %.10f): %s; '
            'the likelihood ratio and folds above are against M0 + the postsynaptic mean (B v3), which B never ran on the real '
            'data (its Nov 30 run was v2, against M0)' % (B_COUNTS['coef'], B_COUNTS['coef_d'], 'EXACT' if rep_ok else
                                                       'DIFFERS (see the numbers above)'))
    corr = {a + '/' + b: float(np.corrcoef(wb.F[a], wb.F[b])[0, 1]) for a in ('BCM', 'COV', 'HEBB') for b in ('BCM', 'COV', 'HEBB') if a < b}
    say('  correlations of the standardised drives over the pairs: %s' % ', '.join('%s %.3f' % kv for kv in corr.items()))
    # size C: presynaptic cells drawn with replacement (fixed draw), every draw its own cell
    groups = [np.nonzero(wb.g == k)[0] for k in range(wb.n_pre)]
    draw = np.random.default_rng(2026).integers(0, wb.n_pre, npre_c)
    idx = np.concatenate([groups[k] for k in draw])
    newpre = np.concatenate([np.full(len(groups[k]), n) for n, k in enumerate(draw)])
    pvc = {k: v[idx] for k, v in pv.items()}
    wc = World(pvc, base[idx], dend[idx], newpre, post[idx], lam0=wb.lam0[idx], s2=wb.s2, F={k: v[idx] for k, v in wb.F.items()})
    say('size C: %d candidate pairs from %d presynaptic cells (drawn from the %d), expected %d synapses without a rule'
        % (wc.n, wc.n_pre, wb.n_pre, int(wc.lam0.sum())))
    W['B'], W['C'] = wb, wc
    tasks = [(s, r, d, k) for s in ('B', 'C') for r in RULES for d in ds for k in range(reps)]
    res = []
    t0 = time.time()
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(procs) as pool:
            for n, r in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
                res.append(r)
                if (n + 1) % max(1, len(tasks) // 20) == 0:
                    say('  %d of %d simulated cortices tested (%.0f s)' % (n + 1, len(tasks), time.time() - t0))
    else:
        for r in map(task, tasks):
            res.append(r)
    json.dump({'real': real, 'phi': wb.phi, 's2': wb.s2, 'corr': corr, 'n_pairs_B': wb.n, 'n_pairs_C': wc.n, 'ds': ds,
               'reps': reps, 'results': res}, open(os.path.join(out, 'pilot1.json'), 'w'))
    # summary
    rate = {}
    for s in ('B', 'C'):
        for r in RULES:
            for d in ds:
                sel = [x for x in res if x['size'] == s and x['rule'] == r and x['D'] == d]
                rate[(s, r, d)] = (sum(x['go'] for x in sel) / len(sel), float(np.mean([x['coef'] for x in sel])),
                                   sum(x['a'] for x in sel) / len(sel), sum(x['d'] for x in sel) / len(sel))
    for s in ('B', 'C'):
        say('size %s: share of simulated cortices the test calls GO (and mean BCM coefficient), by the rule that made them:' % s)
        say('  drift D    ' + '  '.join('%-18s' % r for r in RULES))
        for d in ds:
            say('  %-9g  ' % d + '  '.join('%-18s' % ('%.2f (%+.3f)' % (rate[(s, r, d)][0], rate[(s, r, d)][1])) for r in RULES))
    sep = [d for d in ds if rate[('C', 'BCM', d)][0] >= 0.90 and all(rate[('C', r, d)][0] <= 0.05 for r in ('COV', 'HEBB', 'NONE'))]
    dstar = None
    for d in ds:
        if all(x in sep for x in ds if x >= d):
            dstar = d
            break
    cb = [(d, rate[('B', 'BCM', d)][1]) for d in ds]
    d_real = None
    for (d1, c1), (d2, c2) in zip(cb, cb[1:]):
        if (c1 - real['coef']) * (c2 - real['coef']) <= 0 and c1 != c2:
            d_real = float(np.exp(np.log(d1) + (real['coef'] - c1) / (c2 - c1) * (np.log(d2) - np.log(d1))))
            break
    worst = {r: max(rate[('C', r, d)][0] for d in ds) for r in ('COV', 'HEBB', 'NONE')}
    say('separation at size C (BCM GO >= 0.90, each other rule <= 0.05): %s; D* %s; largest GO share made by another rule '
        'at size C over all drifts: %s; D_real (BCM coefficient of the real counts %.4f) %s%s'
        % (', '.join('%g' % d for d in sep) or 'at no drift', dstar, ', '.join('%s %.2f' % kv for kv in worst.items()), real['coef'],
           'not inside the grid' if d_real is None else '%.3g' % d_real,
           '' if (d_real is None or dstar is None) else ' (%s D*)' % ('at or above' if d_real >= dstar else 'BELOW')))
    say('PILOT1: %s (D* %s; synthetic data: %s)' % ('PASS' if dstar is not None else 'FAIL', dstar, argv[1] == '--synthetic'))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))

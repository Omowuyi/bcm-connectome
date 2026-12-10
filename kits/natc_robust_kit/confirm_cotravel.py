"""confirm_cotravel.py PAIRS_DIR OUT_DIR [--procs P] [--reps-scale x]

Nature candidate C, pre-registered test (ii): the signature in the GEOMETRY rather than the counts.  For every candidate pair
of the held-out table the response is the dendritic co-travel length (dend_len: the postsynaptic dendrite within 5 um of the
axon), modelled log-linearly: log(dend_len) = intercept of the presynaptic cell + the covariates + the drive terms, fitted by
least squares with the presynaptic intercepts profiled out (within-cell demeaning).  BCM predicts that, holding the Hebbian and
covariance drives fixed, an axon travels farther along the dendrites of cells above their sliding threshold.
The design matrices are level 1d's (World1b: the same rank-normal drives, hinge bases and models), the decision rules the
same six, (a) the BCM term positive with likelihood-ratio p < 0.01 against the model without it; (b) held-out squared error
lower in at least 4 of 5 folds split by postsynaptic cell; (d), (e), (f), (g) BCM beyond COV, HEBB, both, and the flexible
COVHEBB term (p < 0.01, positive).  Identifiability first, on this table: simulated lengths from the base fit (covariates and
intercepts only) times mult(D, F) with the table's own residual spread, 400 fresh cortices per rule at drifts 0.2 to 0.5
(seed 20261208), the same bar (BCM GO >= 90%; every other rule's 95% upper bound <= 5%); the real lengths last and once.
Last line of OUT_DIR/cotravel.log: "NATC COTRAVEL: identifiability PASS; real lengths GO|NO GO" or
"NATC COTRAVEL: identifiability FAIL (...); real lengths (sealed in cotravel_real.json, not shown, do not count)"."""
import json
import os
import sys
import time
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mic_stage1 as m1
import pilot_l1 as P1
import pilot_l1d as L
import confirm_l1d as C

RULES = L.RULES
GRID = {0.1: 100, 0.15: 100, 0.2: 400, 0.25: 400, 0.3: 400, 0.4: 400, 0.5: 400, 1.0: 100}
BAR_DS = L.BAR_DS
SEED = 20261208
LOG = None


def say(m):
    line = '[%s] %s' % (time.strftime('%m-%d %H:%M:%S'), m)
    print(line, flush=True)
    if LOG:
        LOG.write(line + '\n'); LOG.flush()


def demean(v, g, ng):
    s = np.bincount(g, v, ng); c = np.bincount(g, None, ng)
    return v - (s / c)[g]


def ols_fe(y, X, g):
    """least squares with one intercept per group g (profiled by demeaning); returns coef, se, rss, loglik (Gaussian)"""
    ng = int(g.max() + 1)
    yd = demean(y, g, ng); Xd = np.column_stack([demean(X[:, k], g, ng) for k in range(X.shape[1])])
    b, _, _, _ = np.linalg.lstsq(Xd, yd, rcond=None)
    r = yd - Xd @ b; rss = float(r @ r); n = len(y)
    dof = max(n - X.shape[1] - ng, 1); s2 = rss / dof
    try:
        cov = s2 * np.linalg.inv(Xd.T @ Xd); se = np.sqrt(np.maximum(np.diag(cov), 0))
    except np.linalg.LinAlgError:
        se = np.full(X.shape[1], np.nan)
    ll = -0.5 * n * (np.log(2 * np.pi * rss / n) + 1)
    return b, se, rss, ll


def heldout_sse(y, X, g, post, folds=5):
    """held-out squared error by folds split over postsynaptic cells (as the counts' held-out deviance); intercepts of a
    presynaptic cell absent from the training fold take the training mean"""
    _, pg = np.unique(post, return_inverse=True)
    rng = np.random.default_rng(5)
    f_of_post = rng.integers(0, folds, pg.max() + 1); f = f_of_post[pg]
    out = []
    for k in range(folds):
        tr, te = f != k, f == k
        if te.sum() == 0 or tr.sum() == 0:
            out.append(0.0); continue
        gtr = g[tr]; ng = int(g.max() + 1)
        b, _, _, _ = ols_fe(y[tr], X[tr], gtr)
        resid = y[tr] - X[tr] @ b
        a = np.bincount(gtr, resid, ng) / np.maximum(np.bincount(gtr, None, ng), 1)
        a[np.bincount(gtr, None, ng) == 0] = float(np.mean(resid))
        pred = X[te] @ b + a[g[te]]
        out.append(float(np.sum((y[te] - pred) ** 2)))
    return out


class CoTravel:
    def __init__(self, w, y):
        """w: a World1b built on the table (its design matrices); y: log co-travel length"""
        self.w = w; self.n = w.n; self.g = w.g; self.post = w.post
        b0, _, rss0, _ = ols_fe(y, w.Xb, w.g)
        ng = int(w.g.max() + 1)
        resid = y - w.Xb @ b0
        a0 = np.bincount(w.g, resid, ng) / np.bincount(w.g, None, ng)
        self.mu0 = w.Xb @ b0 + a0[w.g]
        self.sd = float(np.std(y - self.mu0))
        self.F = w.F

    def generate(self, rule, D, rng):
        return self.mu0 + np.log(np.maximum(P1.mult(D, self.F[rule]), 1e-3)) + self.sd * rng.standard_normal(self.n)

    def beyond(self, y, X0, X1):
        _, _, _, l0 = ols_fe(y, X0, self.g)
        b, _, _, l1 = ols_fe(y, X1, self.g)
        p = float(stats.chi2.sf(max(2 * (l1 - l0), 0), 1))
        return float(b[-1]), p, bool(b[-1] > 0 and p < 0.01)

    def decide(self, y, full=False):
        w = self.w
        r = {}
        r['coef'], r['p_a'], r['a'] = self.beyond(y, w.Xref, w.Xfull)
        r['folds_better'] = -1
        if r['a'] or full:
            s0 = heldout_sse(y, w.Xref, self.g, self.post); s1 = heldout_sse(y, w.Xfull, self.g, self.post)
            r['folds_better'] = int(sum(x1 < x0 for x1, x0 in zip(s1, s0)))
        r['b'] = r['folds_better'] >= 4
        r['coef_d'], r['p_d'], r['d'] = self.beyond(y, w.Xc, w.Xcb)
        r['go'] = bool(r['a'] and r['b'] and r['d'])
        if r['go'] or full:
            r['coef_e'], r['p_e'], r['e'] = self.beyond(y, w.Xhf, w.Xhfb)
            r['coef_f'], r['p_f'], r['f'] = self.beyond(y, w.Xchf, w.Xchfb)
            r['coef_g'], r['p_g'], r['g'] = self.beyond(y, w.Xgf, w.Xgfb)
        else:
            for k in ('coef_e', 'p_e', 'coef_f', 'p_f', 'coef_g', 'p_g'):
                r[k] = None
            r['e'] = r['f'] = r['g'] = False
        r['go_tight'] = bool(r['go'] and r['e'] and r['f'] and r['g'])
        return r


W = {}


def task(args):
    rule, D, rep = args
    rng = np.random.default_rng([SEED, RULES.index(rule), int(round(D * 1e6)), rep])
    ct = W['CT']
    r = ct.decide(ct.generate(rule, D, rng)); r.update({'rule': rule, 'D': D, 'rep': rep})
    return r


def main(argv):
    global LOG
    pairs_dir, out = argv[1], argv[2]
    os.makedirs(out, exist_ok=True)
    LOG = open(os.path.join(out, 'cotravel.log'), 'a')
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    procs = int(opt('--procs', 32)); scale = float(opt('--reps-scale', 1.0))
    grid = {d: max(1, int(round(n * scale))) for d, n in GRID.items()}
    E, Rn, i, j, R, base_cols, n0 = C.load_new(pairs_dir)
    say('co-travel test start (test ii; seed %d): table %s; %d of %d pairs usable; covariates %s; %d cortices per rule at drifts %s; %d processes'
        % (SEED, pairs_dir, len(E), n0, base_cols, grid[0.2], sorted(grid), procs))
    pv = m1.pair_values(Rn, i, j, R)
    base = np.stack([E[c].to_numpy(float) for c in base_cols], 1)
    dend = E['dend_len'].to_numpy(float); pre = E['pre_nucleus_id'].to_numpy(); post = E['post_nucleus_id'].to_numpy()
    y_cnt = E['n_synapses'].to_numpy(float)
    w = L.World1b(pv, base, dend, pre, post, y_real=y_cnt)        # the design matrices (y_cnt only sets the count generator, unused here)
    y_real = np.log(dend)
    ct = CoTravel(w, y_real); W['CT'] = ct
    say('the table: %d pairs from %d presynaptic cells; log co-travel length mean %.3f, residual spread after the base fit %.3f'
        % (w.n, w.n_pre, float(y_real.mean()), ct.sd))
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
    json.dump({'grid': grid, 'seed': SEED, 'base_cols': base_cols, 'results': res}, open(os.path.join(out, 'cotravel_sim.json'), 'w'))
    tab = {(r, d): [x for x in res if x['rule'] == r and x['D'] == d] for d in grid for r in RULES}
    say('identifiability of the co-travel test on this table, GO k/n by the rule that made the cortex (others: 95%% upper bound; BCM: the share):')
    for d in sorted(grid):
        say('  drift %-5g ' % d + '  '.join('%s %d/%d (%.3f)' % (r, sum(x['go_tight'] for x in tab[(r, d)]), len(tab[(r, d)]),
                                                               L.cp_upper(sum(x['go_tight'] for x in tab[(r, d)]), len(tab[(r, d)])) if r != 'BCM'
                                                               else sum(x['go_tight'] for x in tab[(r, d)]) / len(tab[(r, d)])) for r in RULES))
    others = [r for r in RULES if r != 'BCM']
    bar = {d: (sum(x['go_tight'] for x in tab[('BCM', d)]) / len(tab[('BCM', d)]) >= 0.90 and
               all(L.cp_upper(sum(x['go_tight'] for x in tab[(r, d)]), len(tab[(r, d)])) <= 0.05 for r in others)) for d in BAR_DS}
    ident = all(bar.values())
    say('  bar at drifts %s: %s' % (BAR_DS, ', '.join('%g %s' % (d, 'met' if ok else 'NOT met') for d, ok in bar.items())))
    real = ct.decide(y_real, full=True)
    json.dump({'real': real, 'identifiability_pass': ident, 'bar': {str(k): v for k, v in bar.items()}}, open(os.path.join(out, 'cotravel_real.json'), 'w'))
    if ident:
        say('the real co-travel lengths (%d pairs, %d presynaptic cells): (a) BCM %.4f p %.2g %s; (b) folds better %d %s; (d) beyond COV %.4f p %.2g %s; '
            '(e) beyond HEBB %.4f p %.2g %s; (f) beyond both %.4f p %.2g %s; (g) beyond COVHEBB %.4f p %.2g %s'
            % (w.n, w.n_pre, real['coef'], real['p_a'], real['a'], real['folds_better'], real['b'], real['coef_d'], real['p_d'], real['d'],
               real['coef_e'], real['p_e'], real['e'], real['coef_f'], real['p_f'], real['f'], real['coef_g'], real['p_g'], real['g']))
        say('NATC COTRAVEL: identifiability PASS; real lengths %s' % ('GO' if real['go_tight'] else 'NO GO'))
    else:
        say('NATC COTRAVEL: identifiability FAIL (bar not met at %s); real lengths (sealed in cotravel_real.json, not shown, do not count)'
            % ', '.join('%g' % d for d, ok in bar.items() if not ok))


if __name__ == '__main__':
    main(sys.argv)

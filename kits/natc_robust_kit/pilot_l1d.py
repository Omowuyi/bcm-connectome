"""pilot_l1d.py DATA_DIR OUT_DIR [--procs P] [--reps-scale x]   |   --synthetic OUT_DIR [same options]

Nature candidate C, identifiability pilot, level 1d (software only).  Written Dec 5 after level 1c's result and the level-1d
diagnosis (natc_diag1d, run_1205_170121), before any 1d result.

WHY.  Level 1c failed at drift 0.25 only: COV 13/400 and COVHEBB 13/400 false GO (95% upper bound 0.051 > 0.05).  The diagnosis
on the same cortices showed why: under level 1c's flexible terms (hinges of the raw drives at their 5/25/50/75/95% quantiles)
the BCM-beyond coefficient in COV-made cortices averages +0.004 (4 standard errors above 0) at drifts 0.2 and 0.25; a correct
null gives 0.  The drives are products of rates with heavy tails, and the generator's multiplier is nonlinear in the tails,
outside those knots.  With hinges of the RANK-NORMAL drives rz(F) at knots 1/2/5/10/25/50/75/90/95/98/99% (the test's own
transform, used for every other predictor; a monotone function of F is a monotone function of rz(F)) the mean is 0.000 +- 0.001
at both drifts and the BCM-made cortices keep 100% GO.  Level 1d is level 1c with that one change, in (e), (f) and (g):
  hinge(F)  ->  hinge(rz(F), knots 1..99%)   for the HEBB, COV and COVHEBB drives.
Everything else is level 1c's: generator, sizes, rules, drifts, the decision (a, b, d, e, f, g), the bar.  New random streams
(seed 20261206): no cortex repeats level 1b's or 1c's; the bar is judged on fresh cortices only.

BAR (level 1b's, unchanged, fixed before any result): with the level-1d test at size C, at every drift from 0.2 to 0.5,
  BCM-made cortices GO at least 90%, and for each other rule the one-sided 95% (Clopper-Pearson)
  upper bound of the GO share at most 5% (with 400 cortices: at most 12 GO).  PILOT1D PASS if that holds at all five drifts.
  Reported beside it, not part of the bar: level 1c's test on the same fresh cortices; D*; the real counts under 1d.
Last line of OUT_DIR/pilot1d.log: "PILOT1D: PASS (...)" or "PILOT1D: FAIL (...)"."""
import json
import os
import sys
import time
import numpy as np
from scipy import stats
import mic_stage1 as m1
import pilot_l1 as P1

RULES = ['BCM', 'COV', 'HEBB', 'NONE', 'COVHEBB']
GRID_C = {0.05: 100, 0.1: 400, 0.15: 400, 0.2: 400, 0.25: 400, 0.3: 400, 0.4: 400, 0.5: 400, 1.0: 100, 2.0: 100}
GRID_B = {0.1: 100, 0.15: 100, 0.2: 100, 0.25: 100, 0.3: 100, 0.4: 100, 0.5: 100}
BAR_DS = [0.2, 0.25, 0.3, 0.4, 0.5]
SEED = 20261206                                   # level 1d: fresh cortices
LOG = None


def say(m):
    line = '[%s] %s' % (time.strftime('%m-%d %H:%M:%S'), m)
    print(line, flush=True)
    if LOG:
        LOG.write(line + '\n')
        LOG.flush()


QR = (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99)      # level 1d: knots of the rank-normal drives
def hinge(x, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    """x and max(x - k, 0) at its quantiles qs, each column standardised"""
    ks = np.quantile(x, qs)
    M = np.column_stack([x] + [np.maximum(x - k, 0) for k in ks])
    sd = M.std(0)
    return (M - M.mean(0)) / np.where(sd > 0, sd, 1.0)


def cp_upper(k, n, conf=0.95):
    """one-sided Clopper-Pearson upper bound of a binomial share"""
    return 1.0 if k >= n else float(stats.beta.ppf(conf, k + 1, n - k))


class World1b(P1.World):
    """pilot_l1.World with the tighter test's models, the COVHEBB drive and the (g) model; level 1d: rank-normal hinges"""

    def __init__(self, pv, base, dend, pre, post, **kw):
        if kw.get('F') is None:
            P1.World.__init__(self, pv, base, dend, pre, post, **kw)
            ch = self.F['COV'] + self.F['HEBB']
            self.F['COVHEBB'] = ch / ch.std()
        else:
            P1.World.__init__(self, pv, base, dend, pre, post, **kw)
        _, pg = np.unique(post, return_inverse=True)
        pm = lambda v: (np.bincount(pg, v) / np.bincount(pg))[pg]
        rz = m1.rz
        bpm = rz(pm(pv['BCM'])); bt = rz(pv['BCM'])
        # linear (reported): rank-normal pair and postsynaptic-mean terms
        self.Xh = np.column_stack([self.Xb, rz(pm(pv['HEBB'])), bpm, rz(pv['HEBB'])])
        self.Xhb = np.column_stack([self.Xh, bt])
        self.Xch = np.column_stack([self.Xb, rz(pm(pv['COV'])), rz(pm(pv['HEBB'])), bpm, rz(pv['COV']), rz(pv['HEBB'])])
        self.Xchb = np.column_stack([self.Xch, bt])
        # flexible (the tighter test): the alternative rules' own drives, linear plus hinges
        # level 1d: the flexible terms are hinges of the rank-normal drives at the tail-reaching knots QR (diag1d: basis R)
        hr = lambda f: hinge(rz(self.F[f]), QR)
        self.Xhf = np.column_stack([self.Xb, bpm, hr('HEBB')])
        self.Xhfb = np.column_stack([self.Xhf, bt])
        self.Xchf = np.column_stack([self.Xb, bpm, hr('HEBB'), hr('COV'), rz(pm(pv['COV']))])
        self.Xchfb = np.column_stack([self.Xchf, bt])
        self.Xgf = np.column_stack([self.Xchf, hr('COVHEBB')])
        self.Xgfb = np.column_stack([self.Xgf, bt])
        # level 1c's own models (raw-drive hinges), reported beside the bar
        self.Xhf_1c = np.column_stack([self.Xb, bpm, hinge(self.F['HEBB'])]); self.Xhfb_1c = np.column_stack([self.Xhf_1c, bt])
        self.Xchf_1c = np.column_stack([self.Xb, bpm, hinge(self.F['HEBB']), hinge(self.F['COV']), rz(pm(pv['COV']))]); self.Xchfb_1c = np.column_stack([self.Xchf_1c, bt])
        self.Xgf_1c = np.column_stack([self.Xchf_1c, hinge(self.F['COVHEBB'])]); self.Xgfb_1c = np.column_stack([self.Xgf_1c, bt])

    def beyond(self, y, X0, X1):
        _, _, l0, _ = m1.poisson_fe(y, X0, self.g, self.off)
        b, _, l1, _ = m1.poisson_fe(y, X1, self.g, self.off)
        p = float(stats.chi2.sf(max(2 * (l1 - l0), 0), 1))
        return float(b[-1]), p, bool(b[-1] > 0 and p < 0.01)

    def decide(self, y, full=False):
        """level 1's decision (a, b, d) unchanged, then (e) and (f); (e) and (f) are computed only where (a, b, d) say GO, unless
        full (the real counts), since the tighter GO needs (a, b, d) first"""
        r = P1.World.decide(self, y)
        if r['go'] or full:
            r['coef_e'], r['p_e'], r['e'] = self.beyond(y, self.Xhf, self.Xhfb)
            r['coef_f'], r['p_f'], r['f'] = self.beyond(y, self.Xchf, self.Xchfb)
            r['coef_e_lin'], r['p_e_lin'], r['e_lin'] = self.beyond(y, self.Xh, self.Xhb)
            r['coef_f_lin'], r['p_f_lin'], r['f_lin'] = self.beyond(y, self.Xch, self.Xchb)
        else:
            for k in ('coef_e', 'p_e', 'coef_f', 'p_f', 'coef_e_lin', 'p_e_lin', 'coef_f_lin', 'p_f_lin'):
                r[k] = None
            r['e'] = r['f'] = r['e_lin'] = r['f_lin'] = False
        r['go_tight_1b'] = bool(r['go'] and r['e'] and r['f'])
        if r['go'] or full:
            r['coef_g'], r['p_g'], r['g'] = self.beyond(y, self.Xgf, self.Xgfb)
            r['e_1c'] = self.beyond(y, self.Xhf_1c, self.Xhfb_1c)[2]; r['f_1c'] = self.beyond(y, self.Xchf_1c, self.Xchfb_1c)[2]
            r['coef_g_1c'], r['p_g_1c'], r['g_1c'] = self.beyond(y, self.Xgf_1c, self.Xgfb_1c)
        else:
            r['coef_g'], r['p_g'], r['g'] = None, None, False; r['e_1c'] = r['f_1c'] = r['g_1c'] = False; r['coef_g_1c'] = r['p_g_1c'] = None
        r['go_tight'] = bool(r['go_tight_1b'] and r['g'])          # level 1d's test: (a, b, d, e, f) and (g), 1d's flexible terms
        r['go_1c'] = bool(r['go'] and r['e_1c'] and r['f_1c'] and r['g_1c'])   # level 1c's test on the same cortex (reported)
        r['go_lin'] = bool(r['go'] and r['e_lin'] and r['f_lin'])
        return r


W = {}


def task(args):
    size, rule, D, rep = args
    rng = np.random.default_rng([SEED, ['B', 'C'].index(size), RULES.index(rule), int(round(D * 1e6)), rep])
    w = W[size]
    r = w.decide(w.generate(rule, D, rng))
    r.update({'size': size, 'rule': rule, 'D': D, 'rep': rep})
    return r


def main(argv):
    global LOG
    E, Rn, i, j, R, out = P1.load(argv)
    os.makedirs(out, exist_ok=True)
    LOG = open(os.path.join(out, 'pilot1d.log'), 'a')
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    procs = int(opt('--procs', 32))
    scale = float(opt('--reps-scale', 1.0))
    gc = {d: max(1, int(round(n * scale))) for d, n in GRID_C.items()}
    gb = {d: max(1, int(round(n * scale))) for d, n in GRID_B.items()}
    synth = argv[1] == '--synthetic'
    say('pilot level 1d start (level 1c with rank-normal hinges, knots 1..99%%; seed 20261206): %s; size C %s cortices per rule and drift; size B (BCM) %s; %d processes'
        % ('synthetic data' if synth else 'MICrONS v1 tables in ' + argv[1], gc, gb, procs))
    keep = E['dend_len'].to_numpy() > 0
    E = E[keep]
    i, j = i[keep], j[keep]
    pv = m1.pair_values(Rn, i, j, R)
    base = np.stack([E[c].to_numpy(float) for c in m1.BASE], 1)
    dend = E['dend_len'].to_numpy(float)
    pre = E['pre_nucleus_id'].to_numpy()
    post = E['post_nucleus_id'].to_numpy()
    y_real = E['n_synapses'].to_numpy(float)
    del Rn, R
    wb = World1b(pv, base, dend, pre, post, y_real=y_real)
    real = wb.decide(y_real, full=True)
    say('the real counts (size B, %d pairs, %d presynaptic cells): (a) BCM %.4f p %.2g %s; (b) folds better %d %s; (d) beyond COV '
        '%.4f p %.2g %s; (e) beyond HEBB %.4f p %.2g %s; (f) beyond COV and HEBB %.4f p %.2g %s (flexible); linear versions: (e) %.4f p %.2g, (f) %.4f p %.2g; test as described: %s; '
        'level-1d test (tighter test and g, rank-normal hinges): %s; with linear terms: %s'
        % (wb.n, wb.n_pre, real['coef'], real['p_a'], real['a'], real['folds_better'], real['b'], real['coef_d'], real['p_d'], real['d'],
           real['coef_e'], real['p_e'], real['e'], real['coef_f'], real['p_f'], real['f'], real['coef_e_lin'], real['p_e_lin'],
           real['coef_f_lin'], real['p_f_lin'], 'GO' if real['go'] else 'NO GO', 'GO' if real['go_tight'] else 'NO GO',
           'GO' if real['go_lin'] else 'NO GO'))
    if not synth:
        rep_ok = abs(real['coef'] - P1.B_COUNTS['coef']) < 1e-8 and abs(real['coef_d'] - P1.B_COUNTS['coef_d']) < 1e-8
        say('  reproduction of candidate B (Nov 30) and level 1 on the same counts: %s' % ('EXACT' if rep_ok else 'DIFFERS'))
    corr = {a + '/' + b: float(np.corrcoef(wb.F[a], wb.F[b])[0, 1]) for a in RULES[:3] + ['COVHEBB'] for b in RULES[:3] + ['COVHEBB'] if a < b}
    say('  correlations of the standardised drives over the pairs: %s' % ', '.join('%s %.3f' % kv for kv in corr.items()))
    groups = [np.nonzero(wb.g == k)[0] for k in range(wb.n_pre)]
    draw = np.random.default_rng(2026).integers(0, wb.n_pre, 749 if not synth else int(opt('--npre-c', 749)))   # level 1's draw
    idx = np.concatenate([groups[k] for k in draw])
    newpre = np.concatenate([np.full(len(groups[k]), n) for n, k in enumerate(draw)])
    pvc = {k: v[idx] for k, v in pv.items()}
    wc = World1b(pvc, base[idx], dend[idx], newpre, post[idx], lam0=wb.lam0[idx], s2=wb.s2, F={k: v[idx] for k, v in wb.F.items()})
    say('size C: %d candidate pairs from %d presynaptic cells' % (wc.n, wc.n_pre))
    W['B'], W['C'] = wb, wc
    tasks = [('C', r, d, k) for d, n in gc.items() for r in RULES for k in range(n)] + [('B', 'BCM', d, k) for d, n in gb.items() for k in range(n)]
    res = []
    t0 = time.time()
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(procs) as pool:
            for n, r in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
                res.append(r)
                if (n + 1) % max(1, len(tasks) // 40) == 0:
                    say('  %d of %d simulated cortices tested (%.0f s)' % (n + 1, len(tasks), time.time() - t0))
    else:
        res = [task(t) for t in tasks]
    json.dump({'real': real, 'corr': corr, 'grid_C': gc, 'grid_B': gb, 'seed': SEED, 'results': res},
              open(os.path.join(out, 'pilot1d.json'), 'w'))
    # ---- summary
    tab = {}
    for d in gc:
        for r in RULES:
            sel = [x for x in res if x['size'] == 'C' and x['rule'] == r and x['D'] == d]
            n = len(sel); k0 = sum(x['go'] for x in sel); k1 = sum(x['go_tight'] for x in sel)
            tab[(r, d)] = (n, k0, k1, float(np.mean([x['coef'] for x in sel])), sum(x['go_lin'] for x in sel))
    say('size C: GO by the rule that made the cortex; each cell: test as described k/n (95%% upper bound) | tighter test k/n (95%% upper bound)')
    for d in gc:
        say('  drift %-5g ' % d + '  '.join('%s %d/%d (%.3f) | %d/%d (%.3f)' % (r, tab[(r, d)][1], tab[(r, d)][0], cp_upper(tab[(r, d)][1], tab[(r, d)][0]) if r != 'BCM' else tab[(r, d)][1] / tab[(r, d)][0],
                                                                               tab[(r, d)][2], tab[(r, d)][0], cp_upper(tab[(r, d)][2], tab[(r, d)][0]) if r != 'BCM' else tab[(r, d)][2] / tab[(r, d)][0])
                                            for r in RULES))
    say('  (for BCM the share itself is shown in place of the bound)')
    say('size C, the tighter test with LINEAR terms in place of the flexible ones (reported only), GO k/n: ' +
        '; '.join('%g: %s' % (d, ', '.join('%s %d/%d' % (r, tab[(r, d)][4], tab[(r, d)][0]) for r in RULES)) for d in gc))
    others = [r for r in RULES if r != 'BCM']

    def sep(d, which):
        n, kb0, kb1 = tab[('BCM', d)][:3]
        kb = kb1 if which else kb0
        return kb / n >= 0.90 and all((tab[(r, d)][2 if which else 1] / tab[(r, d)][0]) <= 0.05 for r in others)

    def dstar(which):
        ds = sorted(gc)
        for d in ds:
            if all(sep(x, which) for x in ds if x >= d):
                return d
        return None
    bar = {d: (tab[('BCM', d)][2] / tab[('BCM', d)][0] >= 0.90 and all(cp_upper(tab[(r, d)][2], tab[(r, d)][0]) <= 0.05 for r in others))
           for d in BAR_DS}
    bar0 = {d: (tab[('BCM', d)][1] / tab[('BCM', d)][0] >= 0.90 and all(cp_upper(tab[(r, d)][1], tab[(r, d)][0]) <= 0.05 for r in others))
            for d in BAR_DS}
    cb = sorted((d, float(np.mean([x['coef'] for x in res if x['size'] == 'B' and x['D'] == d]))) for d in gb)
    d_real = None
    for (d1, c1), (d2, c2) in zip(cb, cb[1:]):
        if (c1 - real['coef']) * (c2 - real['coef']) <= 0 and c1 != c2:
            d_real = float(np.exp(np.log(d1) + (real['coef'] - c1) / (c2 - c1) * (np.log(d2) - np.log(d1))))
            break
    say('size B, BCM-made cortices, mean BCM coefficient by drift: %s; D_real (real coefficient %.4f) %s'
        % (', '.join('%g %.4f' % x for x in cb), real['coef'], 'not inside 0.1-0.5' if d_real is None else '%.3g' % d_real))
    say('bar drifts %s: tighter test %s; test as described %s; D*_tight %s, D* of the test as described %s (level 1 rule, this run\'s cortices)'
        % (BAR_DS, {d: 'met' if v else 'NOT met' for d, v in bar.items()}, {d: 'met' if v else 'NOT met' for d, v in bar0.items()},
           dstar(True), dstar(False)))
    v = all(bar.values())
    say('the real counts under 1d: (g) BCM beyond COVHEBB (rank-normal hinges) %.4f p %.2g %s; under level 1c\'s test: (g) %.4f p %.2g, GO %s'
        % (real['coef_g'], real['p_g'], real['g'], real['coef_g_1c'], real['p_g_1c'], 'GO' if real['go_1c'] else 'NO GO'))
    say('reported: level 1c\'s test (raw-drive hinges) on these fresh cortices, k/n (95% upper bound; BCM: the share)')
    for d in gc:
        cells = []
        for r in RULES:
            sel = [x for x in res if x['size'] == 'C' and x['rule'] == r and x['D'] == d]
            k = sum(bool(x['go_1c']) for x in sel)
            cells.append('%s %d/%d (%.3f)' % (r, k, len(sel), k / len(sel) if r == 'BCM' else cp_upper(k, len(sel))))
        say('  drift %-5g ' % d + '  '.join(cells))
    say('PILOT1D: %s (level-1d test at drifts 0.2-0.5: BCM >= 0.90 and every other rule\'s 95%% upper bound <= 0.05 %s; real counts '
        'under the level-1d test %s; synthetic data: %s)' % ('PASS' if v else 'FAIL', 'everywhere' if v else 'NOT everywhere',
                                                            'GO' if real['go_tight'] else 'NO GO', synth))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))

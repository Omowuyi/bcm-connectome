"""diag1d.py DATA|--synthetic OUT [--procs N] [--reps N] [--npre-c N] -- Nature candidate C, level 1d diagnosis (no decision).
Why do COV-made cortices keep a positive 'BCM beyond (g)' coefficient (+0.02 on average in pilot 1c; BCM-made: +0.09)?  A
correctly specified null gives 0 on average.  On the SAME size-C cortices as pilot 1c (its seeds), for COV, COVHEBB and HEBB at
drifts 0.2 and 0.25 and BCM at 0.25, the BCM-beyond coefficient and GO rate (coef > 0, p < 0.01) under candidate null bases:
  g     pilot 1c's (g) basis: hinges of the raw drives at their 5/25/50/75/95% quantiles (the current test)
  T     the same hinges with knots reaching into the tails (0.5 .. 99.5%): the drives are heavy-tailed products of rates and the
        generator's multiplier saturates (log 2) at the top and falls to -inf at the bottom, outside the 5..95% knots
  R     hinges of the rank-normal drives rz(F) (knots 1 .. 99%): the test's own transform for every other predictor; a monotone
        function of F is as well a monotone function of rz(F), and the knots then cover the tails evenly
  RP    R plus flexible postsynaptic means (hinges of rz(pm(COV)), rz(pm(HEBB)) and of the BCM postsynaptic mean)
Prints one table; last line 'DIAG1D: ...' naming the bases whose mean coefficient on the COV cortices is within 2 standard
errors of 0 at both drifts and whose BCM power stays 100%.  Nothing here changes the pre-registered bar; a basis chosen here
is tested at level 1d on fresh cortices (seed 20261206)."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.environ.get('NATCP1C_KIT', '/home/omowuyi/natc_pilot1c_kit'))
import pilot_l1 as P1, pilot_l1c as C, mic_stage1 as m1
from scipy import stats
rz = m1.rz
QT = (0.005, 0.01, 0.02, 0.05, 0.25, 0.5, 0.75, 0.95, 0.98, 0.99, 0.995)
QR = (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99)
BASES = ['g', 'T', 'R', 'RP']

def bases(w, pv):
    _, pg = np.unique(w.post, return_inverse=True); pm = lambda v: (np.bincount(pg, v) / np.bincount(pg))[pg]
    bpm = rz(pm(pv['BCM'])); bt = rz(pv['BCM']); F = w.F
    X = {'g': w.Xgf}
    X['T'] = np.column_stack([w.Xb, bpm, C.hinge(F['HEBB'], QT), C.hinge(F['COV'], QT), rz(pm(pv['COV'])), C.hinge(F['COVHEBB'], QT)])
    X['R'] = np.column_stack([w.Xb, bpm, C.hinge(rz(F['HEBB']), QR), C.hinge(rz(F['COV']), QR), rz(pm(pv['COV'])), C.hinge(rz(F['COVHEBB']), QR)])
    X['RP'] = np.column_stack([X['R'], C.hinge(rz(pm(pv['COV'])), QR), C.hinge(rz(pm(pv['HEBB'])), QR), C.hinge(bpm, QR)])
    return {k: (v, np.column_stack([v, bt])) for k, v in X.items()}

W = {}
def task(a):
    rule, D, rep = a
    rng = np.random.default_rng([C.SEED, 1, C.RULES.index(rule), int(round(D * 1e6)), rep])   # pilot 1c's size-C cortex
    w, X = W['C'], W['X']
    y = w.generate(rule, D, rng); r = {'rule': rule, 'D': D, 'rep': rep}
    for k, (X0, X1) in X.items():
        b, p, ok = w.beyond(y, X0, X1); r[k] = (b, p, ok)
    return r

def main(argv):
    E, Rn, i, j, R, out = P1.load(argv); os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'diag1d.log'), 'a')
    def say(m):
        l = '[%s] %s' % (time.strftime('%m-%d %H:%M:%S'), m); print(l, flush=True); log.write(l + '\n'); log.flush()
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    procs, reps, synth = int(opt('--procs', 32)), int(opt('--reps', 60)), argv[1] == '--synthetic'
    keep = E['dend_len'].to_numpy() > 0; E = E[keep]; i, j = i[keep], j[keep]
    pv = m1.pair_values(Rn, i, j, R); base = np.stack([E[c].to_numpy(float) for c in m1.BASE], 1)
    dend = E['dend_len'].to_numpy(float); pre = E['pre_nucleus_id'].to_numpy(); post = E['post_nucleus_id'].to_numpy()
    y_real = E['n_synapses'].to_numpy(float); del Rn, R
    wb = C.World1b(pv, base, dend, pre, post, y_real=y_real)
    groups = [np.nonzero(wb.g == k)[0] for k in range(wb.n_pre)]
    draw = np.random.default_rng(2026).integers(0, wb.n_pre, 749 if not synth else int(opt('--npre-c', 749)))
    idx = np.concatenate([groups[k] for k in draw]); newpre = np.concatenate([np.full(len(groups[k]), n) for n, k in enumerate(draw)])
    pvc = {k: v[idx] for k, v in pv.items()}
    wc = C.World1b(pvc, base[idx], dend[idx], newpre, post[idx], lam0=wb.lam0[idx], s2=wb.s2, F={k: v[idx] for k, v in wb.F.items()})
    W['C'], W['X'] = wc, bases(wc, pvc)
    say('level 1d diagnosis: size C %d pairs; %d cortices per cell; bases %s (columns %s); the real counts, BCM beyond each basis: %s'
        % (wc.n, reps, BASES, {k: v[1].shape[1] for k, v in W['X'].items()},
           ', '.join('%s %+.4f p %.2g' % ((k,) + wb.beyond(y_real, *bases(wb, pv)[k])[:2]) for k in BASES)))
    tasks = [(r, d, k) for d in (0.2, 0.25) for r in ('COV', 'COVHEBB', 'HEBB') for k in range(reps)] + [('BCM', 0.25, k) for k in range(max(1, reps // 2))]
    import multiprocessing as mp; res = []; t0 = time.time()
    with mp.get_context('fork').Pool(procs) as pool:
        for n, r in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
            res.append(r)
            if (n + 1) % max(1, len(tasks) // 10) == 0: say('  %d of %d cortices (%.0f s)' % (n + 1, len(tasks), time.time() - t0))
    json.dump(res, open(os.path.join(out, 'diag1d.json'), 'w'))
    say('BCM-beyond coefficient on the cortices (mean +- s.e.), GO = coef > 0 and p < 0.01, k/n (95%% upper bound)')
    say('  %-8s %-5s ' % ('rule', 'D') + '  '.join('%-30s' % k for k in BASES))
    good = set(BASES)
    for d in (0.2, 0.25):
        for rule in ('COV', 'COVHEBB', 'HEBB'):
            sel = [x for x in res if x['rule'] == rule and x['D'] == d]; cells = []
            for k in BASES:
                c = np.array([x[k][0] for x in sel]); g = sum(x[k][2] for x in sel); se = c.std(ddof=1) / np.sqrt(len(c))
                cells.append('%+.4f+-%.4f %2d/%d (%.3f)' % (c.mean(), se, g, len(sel), C.cp_upper(g, len(sel))))
                if rule == 'COV' and abs(c.mean()) > 2 * se: good.discard(k)
            say('  %-8s %-5g ' % (rule, d) + '  '.join('%-30s' % x for x in cells))
    sel = [x for x in res if x['rule'] == 'BCM']; cells = []
    for k in BASES:
        c = np.array([x[k][0] for x in sel]); g = sum(x[k][2] for x in sel); cells.append('%+.4f  %2d/%d' % (c.mean(), g, len(sel)))
        if g < len(sel): good.discard(k)
    say('  %-8s %-5g ' % ('BCM', 0.25) + '  '.join('%-30s' % x for x in cells))
    say('DIAG1D: bases unbiased on the COV cortices at both drifts with full BCM power: %s' % (sorted(good, key=BASES.index) or 'NONE'))

if __name__ == '__main__': main(sys.argv)

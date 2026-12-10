"""robust_l1d.py PAIRS_DIR OUT_DIR [--procs P] [--reps N] [--variants a,b,...]

Nature candidate C, robustness of the confirmed result (Extended Data Fig. 3), on the held-out 750-axon table, with the
level-1d test unchanged in model, decision rules and bar.  Each variant changes ONE thing about the data or the drive, then
runs (1) identifiability at drifts 0.25 and 0.5 (N cortices per rule, default 100; the two strengths that bracket the real
coefficient) and (2) the real counts once.  Variants:
  theta_w100, theta_w1000   the BCM sliding threshold as a causal running mean of y^2 over 100 or 1,000 time bins (the main
                            test uses the session mean of y^2, the threshold's steady state for that session)
  ccfilter                  only postsynaptic cells passing the published digital-twin reliability filter (cc_max > 0.4 and
                            cc_abs > 0.2), as in Ding et al.'s like-to-like analysis
  half1, half2              drives computed from the first or the second half of the stimulus set only
  sigcorr_only              only the signal-correlation covariate kept of the three published ones (dendritic length kept)
  exc_only                  only pairs whose postsynaptic cell is an excitatory neuron (aibs_metamodel_celltypes_v661,
                            PAIRS_DIR/celltypes.csv from fetch_celltypes.py); skipped when the file is absent
  exc_only_cotravel         the geometric test (confirm_cotravel) on the same excitatory-only pairs: does the negative
                            co-travel term survive when cell type is held fixed?
Output: OUT_DIR/robust.log with one block per variant (identifiability rows, bar, the six real-count conditions) and
robust.json; last line 'NATC ROBUST DONE (k of n variants: real GO; identifiability met at 0.25 and 0.5 in m)'."""
import json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mic_stage1 as m1, pilot_l1 as P1, pilot_l1d as L, confirm_l1d as C

RULES = L.RULES; SEED = 20261209
VARIANTS = ['theta_w100', 'theta_w1000', 'ccfilter', 'half1', 'half2', 'sigcorr_only', 'exc_only', 'exc_only_cotravel']
LOG = None
def say(m):
    line = '[%s] %s' % (time.strftime('%m-%d %H:%M:%S'), m); print(line, flush=True)
    if LOG: LOG.write(line + '\n'); LOG.flush()

def pair_values_window(Rn, i, j, R, w):
    """mic_stage1.pair_values with the BCM threshold a causal running mean of y^2 over w bins (per cell, per time)"""
    T = Rn.shape[1]; mu_all = Rn.mean(1)
    sq = Rn * Rn; cs = np.cumsum(sq, 1); th_t = np.empty_like(Rn)
    for t in range(T):
        lo = max(0, t - w + 1); th_t[:, t] = (cs[:, t] - (cs[:, lo - 1] if lo > 0 else 0)) / (t - lo + 1)
    out = {k: np.empty(len(i)) for k in ('HEBB', 'COV', 'BCM', 'ASYM')}
    step = max(16, int(2e7 // max(T, 1)))
    for s0 in range(0, len(i), step):
        ii, jj = i[s0:s0 + step], j[s0:s0 + step]; a, b = Rn[ii], Rn[jj]; sl = slice(s0, s0 + len(ii))
        out['HEBB'][sl] = (R[ii] * R[jj]).mean(1); out['COV'][sl] = (a * b).mean(1) - mu_all[ii] * mu_all[jj]
        out['BCM'][sl] = (a * b * (b - th_t[jj])).mean(1)
        out['ASYM'][sl] = (a[:, :-1] * b[:, 1:]).mean(1) - (a[:, 1:] * b[:, :-1]).mean(1)
    return out

W = {}
def task(args):
    rule, D, rep = args
    rng = np.random.default_rng([SEED, RULES.index(rule), int(round(D * 1e6)), rep, W['vi']])
    w = W['N']; r = w.decide(w.generate(rule, D, rng)); r.update({'rule': rule, 'D': D, 'rep': rep}); return r

def run_variant(name, E, N, procs, reps, out):
    base_cols = [c for c in m1.BASE if c in E.columns]
    R = np.vstack([np.asarray(x, float).ravel() for x in N['in_silico_resp'].to_numpy()]); pos = {int(n): k for k, n in enumerate(N['nucleus_id'].to_numpy())}
    E = E[E['pre_nucleus_id'].isin(pos) & E['post_nucleus_id'].isin(pos)]
    if name in ('exc_only', 'exc_only_cotravel'):
        f = os.path.join(W['pairs_dir'], 'celltypes.csv')
        if not os.path.exists(f): say('  %s: no celltypes.csv in the pairs folder; skipped' % name); return None
        ct = pd.read_csv(f); exc = set(ct.loc[ct['classification_system'].astype(str).str.contains('excit', case=False), 'nucleus_id'].astype(int))
        n0 = len(E); E = E[E['post_nucleus_id'].astype(int).isin(exc)]; say('  %s: %d of %d pairs have an excitatory postsynaptic cell' % (name, len(E), n0))
    if name == 'ccfilter':
        if 'post_cc_max' not in E.columns: say('  %s: no post_cc columns in the table; skipped' % name); return None
        E = E[(E['post_cc_max'] > 0.4) & (E['post_cc_abs'] > 0.2)]
    E = E.dropna(subset=['dend_len'] + base_cols); E = E[E['dend_len'] > 0].reset_index(drop=True)
    i = np.array([pos[int(n)] for n in E['pre_nucleus_id']]); j = np.array([pos[int(n)] for n in E['post_nucleus_id']])
    Rr = np.clip(R, 0, None)
    if name in ('half1', 'half2'):
        T = Rr.shape[1]; Rr = Rr[:, :T // 2] if name == 'half1' else Rr[:, T // 2:]
    Rn = m1.rule_predictors(Rr)
    if name.startswith('theta_w'):
        pv = pair_values_window(Rn, i, j, Rr, int(name[7:]))
    else:
        pv = m1.pair_values(Rn, i, j, Rr)
    cols = [c for c in base_cols if c == 'in_silico_sig_corr_cvt'] if name == 'sigcorr_only' else base_cols
    base = np.stack([E[c].to_numpy(float) for c in cols], 1)
    y = E['n_synapses'].to_numpy(float)
    w = L.World1b(pv, base, E['dend_len'].to_numpy(float), E['pre_nucleus_id'].to_numpy(), E['post_nucleus_id'].to_numpy(), y_real=y)
    W['N'] = w; W['vi'] = VARIANTS.index(name)
    if name == 'exc_only_cotravel':
        import confirm_cotravel as CT
        yl = np.log(E['dend_len'].to_numpy(float)); ct_ = CT.CoTravel(w, yl); W['N'] = ct_
        say('== %s: %d pairs, %d presynaptic cells; the geometric test' % (name, w.n, w.n_pre))
        return finish(name, ct_, yl, w, cols, procs, reps)
    say('== %s: %d pairs, %d presynaptic cells, covariates %s' % (name, w.n, w.n_pre, cols))
    return finish(name, w, y, w, cols, procs, reps)

def finish(name, dec, y, w, cols, procs, reps):
    tasks = [(r, d, k) for d in (0.25, 0.5) for r in RULES for k in range(reps)]
    import multiprocessing as mp
    with mp.get_context('fork').Pool(procs) as pool: res = pool.map(task, tasks, chunksize=1)
    tab = {}; met = {}
    for d in (0.25, 0.5):
        row = []
        for r in RULES:
            sel = [x for x in res if x['rule'] == r and x['D'] == d]; k = sum(x['go_tight'] for x in sel)
            tab[(r, d)] = (k, len(sel)); row.append('%s %d/%d (%.3f)' % (r, k, len(sel), k / len(sel) if r == 'BCM' else L.cp_upper(k, len(sel))))
        met[d] = tab[('BCM', d)][0] / tab[('BCM', d)][1] >= 0.9 and all(L.cp_upper(*tab[(r, d)]) <= 0.05 for r in RULES if r != 'BCM')
        say('  drift %-4g ' % d + '  '.join(row) + ('   bar met' if met[d] else '   bar NOT met'))
    real = dec.decide(y, full=True)
    say('  real counts: (a) BCM %.4f p %.2g %s; (b) folds %d %s; (d) beyond COV %.4f p %.2g %s; (e) beyond HEBB %.4f p %.2g %s; (f) %.4f p %.2g %s; (g) %.4f p %.2g %s -> %s'
        % (real['coef'], real['p_a'], real['a'], real['folds_better'], real['b'], real['coef_d'], real['p_d'], real['d'], real['coef_e'], real['p_e'], real['e'],
           real['coef_f'], real['p_f'], real['f'], real['coef_g'], real['p_g'], real['g'], 'GO' if real['go_tight'] else 'NO GO'))
    return {'variant': name, 'n_pairs': int(w.n), 'n_pre': int(w.n_pre), 'covariates': cols, 'ident': {str(k): v for k, v in tab.items()}, 'bar': {str(k): v for k, v in met.items()}, 'real': real}

def main(argv):
    global LOG
    pairs_dir, out = argv[1], argv[2]; os.makedirs(out, exist_ok=True); LOG = open(os.path.join(out, 'robust.log'), 'a')
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    procs = int(opt('--procs', 32)); reps = int(opt('--reps', 100)); variants = opt('--variants', ','.join(VARIANTS)).split(',')
    N = pd.read_pickle(os.path.join(pairs_dir, 'node_data_new.pkl')); E = pd.read_pickle(os.path.join(pairs_dir, 'edge_data_new.pkl'))
    W['pairs_dir'] = pairs_dir
    say('robustness start (seed %d): table %s, %d pairs; variants %s; %d cortices per rule at drifts 0.25 and 0.5; %d processes' % (SEED, pairs_dir, len(E), variants, reps, procs))
    res = []
    for v in variants:
        r = run_variant(v, E, N, procs, reps, out)
        if r: res.append(r)
        json.dump(res, open(os.path.join(out, 'robust.json'), 'w'), default=str)
    go = sum(r['real']['go_tight'] for r in res); met = sum(all(r['bar'].values()) for r in res)
    say('NATC ROBUST DONE (%d of %d variants: real GO; identifiability met at 0.25 and 0.5 in %d)' % (go, len(res), met))

if __name__ == '__main__':
    main(sys.argv)

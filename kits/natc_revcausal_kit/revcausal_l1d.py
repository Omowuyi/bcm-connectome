"""revcausal_l1d.py PAIRS_DIR OUT_DIR [--procs P] [--reps N] [--strengths 0.25,0.5]

Nature candidate C: the reverse-causal control on the held-out 750-axon table.  Question: can "more synapses onto a neuron
make it fire more" produce the BCM signature without any sliding-threshold rule?  Two facts, one proved and one measured.

Proved (no run needed): a change of a neuron's overall rate cannot.  The drives are computed from each cell's response
divided by its own mean (mic_stage1.rule_predictors), so multiplying a postsynaptic response by any constant leaves its
COV and BCM drives unchanged (HEBB uses the raw rates and is absorbed by its flexible term).  self-test 1 checks it.

Measured here: the only way a count can reach the drives is by changing the SHAPE of the postsynaptic response, i.e. the
extra input from these axons imprints the presynaptic patterns on the target.  The reverse-causal world: (1) counts drawn
with NO rule from the fitted base model (the NONE world of the identifiability runs), (2) every postsynaptic response
rewritten as R_j + D * sd(R_j) * standardised( sum over its presynaptic partners of y_ij * Rn_i ), the input pattern added
at D standard deviations of the cell's own response, (3) the drives recomputed from the rewritten responses, (4) the
level-1d test run on the counts of step 1.  BCM is accepted in a reverse-causal cortex only if the imprinted input
pattern mimics the sliding-threshold signature; the pre-registered bound for a null world applies: at most 5% (one-sided
95% Clopper-Pearson upper bound) at each strength.  Strengths 0.25 and 0.5 bracket the real coefficient, as in the
robustness runs; 1.0 is a world where the target's response is dominated by its measured input.

Output: OUT_DIR/revcausal.log, revcausal.json ({strength: {accepted, n, upper}}, the per-cortex coefficients), and the line
'NATC REVCAUSAL DONE (bound met at ... / exceeded at ...)'."""
import sys, os, json, time, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import mic_stage1 as m1, pilot_l1d as L
SEED = 20261210; LOG = None
def say(m):
    line = '[%s] %s' % (time.strftime('%m-%d %H:%M:%S'), m); print(line, flush=True)
    if LOG: LOG.write(line + '\n'); LOG.flush()

W = {}

def imprint(R, Rn, i, j, y, D, n_post):
    """R_j + D * sd(R_j) * z(sum_i y_ij Rn_i) for every postsynaptic cell j with input; cells without input unchanged."""
    Rp = R.copy()
    S = np.zeros_like(R); cnt = np.zeros(R.shape[0])
    sel = np.nonzero(y > 0)[0]
    np.add.at(S, j[sel], y[sel, None] * Rn[i[sel]]); np.add.at(cnt, j[sel], y[sel])
    posts = np.unique(j[sel])
    for p in posts:
        s = S[p]; sd = s.std()
        if sd == 0: continue
        Rp[p] = R[p] + D * R[p].std() * (s - s.mean()) / sd
    return np.clip(Rp, 0, None), len(posts)

def task(args):
    D, rep = args
    w0 = W['w0']; rng = np.random.default_rng([SEED, int(round(D * 1e6)), rep])
    y = w0.generate('NONE', 0.0, rng)
    Rp, npost = imprint(W['R'], W['Rn'], W['i'], W['j'], y, D, W['R'].shape[0])
    pv = m1.pair_values(m1.rule_predictors(Rp), W['i'], W['j'], Rp)
    w = L.World1b(pv, W['base'], W['dend'], W['pre'], W['post'], lam0=w0.lam0, s2=w0.s2, F=w0.F)
    r = w.decide(y); r.update({'D': D, 'rep': rep, 'posts_imprinted': int(npost), 'synapses': int(y.sum())})
    return r

def main(argv):
    global LOG
    pairs_dir, out = argv[1], argv[2]; os.makedirs(out, exist_ok=True); LOG = open(os.path.join(out, 'revcausal.log'), 'a')
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    procs = int(opt('--procs', 32)); reps = int(opt('--reps', 100)); Ds = [float(x) for x in opt('--strengths', '0.25,0.5').split(',')]
    N = pd.read_pickle(os.path.join(pairs_dir, 'node_data_new.pkl')); E = pd.read_pickle(os.path.join(pairs_dir, 'edge_data_new.pkl'))
    base_cols = [c for c in m1.BASE if c in E.columns]
    R = np.vstack([np.asarray(x, float).ravel() for x in N['in_silico_resp'].to_numpy()]); pos = {int(n): k for k, n in enumerate(N['nucleus_id'].to_numpy())}
    E = E[E['pre_nucleus_id'].isin(pos) & E['post_nucleus_id'].isin(pos)]
    E = E.dropna(subset=['dend_len'] + base_cols); E = E[E['dend_len'] > 0].reset_index(drop=True)
    i = np.array([pos[int(n)] for n in E['pre_nucleus_id']]); j = np.array([pos[int(n)] for n in E['post_nucleus_id']])
    R = np.clip(R, 0, None); Rn = m1.rule_predictors(R); pv = m1.pair_values(Rn, i, j, R)
    base = np.stack([E[c].to_numpy(float) for c in base_cols], 1); y = E['n_synapses'].to_numpy(float)
    dend = E['dend_len'].to_numpy(float); pre = E['pre_nucleus_id'].to_numpy(); post = E['post_nucleus_id'].to_numpy()
    w0 = L.World1b(pv, base, dend, pre, post, y_real=y)
    W.update(w0=w0, R=R, Rn=Rn, i=i, j=j, base=base, dend=dend, pre=pre, post=post)
    say('reverse-causal control start (seed %d): %s, %d pairs, %d presynaptic cells; strengths %s; %d cortices each; %d processes' % (SEED, pairs_dir, w0.n, w0.n_pre, Ds, reps, procs))
    # the invariance, stated from the data itself: scale every postsynaptic response by a random factor, drives unchanged
    rng = np.random.default_rng(SEED); f = np.exp(rng.normal(0, 0.5, R.shape[0]))
    pv2 = m1.pair_values(m1.rule_predictors(R * f[:, None]), i, j, R * f[:, None])
    say('  invariance: scaling every cell by a random factor (sd of log factor 0.5) changes the BCM drive by at most %.1e and the COV drive by at most %.1e; HEBB changes (max %.2g)' %
        (np.abs(pv2['BCM'] - pv['BCM']).max(), np.abs(pv2['COV'] - pv['COV']).max(), np.abs(pv2['HEBB'] - pv['HEBB']).max()))
    tasks = [(D, k) for D in Ds for k in range(reps)]
    import multiprocessing as mp
    with mp.get_context('fork').Pool(procs) as pool: res = pool.map(task, tasks, chunksize=1)
    tab = {}
    for D in Ds:
        sel = [x for x in res if x['D'] == D]; k = sum(x['go_tight'] for x in sel); ka = sum(x['a'] for x in sel)
        up = L.cp_upper(k, len(sel)); tab[str(D)] = {'accepted': k, 'n': len(sel), 'upper': up, 'a_only': ka, 'mean_coef': float(np.mean([x['coef'] for x in sel])), 'bound_met': bool(up <= 0.05)}
        say('  strength %-4g reverse-causal cortices: BCM accepted %d of %d (upper bound %.3f, bound %s); condition (a) alone %d; mean BCM coefficient %.4f; targets imprinted %d' %
            (D, k, len(sel), up, 'met' if up <= 0.05 else 'EXCEEDED', ka, tab[str(D)]['mean_coef'], int(np.mean([x['posts_imprinted'] for x in sel]))))
    json.dump({'strengths': tab, 'results': res}, open(os.path.join(out, 'revcausal.json'), 'w'), default=str)
    met = [D for D in Ds if tab[str(D)]['bound_met']]; ex = [D for D in Ds if not tab[str(D)]['bound_met']]
    say('NATC REVCAUSAL DONE (bound met at %s / exceeded at %s)' % (met or 'none', ex or 'none'))

if __name__ == '__main__':
    main(sys.argv)

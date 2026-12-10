"""cluster_l1d.py PAIRS_DIR OUT_DIR

Nature candidate C: cluster-robust inference for the confirmed result on the held-out 750-axon table.  The P values of the
main test come from the likelihood-ratio test of a Poisson regression whose 2.6 million pairs share 749 axons and 12,861
dendrites, so they treat correlated pairs as independent.  This recomputes the standard error of the BCM coefficient with
the sandwich estimator clustered by presynaptic neuron, by postsynaptic neuron, and two-way (the sum of the two minus the
pair-level sandwich, Cameron, Gelbach and Miller 2011), for the fixed-effects Poisson model: with the presynaptic intercepts
profiled out, the score of pair i for the slopes is (y_i - mu_i) x~_i, where x~_i is x_i minus the mu-weighted mean of x
within its presynaptic group, and the Hessian is sum mu_i x~_i x~_i'.  Done for the two models of the decision: (a) the BCM
term alone beside the base terms, and (g) the BCM term beyond the flexible functions of every alternative drive (the
tightest condition).  Writes cluster.json and the lines 'CLUSTER (a) ...', 'CLUSTER (g) ...', 'NATC CLUSTER DONE'."""
import sys, os, json, time, numpy as np, pandas as pd
from scipy import stats
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import mic_stage1 as m1, pilot_l1d as L
LOG = None
def say(m):
    line = '[%s] %s' % (time.strftime('%m-%d %H:%M:%S'), m); print(line, flush=True)
    if LOG: LOG.write(line + '\n'); LOG.flush()

def sandwich(y, X, g, off, pre, post):
    """fit, then the model, pre-clustered, post-clustered, two-way and pair-level standard errors of the last coefficient"""
    b, se_model, ll, a = m1.poisson_fe(y, X, g, off)
    G = g.max() + 1; mu = np.exp(X @ b + off + a[g])
    den = np.maximum(np.bincount(g, mu, G), 1e-300)
    Xc = X - (np.stack([np.bincount(g, mu * X[:, k], G) for k in range(X.shape[1])], 1) / den[:, None])[g]
    H = (Xc * mu[:, None]).T @ Xc; Hi = np.linalg.pinv(H)
    S = Xc * (y - mu)[:, None]                                  # score contributions
    def meat(cl):
        _, c = np.unique(cl, return_inverse=True); C = c.max() + 1
        Sc = np.stack([np.bincount(c, S[:, k], C) for k in range(S.shape[1])], 1)
        return Sc.T @ Sc, C
    Mpre, npre = meat(pre); Mpost, npost = meat(post); Mpair = S.T @ S
    V = lambda M: Hi @ M @ Hi
    out = {'coef': float(b[-1]), 'se_model': float(se_model[-1]), 'n_pre': int(npre), 'n_post': int(npost)}
    for name, M in (('pre', Mpre), ('post', Mpost), ('pair', Mpair), ('twoway', Mpre + Mpost - Mpair)):
        v = V(M)[-1, -1]; se = float(np.sqrt(max(v, 0))); z = out['coef'] / se if se > 0 else float('inf')
        out['se_' + name] = se; out['z_' + name] = float(z); out['p_' + name] = float(2 * stats.norm.sf(abs(z)))
    return out

def main(argv):
    global LOG
    pairs_dir, out = argv[1], argv[2]; os.makedirs(out, exist_ok=True); LOG = open(os.path.join(out, 'cluster.log'), 'a')
    N = pd.read_pickle(os.path.join(pairs_dir, 'node_data_new.pkl')); E = pd.read_pickle(os.path.join(pairs_dir, 'edge_data_new.pkl'))
    base_cols = [c for c in m1.BASE if c in E.columns]
    R = np.vstack([np.asarray(x, float).ravel() for x in N['in_silico_resp'].to_numpy()]); pos = {int(n): k for k, n in enumerate(N['nucleus_id'].to_numpy())}
    E = E[E['pre_nucleus_id'].isin(pos) & E['post_nucleus_id'].isin(pos)]
    E = E.dropna(subset=['dend_len'] + base_cols); E = E[E['dend_len'] > 0].reset_index(drop=True)
    i = np.array([pos[int(n)] for n in E['pre_nucleus_id']]); j = np.array([pos[int(n)] for n in E['post_nucleus_id']])
    R = np.clip(R, 0, None); pv = m1.pair_values(m1.rule_predictors(R), i, j, R)
    base = np.stack([E[c].to_numpy(float) for c in base_cols], 1); y = E['n_synapses'].to_numpy(float)
    pre = E['pre_nucleus_id'].to_numpy(); post = E['post_nucleus_id'].to_numpy()
    w = L.World1b(pv, base, E['dend_len'].to_numpy(float), pre, post, y_real=y)
    say('cluster-robust inference: %d pairs, %d presynaptic, %d postsynaptic cells' % (w.n, len(np.unique(pre)), len(np.unique(post))))
    res = {}
    for cond, X in (('a', w.Xfull), ('g', w.Xgfb)):
        r = sandwich(y, X, w.g, w.off, pre, post); res[cond] = r
        say('CLUSTER (%s) BCM %.4f: model se %.4f (P %.1e); clustered by axon se %.4f (P %.1e), by dendrite se %.4f (P %.1e), two-way se %.4f (P %.1e); pair-robust se %.4f'
            % (cond, r['coef'], r['se_model'], 2 * stats.norm.sf(abs(r['coef'] / r['se_model'])), r['se_pre'], r['p_pre'], r['se_post'], r['p_post'], r['se_twoway'], r['p_twoway'], r['se_pair']))
    json.dump(res, open(os.path.join(out, 'cluster.json'), 'w'))
    say('NATC CLUSTER DONE (two-way P: (a) %.1e, (g) %.1e)' % (res['a']['p_twoway'], res['g']['p_twoway']))

if __name__ == '__main__':
    main(sys.argv)

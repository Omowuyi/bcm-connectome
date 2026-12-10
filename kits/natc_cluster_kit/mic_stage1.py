#!/usr/bin/env python3
"""mic_stage1.py DATA_DIR OUT.json   |   mic_stage1.py --synthetic {bcm,cov,none} OUT.json

v3 (Nov 30): one correction, no change to the rule.  v2's criteria (a) and (b) compared M_rule with M0, which lacks the
postsynaptic cell's mean term, so they credited that term to the rule (with one degree of freedom for two added terms).
v3 compares M_rule with M0 + the postsynaptic mean, so (a) and (b) test the pair term alone, as written below.  Criteria
(c) and (d) were already pair-specific and are unchanged.  v2's numbers are kept in the output for the record.

Nature candidate B, stage 1 (pre-registered, written before the data are opened).
Question: does the synapse-level wiring of mouse visual cortex (MICrONS, Ding et al. 2025) carry the signature of a
specific local plasticity rule acting on the cells' natural-movie responses, beyond the response correlation itself?

Data (public, MICrONS functional connectomics release v1, the files Ding et al.'s code reads):
  node_data_v1.pkl : nucleus_id, in_silico_resp (the digital twin's response of each cell to natural movies)
  edge_data_v1.pkl : pre_nucleus_id, post_nucleus_id, n_synapses, synapse_size (total cleft volume), dend_len (axon-dendrite
                     co-travel length), proj_hva, in_silico_sig_corr_cvt, readout_similarity_cvt, readout_location_distance_cvt
Predictors from each pair's responses r (each cell scaled to unit mean over the movie), fixed before any fit:
  HEBB = <R_pre R_post> on the unscaled responses R (on unit-mean responses it would equal COV + 1)
  COV  = <(r_pre - <r_pre>)(r_post - <r_post>)>
  BCM  = <r_pre r_post (r_post - theta_post)>, theta_post = <r_post^2>   (the rate limit of the triplet STDP rule on v15)
  ASYM = <r_pre(t) r_post(t+1)> - <r_pre(t+1) r_post(t)>                  (temporal order; secondary)
Each rule predictor enters rank-transformed to normal scores (products of rates are heavy-tailed); the three Ding et al.
  terms enter z-scored as in their code.  Model M0 (Ding et al.'s, as fixed effects): n_synapses ~ Poisson, log rate = alpha_pre + b . [sig_corr, feature similarity,
  RF distance] + log(dend_len), pairs with dend_len > 0.  M_rule = M0 + the postsynaptic cell's mean of the predictor over
  its candidate partners + the pair's predictor; the test is on the pair term, so a property of the postsynaptic cell alone
  (its sparseness, say) cannot pass for a rule.  Responses are the digital twin's, as in Ding et al.'s in-silico analyses.
Pre-registered decision (primary rule: BCM):
  GO if  (a) the likelihood-ratio test of M_rule against M0 gives p < 0.01 with a positive coefficient,
         (b) M_rule's held-out Poisson deviance is lower on at least 4 of 5 folds (folds split by postsynaptic cell),
         (c) on connected pairs, log mean cleft volume ~ alpha_pre + the same terms + BCM gives a positive BCM coefficient
             with p < 0.01.
         (d) with COV already in the model, BCM still adds with p < 0.01 (likelihood ratio) and a positive cleft-volume
             coefficient with p < 0.01, so the signature is the rule's and not covariance's.
  Otherwise NO GO: response correlation already explains what the rule would, and candidate B closes at stage 1.
HEBB, COV and ASYM are reported with the same tests and do not change the decision."""
import sys, json, numpy as np
from scipy import stats

BASE = ['in_silico_sig_corr_cvt', 'readout_similarity_cvt', 'readout_location_distance_cvt']

def rule_predictors(R):
    """R: cells x time, nonnegative.  Returns per-cell quantities so pair values are cheap."""
    R = np.asarray(R, float); R = np.clip(R, 0, None); m = R.mean(1, keepdims=True); m[m == 0] = 1.0
    return R / m

def rz(v):
    """Rank-based inverse-normal transform: the rule predictors are products of rates with heavy tails."""
    return stats.norm.ppf((stats.rankdata(v) - 0.5) / len(v))

def pair_values(Rn, i, j, Rraw=None):
    """Rule predictors for pairs (i[k] pre, j[k] post), in chunks so memory stays bounded for long responses."""
    T = Rn.shape[1]; th_all = (Rn * Rn).mean(1); mu_all = Rn.mean(1)
    out = {k: np.empty(len(i)) for k in ('HEBB', 'COV', 'BCM', 'ASYM')}
    step = max(16, int(2e7 // max(T, 1)))
    for s0 in range(0, len(i), step):
        ii, jj = i[s0:s0 + step], j[s0:s0 + step]; a, b = Rn[ii], Rn[jj]; sl = slice(s0, s0 + len(ii))
        out['HEBB'][sl] = (Rraw[ii] * Rraw[jj]).mean(1) if Rraw is not None else (a * b).mean(1)
        out['COV'][sl] = (a * b).mean(1) - mu_all[ii] * mu_all[jj]
        out['BCM'][sl] = (a * b * (b - th_all[jj][:, None])).mean(1)
        out['ASYM'][sl] = (a[:, :-1] * b[:, 1:]).mean(1) - (a[:, 1:] * b[:, :-1]).mean(1)
    return out

def poisson_fe(y, X, g, off, iters=100):
    """Poisson GLM with one intercept per group g (profiled out in closed form) and slopes b, Newton with step halving.
    Returns b, se, loglik (log y! omitted: it cancels in the LR test), group intercepts."""
    G = g.max() + 1; ysum = np.bincount(g, y, G)
    def prof(b):
        eta = X @ b + off; m = eta.max(); msum = np.bincount(g, np.exp(eta - m), G)
        a = np.where(ysum > 0, np.log(np.maximum(ysum, 1e-300)) - np.log(np.maximum(msum, 1e-300)) - m, -np.inf)
        mu = np.where(ysum[g] > 0, np.exp(eta + np.where(np.isfinite(a), a, 0)[g]), 0.0)
        ll = float(np.sum(np.where(y > 0, y * np.log(np.maximum(mu, 1e-300)), 0) - mu))
        return ll, mu, np.where(np.isfinite(a), a, -30.0)
    def derivs(mu):
        den = np.maximum(np.bincount(g, mu, G), 1e-300)
        Xc = X - (np.stack([np.bincount(g, mu * X[:, k], G) for k in range(X.shape[1])], 1) / den[:, None])[g]
        return X.T @ (y - mu), (Xc * mu[:, None]).T @ Xc
    b = np.zeros(X.shape[1]); ll, mu, a = prof(b)
    for _ in range(iters):
        grad, H = derivs(mu); step = np.linalg.solve(H + 1e-9 * np.eye(len(b)), grad); t = 1.0
        while t > 1e-6:
            ll2, mu2, a2 = prof(b + t * step)
            if ll2 >= ll - 1e-9: break
            t /= 2
        b = b + t * step; done = abs(ll2 - ll) < 1e-9 * max(1.0, abs(ll)); ll, mu, a = ll2, mu2, a2
        if done: break
    _, H = derivs(mu)
    return b, np.sqrt(np.diag(np.linalg.pinv(H))), ll, a

def heldout_dev(y, X, g, off, post, k=5, seed=0):
    ids = np.unique(post); rng = np.random.default_rng(seed); rng.shuffle(ids); fold = {p: f for f, p in enumerate(np.array_split(ids, k)) for p in p}
    f = np.array([fold[p] for p in post]); out = []
    for kk in range(k):
        tr, te = f != kk, f == kk
        b, _, _, a = poisson_fe(y[tr], X[tr], g[tr], off[tr])
        mu = np.maximum(np.exp(X[te] @ b + off[te] + a[g[te]]), 1e-12); yy = y[te]
        out.append(float(2 * np.sum(np.where(yy > 0, yy * np.log(np.maximum(yy, 1e-300) / mu), 0) - (yy - mu))))
    return out

def ols_fe(y, X, g):
    G = g.max() + 1; n = np.bincount(g, minlength=G).astype(float); n[n == 0] = 1
    dm = lambda v: v - (np.bincount(g, v, G) / n)[g]
    Xd = np.stack([dm(X[:, k]) for k in range(X.shape[1])], 1); yd = dm(y)
    b, *_ = np.linalg.lstsq(Xd, yd, rcond=None); r = yd - Xd @ b
    dof = len(y) - X.shape[1] - len(np.unique(g)); s2 = r @ r / dof
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(Xd.T @ Xd))); t = b / se
    return b, se, 2 * stats.t.sf(np.abs(t), dof)

def analyse(E, Rn, pre_idx, post_idx, Rraw=None):
    keep = E['dend_len'].to_numpy() > 0
    E = E[keep]; pre_idx, post_idx = pre_idx[keep], post_idx[keep]
    pv = pair_values(Rn, pre_idx, post_idx, Rraw)
    z = lambda v: (v - v.mean()) / (v.std() if v.std() > 0 else 1.0)
    Xb = np.stack([z(E[c].to_numpy(float)) for c in BASE], 1)
    y = E['n_synapses'].to_numpy(float); off = np.log(E['dend_len'].to_numpy(float))
    _, g = np.unique(E['pre_nucleus_id'].to_numpy(), return_inverse=True); post = E['post_nucleus_id'].to_numpy()
    b0, se0, ll0, _ = poisson_fe(y, Xb, g, off); dev0 = heldout_dev(y, Xb, g, off, post)
    con = y > 0; ys = np.log(E['synapse_size'].to_numpy(float)[con] / y[con])
    res = {'n_pairs': int(len(y)), 'n_connected_pairs': int(con.sum()), 'n_pre': int(g.max() + 1), 'n_synapses': int(y.sum()),
           'n_post': int(len(np.unique(post))), 'version': 'v3 (pair-term test against M0 + the postsynaptic mean)',
           'M0': {'coef': dict(zip(BASE, b0.tolist())), 'se': dict(zip(BASE, se0.tolist())), 'heldout_dev': dev0}, 'rules': {}}
    _, pg = np.unique(post, return_inverse=True)
    pm = lambda v: (np.bincount(pg, v) / np.bincount(pg))[pg]          # the postsynaptic cell's mean over its candidate partners
    for name, v in pv.items():
        # v3 correction: the test is on the pair term, as the pre-registration states, so the reference model already holds
        # the postsynaptic cell's mean (v2 compared against M0, so its LR test and held-out deviance also credited the cell
        # term, with one degree of freedom for two added terms)
        Xp = np.column_stack([Xb, rz(pm(v))]); _, _, llp, _ = poisson_fe(y, Xp, g, off); devp = heldout_dev(y, Xp, g, off, post)
        X = np.column_stack([Xp, rz(v)])                                  # pair term last; the cell term absorbs post-cell properties
        b, se, ll, _ = poisson_fe(y, X, g, off); lr = 2 * (ll - llp); p_lr = float(stats.chi2.sf(max(lr, 0), 1))
        dev = heldout_dev(y, X, g, off, post); better = int(sum(d1 < d0 for d1, d0 in zip(dev, devp)))
        lr_v2 = 2 * (ll - ll0); p_lr_v2 = float(stats.chi2.sf(max(lr_v2, 0), 1)); better_v2 = int(sum(d1 < d0 for d1, d0 in zip(dev, dev0)))
        bs, ses, ps = ols_fe(ys, X[con], g[con])
        r = {'coef': float(b[-1]), 'se': float(se[-1]), 'lr_p': p_lr, 'wald_p': float(2 * stats.norm.sf(abs(b[-1] / se[-1]))),
             'heldout_dev': dev, 'heldout_dev_reference': devp, 'folds_better': better, 'v2_lr_p_against_M0': p_lr_v2, 'v2_folds_better_than_M0': better_v2,
             'size_coef': float(bs[-1]), 'size_se': float(ses[-1]), 'size_p': float(ps[-1]),
             'corr_with_sig_corr': float(np.corrcoef(v, E[BASE[0]].to_numpy(float))[0, 1])}
        r['pass'] = bool(r['coef'] > 0 and p_lr < 0.01 and better >= 4 and r['size_coef'] > 0 and r['size_p'] < 0.01)
        res['rules'][name] = r
    # (d) specificity: BCM must add to a model that already holds COV
    Xc = np.column_stack([Xb, rz(pm(pv['COV'])), rz(pm(pv['BCM'])), rz(pv['COV'])]); _, _, llc, _ = poisson_fe(y, Xc, g, off)
    Xcb = np.column_stack([Xc, rz(pv['BCM'])]); bcb, secb, llcb, _ = poisson_fe(y, Xcb, g, off)
    bs2, _, ps2 = ols_fe(ys, Xcb[con], g[con])
    res['BCM_beyond_COV'] = {'coef': float(bcb[-1]), 'se': float(secb[-1]), 'lr_p': float(stats.chi2.sf(max(2 * (llcb - llc), 0), 1)),
                             'size_coef': float(bs2[-1]), 'size_p': float(ps2[-1])}
    sp = res['BCM_beyond_COV']; sp['pass'] = bool(sp['coef'] > 0 and sp['lr_p'] < 0.01 and sp['size_coef'] > 0 and sp['size_p'] < 0.01)
    res['decision'] = 'GO' if (res['rules']['BCM']['pass'] and sp['pass']) else 'NO GO'
    return res

def load_real(d):
    import pandas as pd
    N = pd.read_pickle(f'{d}/node_data_v1.pkl'); E = pd.read_pickle(f'{d}/edge_data_v1.pkl')
    need_e = ['pre_nucleus_id', 'post_nucleus_id', 'n_synapses', 'synapse_size', 'dend_len'] + BASE
    miss = [c for c in need_e if c not in E.columns] + [c for c in ('nucleus_id', 'in_silico_resp') if c not in N.columns]
    if miss: sys.exit(f'columns missing: {miss}; columns present: edge {list(E.columns)}, node {list(N.columns)}')
    R = np.vstack([np.asarray(x, float).ravel() for x in N['in_silico_resp'].to_numpy()])
    pos = {n: k for k, n in enumerate(N['nucleus_id'].to_numpy())}
    E = E[E['pre_nucleus_id'].isin(pos) & E['post_nucleus_id'].isin(pos)].dropna(subset=need_e)
    return E, rule_predictors(R), np.array([pos[n] for n in E['pre_nucleus_id']]), np.array([pos[n] for n in E['post_nucleus_id']]), np.clip(R, 0, None)

def load_synthetic(kind, seed=1):
    """Known ground truth: 'bcm' plants a BCM effect on top of correlation, 'cov' a covariance effect, 'none' correlation only."""
    import pandas as pd
    rng = np.random.default_rng(seed); C, T, P = 1200, 600, 60
    lat = rng.standard_normal((8, T)); W = rng.standard_normal((C, 8)) * rng.uniform(0.2, 1.5, (C, 1))
    R = np.exp(0.6 * (W @ lat) / np.sqrt(8) + rng.standard_normal((C, T)) * 0.5)
    Rn = rule_predictors(R); pre = np.repeat(np.arange(P), C - P); post = np.tile(np.arange(P, C), P)
    pv = pair_values(Rn, pre, post, R); sc = np.array([np.corrcoef(Rn[i], Rn[j])[0, 1] for i, j in zip(pre, post)])
    z = lambda v: (v - v.mean()) / v.std(); dl = rng.gamma(1.0, 30.0, len(pre)) * (rng.random(len(pre)) < 0.6)
    eta = -4.0 + 0.3 * z(sc) + {'bcm': 0.25 * rz(pv['BCM']), 'cov': 0.25 * rz(pv['COV'])}.get(kind, 0) + rng.standard_normal(P)[pre] * 0.3
    ns = rng.poisson(np.exp(eta) * dl)
    size = np.where(ns > 0, ns * np.exp(0.1 * z(sc) + {'bcm': 0.15 * rz(pv['BCM']), 'cov': 0.15 * rz(pv['COV'])}.get(kind, 0) + rng.standard_normal(len(pre)) * 0.5), 0)
    E = pd.DataFrame({'pre_nucleus_id': pre, 'post_nucleus_id': post, 'n_synapses': ns, 'synapse_size': size, 'dend_len': dl,
                      'in_silico_sig_corr_cvt': sc, 'readout_similarity_cvt': sc + rng.standard_normal(len(pre)) * 0.3,
                      'readout_location_distance_cvt': rng.random(len(pre))})
    return E, Rn, pre, post, R

if __name__ == '__main__':
    if sys.argv[1] == '--synthetic': E, Rn, i, j, R = load_synthetic(sys.argv[2]); out = sys.argv[3]
    else: E, Rn, i, j, R = load_real(sys.argv[1]); out = sys.argv[2]
    res = analyse(E, Rn, i, j, R); json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps({'decision': res['decision'], 'BCM_beyond_COV': res['BCM_beyond_COV'], 'n_pairs': res['n_pairs'], 'n_pre': res['n_pre'],
                      'n_connected_pairs': res['n_connected_pairs'], 'n_synapses': res['n_synapses'], 'n_post': res['n_post'],
                      **{k: {q: (float('%.4g' % v[q]) if isinstance(v[q], float) else v[q]) for q in ('coef', 'se', 'lr_p', 'wald_p', 'folds_better', 'size_coef', 'size_p', 'pass', 'v2_lr_p_against_M0', 'v2_folds_better_than_M0')}
                         for k, v in res['rules'].items()}}, indent=1))

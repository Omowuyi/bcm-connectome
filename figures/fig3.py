"""Fig. 3: axon routing does not follow the sliding threshold. a, 3D: where the axon travels along the dendrite (co-travel) and where it places
synapses, on the Fig. 1 pair. b, identifiability of the geometric test. c, the two outcomes under the five conditions.
d, raw co-travel length and e, raw synapses per micrometre of co-travel by BCM decile within matched strata. f, raw binned means."""
import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'); os.makedirs(OUT, exist_ok=True)

import json, sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.spatial import KDTree
from scipy import stats
S = json.load(open(os.path.join(RESULTS, 'cotravel', 'cotravel_sim.json')))['results']
R = json.load(open(os.path.join(RESULTS, 'cotravel', 'cotravel_real.json')))['real']
Cf = json.load(open(os.path.join(RESULTS, 'confirm', 'confirm_real.json')))['real']
RD = json.load(open(os.path.join(RESULTS, 'fig4', 'rawdep.json')))
# ---- skeletons of the Fig. 1 pair, co-travel recomputed with the pipeline's geometry
E = os.path.join(RESULTS, 'fig1_export') + os.sep; J = json.load(open(E + 'fig1a.json'))
za = np.load(E + '%d.npz' % J['pre_root']); zd = np.load(E + '%d.npz' % J['post_root']); um = 1e-3
def parts(z, labels):
    V = z['vertices'].astype(float) * um; Ed = z['edges'].astype(int); comp = z['compartment']
    keep = np.isin(comp, labels); Ed = Ed[keep[Ed[:, 0]] & keep[Ed[:, 1]]]; return V, Ed
aV, aE = parts(za, (2,)); dV, dE = parts(zd, (3, 4))
def disc(V, Ed, mx=1.0):
    a, b = V[Ed[:, 0]], V[Ed[:, 1]]; n = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / mx).astype(int), 1); P = [V]
    for k in range(1, n.max()):
        sel = n > k; P.append(a[sel] + (b[sel] - a[sel]) * (k / n[sel])[:, None])
    return np.vstack(P)
aP = disc(aV, aE); dP = disc(dV, dE); hits = KDTree(dP).query_ball_point(aP, r=5.0)
pz = np.array(sorted({j for h in hits for j in h})); prox = dP[pz]
m = np.zeros(len(dV), bool); m[KDTree(dV).query(prox)[1]] = True; proxE = dE[m[dE[:, 0]] | m[dE[:, 1]]]
syn = pd.read_csv(E + 'synapses.csv')[['x', 'y', 'z']].to_numpy(float) * um
# the axonal vertices that take part in a proximity (the axon's side of the co-travel)
ah = np.array([k for k, h in enumerate(hits) if h]); aprox = aP[ah]
fig = figure(180, 170)
# ---- a: 3D close-up of the co-travel region
ax = fig.add_axes([0.0, 0.66, 0.42, 0.33], projection='3d'); ax.set_proj_type('ortho')
half = 45.0
# the 90-um cube placed so that all three synapses of the pair lie inside it (5 um from every face) and, among such
# placements on a 1-um grid, the one holding the most co-travel points (ties: nearest the co-travel centre)
lo_s, hi_s = syn.min(0), syn.max(0); assert np.all(hi_s - lo_s <= 2 * (half - 5)), 'the synapses do not fit in the cube'
cand = [np.arange(np.ceil(hi_s[k] - half + 5), np.floor(lo_s[k] + half - 5) + 1) for k in range(3)]
G = np.stack(np.meshgrid(*cand, indexing='ij'), -1).reshape(-1, 3); pm = prox.mean(0)
score = np.array([np.all(np.abs(aP[ah] - g) <= half, axis=1).sum() for g in G]); best = np.flatnonzero(score == score.max())
c0 = G[best[np.argmin(np.linalg.norm(G[best] - pm, axis=1))]].astype(float)
def segs(V, Ed): return np.stack([V[Ed[:, 0]], V[Ed[:, 1]]], 1)
def inbox(V): return np.all(np.abs(V - c0) <= half, axis=1)
def clipbox(s):
    # every segment cut at the faces of the cube shown (Liang-Barsky), so nothing is drawn outside the axes' box
    lo, hi = c0 - half, c0 + half; p, d = s[:, 0], s[:, 1] - s[:, 0]; t0 = np.zeros(len(s)); t1 = np.ones(len(s)); ok = np.ones(len(s), bool)
    for k in range(3):
        dk = d[:, k]; z = dk == 0
        ok &= ~(z & ((p[:, k] < lo[k]) | (p[:, k] > hi[k])))
        with np.errstate(divide='ignore', invalid='ignore'):
            ta = (lo[k] - p[:, k]) / dk; tb = (hi[k] - p[:, k]) / dk
        tmin = np.where(z, -np.inf, np.minimum(ta, tb)); tmax = np.where(z, np.inf, np.maximum(ta, tb))
        t0 = np.maximum(t0, tmin); t1 = np.minimum(t1, tmax)
    ok &= t0 <= t1
    return np.stack([p + t0[:, None] * d, p + t1[:, None] * d], 1)[ok]
def add(V, Ed, color, lw, alpha):
    s = clipbox(segs(V, Ed)); ax.add_collection3d(Line3DCollection(s[:, :, [0, 2, 1]], colors=color, linewidths=lw, alpha=alpha))
add(dV, dE, C['dend'], 0.6, 0.8); add(aV, aE, C['axon'], 0.6, 0.9); add(dV, proxE, C['prox'], 2.2, 1.0)
ia = inbox(aprox); isy = inbox(syn); print('fig3 a: %d of %d co-travel points and %d of %d synapses inside the cube shown' % (ia.sum(), len(aprox), isy.sum(), len(syn)))
ax.scatter(aprox[ia, 0], aprox[ia, 2], aprox[ia, 1], s=1.2, color=C['axon'], alpha=0.6, depthshade=False)
ax.scatter(syn[isy, 0], syn[isy, 2], syn[isy, 1], s=22, color=C['syn'], depthshade=False, zorder=10, edgecolor='k', linewidth=0.3)
for i in range(3): ax.set_xlim(c0[0] - half, c0[0] + half) if i == 0 else None
ax.set_ylim(c0[2] - half, c0[2] + half); ax.set_zlim(c0[1] + half, c0[1] - half); ax.view_init(elev=18, azim=-55)
ax.set_xlabel('x (µm)', labelpad=-6); ax.set_ylabel('z (µm)', labelpad=-6); ax.set_zlabel('Depth (µm)', labelpad=-6)
from matplotlib.ticker import MultipleLocator; ax.xaxis.set_major_locator(MultipleLocator(20)); ax.yaxis.set_major_locator(MultipleLocator(20)); ax.zaxis.set_major_locator(MultipleLocator(20))
ax.tick_params(labelsize=5, pad=-3); ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False; ax.grid(False)
label(fig, 2, 4, 'a')
# ---- b: identifiability of the geometric test
ax = panel(fig, 92, 8, 40, 42); Ds = sorted(set(r['D'] for r in S))
for rule in ['BCM', 'COV', 'HEBB', 'COVHEBB', 'NONE']:
    ax.plot(Ds, [np.mean([r['go_tight'] for r in S if r['rule'] == rule and r['D'] == d]) for d in Ds], '-o', ms=2.2, color=C[rule], label=NAME[rule], lw=1 if rule == 'BCM' else 0.7)
ax.axhline(0.9, color=C['ink'], lw=0.5, ls=(0, (3, 2))); ax.axhline(0.05, color=C['ink'], lw=0.5, ls=(0, (3, 2)))
ax.set_xscale('log'); ax.set_xticks([0.1, 0.2, 0.5, 1]); ax.set_xticklabels(['0.1', '0.2', '0.5', '1']); ax.set_xlabel('Development strength of simulated cortex'); ax.set_ylabel('Fraction accepting BCM\n(geometric test)')
ax.set_ylim(-0.03, 1.05); ax.legend(frameon=False, loc='center right', handlelength=1.5, fontsize=5.2); label(fig, 82, 4, 'b')
# ---- c: the two outcomes under the five conditions
ax2 = panel(fig, 154, 8, 24, 42)
conds = [('coef', 'p_a', 'BCM alone'), ('coef_d', 'p_d', 'Beyond cov.'), ('coef_e', 'p_e', 'Beyond Hebb.'), ('coef_f', 'p_f', 'Beyond both'), ('coef_g', 'p_g', 'Beyond sat. sum')]
yy = np.arange(5)[::-1]
for off, r, col, lab in [(0.18, Cf, C['BCM'], 'synapse count'), (-0.18, R, C['prox'], 'co-travel length')]:
    v = [r[c] for c, _, _ in conds]; e = [1.96 * (r['se'] if (c == 'coef' and 'se' in r) else abs(r[c]) / stats.norm.isf(r[p] / 2)) for c, p, _ in conds]
    ax2.errorbar(v, yy + off, xerr=e, fmt='o', ms=2.6, color=col, elinewidth=0.7, capsize=1.2, label=lab)
ax2.axvline(0, color=C['ink'], lw=0.5); ax2.set_yticks(yy); ax2.set_yticklabels([l for _, _, l in conds], fontsize=5.5); ax2.set_xlim(-0.05, 0.13)
ax2.set_xlabel('BCM coefficient\n(blue, synapse count;\norange, co-travel length)'); label(fig, 136, 4, 'c')
# ---- d, e: raw co-travel and raw synapses per micrometre by BCM decile within matched strata
d = np.arange(1, 11)
for k, x0, lab, letter in [('dend', 14, 'Co-travel length per pair,\nrelative to matched pairs', 'd'), ('perum', 76, 'Synapses per µm of co-travel,\nrelative to matched pairs', 'e')]:
    ax = panel(fig, x0, 70, 44, 40); r = np.array(RD[k]['ratio']); lo = np.array(RD[k]['lo']); hi = np.array(RD[k]['hi'])
    ax.axhline(1, color=C['ink'], lw=0.5, ls=(0, (3, 2))); ax.errorbar(d, r, yerr=[r - lo, hi - r], fmt='o', ms=2.6, color=C['prox'] if k == 'dend' else C['BCM'], elinewidth=0.7, capsize=1.2)
    ax.set_xticks(d); ax.set_xlabel('Decile of BCM drive within matched cell'); ax.set_ylabel(lab); ax.set_ylim(0.84, 1.12); label(fig, x0 - 12, 66, letter)
# ---- f: raw binned means against the rank-normal BCM drive: co-travel length and connection probability
ax = panel(fig, 136, 70, 32, 40); mid = np.array(RD['bins']['mid'])
v = np.array(RD['bins']['dend']) / 1000; se = np.array(RD['bins']['dend_se']) / 1000
ax.errorbar(mid, v, yerr=1.96 * se, fmt='o', ms=2.3, color=C['prox'], elinewidth=0.6, capsize=1); ax.set_xlabel('BCM drive (rank-normal)'); ax.set_ylabel('Co-travel length (µm)', color=C['prox'])
ax.tick_params(axis='y', colors=C['prox'])
axb = ax.twinx(); v2 = np.array(RD['bins']['conn']); se2 = np.array(RD['bins']['conn_se'])
axb.errorbar(mid, v2, yerr=1.96 * se2, fmt='s', ms=2.3, color=C['BCM'], elinewidth=0.6, capsize=1); axb.set_ylabel('Probability of connection', color=C['BCM']); axb.tick_params(axis='y', colors=C['BCM']); axb.spines['top'].set_visible(False); axb.spines['right'].set_visible(True); axb.spines['right'].set_color(C['BCM']); ax.spines['left'].set_color(C['prox'])
label(fig, 124, 66, 'f')
# ---- g: the sign summary: coefficients of the two outcomes, full table and excitatory-only targets
RB = json.load(open(os.path.join(RESULTS, 'robust', 'robust_exc.json'))); RBx = {r['variant']: r['real'] for r in RB}
ax = panel(fig, 60, 124, 116, 36)
rows = [('Synapse count, all targets', Cf, C['BCM']), ('Synapse count, excitatory targets', RBx['exc_only'], C['BCM']), ('Co-travel length, all targets', R, C['prox']), ('Co-travel length, excitatory targets', RBx['exc_only_cotravel'], C['prox'])]
mk = ['o', 's', '^', 'D', 'v']
for i, (nm, r, col) in enumerate(rows):
    for j, (c, p, _) in enumerate(conds):
        e = 1.96 * (r['se'] if (c == 'coef' and 'se' in r) else abs(r[c]) / stats.norm.isf(r[p] / 2))
        ax.errorbar(r[c], len(rows) - 1 - i + (2 - j) * 0.14, xerr=e, fmt=mk[j], ms=2.4, color=col, mec='none', elinewidth=0.5, capsize=0.8)
for j, (_, _, nm) in enumerate(conds): ax.plot([], [], mk[j], color=C['ink'], ms=2.4, mec='none', label=nm)
ax.axvline(0, color=C['ink'], lw=0.5); ax.set_yticks(range(len(rows))[::-1]); ax.set_yticklabels([nm for nm, _, _ in rows], fontsize=5.5); ax.set_xlabel('BCM coefficient (95% interval)')
ax.set_xlim(-0.05, 0.12); ax.set_ylim(-0.6, len(rows) - 0.4); ax.legend(frameon=False, fontsize=5.2, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.12), handletextpad=0.3, columnspacing=1.0); label(fig, 2, 122, 'g')
save(fig, os.path.join(OUT, 'fig3'))

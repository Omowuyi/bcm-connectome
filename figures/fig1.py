"""Fig. 1: the pair in the volume (3D, real skeletons), close-up, the two neurons' real responses and drives, the two datasets."""
import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'); os.makedirs(OUT, exist_ok=True)

import json, sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
import matplotlib.ticker
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.spatial import KDTree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'kits', 'natc_robust_kit')); import mic_stage1 as m1
E = os.path.join(RESULTS, 'fig1_export') + os.sep; J = json.load(open(E + 'fig1a.json'))
za = np.load(E + '%d.npz' % J['pre_root']); zd = np.load(E + '%d.npz' % J['post_root'])
N = pd.read_csv(E + 'ding_nodes.csv'); um = 1e-3
def parts(z, labels):
    V = z['vertices'].astype(float) * um; Ed = z['edges'].astype(int); comp = z['compartment']
    keep = np.isin(comp, labels); Ed = Ed[keep[Ed[:, 0]] & keep[Ed[:, 1]]]; return V, Ed
aV, aE = parts(za, (2,)); dV, dE = parts(zd, (3, 4)); aAll, aEall = parts(za, (1, 2, 3)); 
# proximity (the pipeline's geometry, on the cached skeleton edges subdivided to 1 um as in the kit)
def disc(V, Ed, mx=1.0):
    a, b = V[Ed[:, 0]], V[Ed[:, 1]]; n = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / mx).astype(int), 1); P = [V]
    for k in range(1, n.max()):
        sel = n > k; P.append(a[sel] + (b[sel] - a[sel]) * (k / n[sel])[:, None])
    return np.vstack(P)
aP = disc(aV, aE); dP = disc(dV, dE); hits = KDTree(dP).query_ball_point(aP, r=5.0)
pz = np.array(sorted({j for h in hits for j in h})); prox = dP[pz]
m = np.zeros(len(dV), bool); m[KDTree(dV).query(prox)[1]] = True; proxE = dE[m[dE[:, 0]] | m[dE[:, 1]]]
syn = None
if os.path.exists(E + 'synapses.csv'):
    S = pd.read_csv(E + 'synapses.csv'); syn = S[['x', 'y', 'z']].to_numpy(float) * um
soma = N.set_index('nucleus_id').loc[[J['pre_nucleus'], J['post_nucleus']], ['nucleus_x', 'nucleus_y', 'nucleus_z']].to_numpy(float) * um
L23top, b1, b2, L5bot = 381, 566, 679, 859
fig = figure(180, 170)
# a: the pair in the column, 3D
ax = fig.add_axes([-0.02, 0.576, 0.60, 0.435], projection='3d'); ax.set_proj_type('ortho')
def segs(V, Ed): return np.stack([V[Ed[:, 0]], V[Ed[:, 1]]], 1)
def add(V, Ed, color, lw, alpha):
    s = segs(V, Ed); ax.add_collection3d(Line3DCollection(s[:, :, [0, 2, 1]], colors=color, linewidths=lw, alpha=alpha))
add(dV, dE, C['dend'], 0.5, 0.9); add(aV, aE, C['axon'], 0.5, 0.8); add(dV, proxE, C['prox'], 1.8, 1.0)
for k, (p, c) in enumerate(zip(soma, [C['axon'], C['dend']])): ax.scatter([p[0]], [p[2]], [p[1]], s=28, color=c, depthshade=False, edgecolor='k', linewidth=0.3)
if syn is not None: ax.scatter(syn[:, 0], syn[:, 2], syn[:, 1], s=14, color=C['syn'], depthshade=False, zorder=10)
x0, x1 = 280, 1220; z0, z1 = 580, 1110
for yb, name in [(L23top, 'L1 | L2/3'), (b1, 'L2/3 | L4'), (b2, 'L4 | L5'), (L5bot, 'L5 | L6')]:
    X, Z = np.meshgrid([x0, x1], [z0, z1]); ax.plot_surface(X, Z, np.full_like(X, yb, dtype=float), color=C['light'], alpha=0.25, linewidth=0, shade=False)
    pass
for yb, name in [((L23top + b1) / 2, 'L2/3'), ((b1 + b2) / 2, 'L4'), ((b2 + L5bot) / 2, 'L5')]: ax.text(x1 + 10, z0, yb, name, fontsize=6, color=C['ink'], va='center')
ax.set_xlim(x0, x1); ax.set_ylim(z0, z1); ax.set_zlim(L5bot + 40, L23top - 40); ax.set_box_aspect((x1 - x0, z1 - z0, (L5bot - L23top + 80)))
ax.view_init(elev=18, azim=-62); ax.set_axis_off()
ax.plot([x0 + 30, x0 + 130], [z0 + 10, z0 + 10], [L5bot + 30, L5bot + 30], color=C['ink'], lw=1.2); ax.text(x0 + 30, z0 + 10, L5bot + 95, '100 µm', fontsize=5.5)
label(fig, 3, 4, 'a')
fig.text(0.04, 0.982, 'Axon (presynaptic, L2/3)', fontsize=6, color=C['axon'], va='top'); fig.text(0.04, 0.966, 'Dendrite (postsynaptic, L5)', fontsize=6, color=C['dend'], va='top'); fig.text(0.04, 0.951, 'Dendrite within 5 µm of the axon', fontsize=6, color=C['prox'], va='top'); fig.text(0.04, 0.935, 'Synapses of the pair', fontsize=6, color=C['syn'], va='top')
# b: close-up around the proximity, 3D
ax2 = fig.add_axes([0.58, 0.588, 0.42, 0.40], projection='3d'); ax2.set_proj_type('ortho')
cen = (syn.mean(0) if syn is not None else prox.mean(0)); w = 30
def add2(V, Ed, color, lw, alpha):
    s = segs(V, Ed); keep = np.all(np.abs(s[:, :, :] - cen) < w * 1.4, axis=(1, 2)); ax2.add_collection3d(Line3DCollection(s[keep][:, :, [0, 2, 1]], colors=color, linewidths=lw, alpha=alpha))
add2(dV, dE, C['dend'], 1.2, 0.9); add2(aV, aE, C['axon'], 1.2, 0.9); add2(dV, proxE, C['prox'], 3.0, 1.0)
if syn is not None: ax2.scatter(syn[:, 0], syn[:, 2], syn[:, 1], s=40, color=C['syn'], depthshade=False, edgecolor='k', linewidth=0.3)
ax2.set_xlim(cen[0] - w, cen[0] + w); ax2.set_ylim(cen[2] - w, cen[2] + w); ax2.set_zlim(cen[1] + w, cen[1] - w); ax2.set_box_aspect((1, 1, 1)); ax2.view_init(elev=22, azim=-50); ax2.set_axis_off()
ax2.plot([cen[0] - w + 3, cen[0] - w + 13], [cen[2] - w + 3] * 2, [cen[1] + w - 3] * 2, color=C['ink'], lw=1.2); ax2.text(cen[0] - w + 3, cen[2] - w + 3, cen[1] + w - 6, '10 µm', fontsize=5.5)
label(fig, 104, 4, 'b')
# c: the two neurons' real digital-twin responses and the drives
Nn = pd.read_pickle(os.path.join(DATA, 'pairs', 'node_data_new.pkl')); Rp = np.asarray(Nn.set_index('nucleus_id').loc[J['pre_nucleus'], 'in_silico_resp'], float).ravel(); Rq = np.asarray(Nn.set_index('nucleus_id').loc[J['post_nucleus'], 'in_silico_resp'], float).ravel()
Rp, Rq = np.clip(Rp, 0, None), np.clip(Rq, 0, None); a = Rp / Rp.mean(); b = Rq / Rq.mean(); th = (b ** 2).mean()
T = slice(0, 400); t = np.arange(len(a))[T]
axc = panel(fig, 14, 76, 92, 10); axc.plot(t, a[T], color=C['axon'], lw=0.6); axc.set_ylabel('pre', fontsize=6); axc.set_xticks([]); axc.spines['bottom'].set_visible(False)
axd = panel(fig, 14, 88, 92, 10); axd.plot(t, b[T], color=C['ink'], lw=0.6); axd.axhline(th, color=C['prox'], lw=0.8, ls=(0, (3, 2))); axd.set_ylabel('post', fontsize=6); axd.set_xticks([]); axd.spines['bottom'].set_visible(False)
axd.annotate('θ', xy=(1.0, th), xycoords=('axes fraction', 'data'), xytext=(3, 0), textcoords='offset points', fontsize=6, color=C['prox'], va='center', ha='left', annotation_clip=False)
axe = panel(fig, 14, 100, 92, 11); prod = a * b * (b - th); axe.plot(t, prod[T], color=C['BCM'], lw=0.6); axe.axhline(0, color=C['ink'], lw=0.4); axe.set_ylabel('pre × post ×\n(post − θ)', fontsize=6); axe.set_xlabel('Stimulus bin (first 400 of 4,999 in the session)')
for axx in (axc, axd, axe): axx.tick_params(labelsize=5)
label(fig, 3, 73, 'c')
axe.text(0.02, 0.95, 'BCM drive of the pair = session mean = %.3f' % prod.mean(), fontsize=5.5, transform=axe.transAxes, ha='left', va='top', color=C['BCM'])
# d: the two datasets
axf = panel(fig, 122, 128, 56, 36); axf.set_axis_off()
sets = [('Published set', 148, 295371, None, None, 'test built and diagnosed here'), ('Held-out set', 749, 2597228, 81277, 89896, 'pre-registered confirmation')]
for k, (nm, ax_, pr, cn, sy, role) in enumerate(sets):
    y0 = 0.98 - k * 0.5; col = C['BCM'] if k else C['grey']
    axf.add_patch(plt.Rectangle((0.02, y0 - 0.44), 0.96, 0.44, fill=False, ec=col, lw=0.8, transform=axf.transAxes))
    axf.text(0.05, y0 - 0.06, nm, fontsize=6.5, fontweight='bold', transform=axf.transAxes, va='top')
    axf.text(0.05, y0 - 0.15, '%d axons · %s candidate pairs\n%s%s' % (ax_, format(pr, ','), ('%s connected · %s synapses\n' % (format(cn, ','), format(sy, ','))) if cn else '', role), fontsize=5.5, transform=axf.transAxes, va='top', linespacing=1.4)
    s = 0.28 * np.sqrt(pr / 2597228); axf.add_patch(plt.Rectangle((0.95 - s, y0 - 0.06 - s), s, s, color=col, alpha=0.5, transform=axf.transAxes, lw=0))
axf.annotate('', xy=(0.5, 0.485), xytext=(0.5, 0.535), xycoords='axes fraction', textcoords='axes fraction',   # an arrow in the gap between the boxes
             arrowprops=dict(arrowstyle='-|>', color=C['ink'], lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=0))
label(fig, 114, 127, 'g')
# d: the two sets in the volume, 3D: the 749 presynaptic somata and the 12,859 target somata of the fitted pairs
# (positive dendritic length and every covariate present, as in every fit), the Fig. 1 pair marked
Ed = pd.read_pickle(os.path.join(DATA, 'pairs', 'edge_data_new.pkl'))
Ed = Ed[(Ed['dend_len'] > 0) & Ed[['in_silico_sig_corr_cvt', 'readout_similarity_cvt', 'readout_location_distance_cvt']].notna().all(axis=1)]
pos = N.set_index('nucleus_id'); V = np.load(os.path.join(DATA, 'fig4', 'pv.npz')); pre_ids = np.unique(V['pre']); tgt_ids = np.unique(Ed['post_nucleus_id'].to_numpy())
assert len(Ed) == len(V['y']), (len(Ed), len(V['y'])); print('fig1 d: %d presynaptic, %d target somata' % (len(pre_ids), len(tgt_ids)))
Pp = pos.loc[pre_ids, ['nucleus_x', 'nucleus_y', 'nucleus_z']].to_numpy(float) * um; Pt = pos.loc[tgt_ids, ['nucleus_x', 'nucleus_y', 'nucleus_z']].to_numpy(float) * um
ax3 = fig.add_axes([0.54, 0.271, 0.48, 0.31], projection='3d'); ax3.set_proj_type('ortho')
ax3.scatter(Pt[:, 0], Pt[:, 2], Pt[:, 1], s=0.5, color=C['grey'], alpha=0.35, depthshade=False, lw=0)
ax3.scatter(Pp[:, 0], Pp[:, 2], Pp[:, 1], s=3, color=C['axon'], alpha=0.9, depthshade=False, lw=0)
ax3.scatter(soma[:, 0], soma[:, 2], soma[:, 1], s=30, color=C['syn'], depthshade=False, edgecolor='k', linewidth=0.4, zorder=10)
xa, xb = Pt[:, 0].min(), Pt[:, 0].max(); za, zb = Pt[:, 2].min(), Pt[:, 2].max()
for yb in (b1, b2):
    X, Z = np.meshgrid([xa, xb], [za, zb]); ax3.plot_surface(X, Z, np.full_like(X, yb, dtype=float), color=C['light'], alpha=0.2, linewidth=0, shade=False)
ax3.set_zlim(Pt[:, 1].max() + 20, Pt[:, 1].min() - 20); ax3.set_box_aspect((xb - xa, zb - za, Pt[:, 1].max() - Pt[:, 1].min())); ax3.view_init(elev=20, azim=-60); ax3.set_axis_off()
ax3.plot([xa, xa + 200], [za, za], [Pt[:, 1].max() + 30] * 2, color=C['ink'], lw=1.2); ax3.text(xa + 230, za, Pt[:, 1].max() + 30, '200 µm', fontsize=5.5, va='center')
label(fig, 112, 74, 'd')
# e: co-travel length distribution and connection fraction; f: synapses per connected pair
dend = V['dend'] / 1000.0; y = V['y']
axg = panel(fig, 14, 130, 40, 28); bins = np.logspace(0, 3, 31); axg.hist(dend, bins=bins, color=C['prox'], lw=0); axg.set_xscale('log'); axg.set_xlabel('Co-travel length (µm)'); axg.set_ylabel('Candidate pairs', color=C['prox']); axg.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: format(int(v), ',')))
axg2 = axg.twinx(); idx = np.clip(np.searchsorted(bins, dend) - 1, 0, 29); fr = [np.mean(y[idx == j] > 0) if (idx == j).sum() > 200 else np.nan for j in range(30)]
axg2.plot(np.sqrt(bins[:-1] * bins[1:]), fr, '-', color=C['BCM'], lw=0.9); axg2.set_ylabel('Fraction connected', color=C['BCM']); axg2.tick_params(axis='y', colors=C['BCM']); axg2.spines['top'].set_visible(False); axg2.spines['right'].set_visible(True); axg2.spines['right'].set_color(C['BCM'])
label(fig, 3, 127, 'e')
axh = panel(fig, 80, 130, 30, 28); cnt = np.bincount(y[y > 0].astype(int).clip(0, 6), minlength=7)[1:]
axh.bar(range(1, 7), cnt, color=C['syn'], lw=0); axh.set_xticks(range(1, 7)); axh.set_xticklabels(['1', '2', '3', '4', '5', '≥6']); axh.set_yscale('log'); axh.set_xlabel('Synapses per connected pair'); axh.set_ylabel('Connected pairs')
axh.text(0.97, 0.95, '%s connected pairs\n%s synapses' % (format(int((y > 0).sum()), ','), format(int(y.sum()), ',')), transform=axh.transAxes, ha='right', va='top', fontsize=5.5)
label(fig, 68, 127, 'f')
save(fig, os.path.join(OUT, 'fig1'))

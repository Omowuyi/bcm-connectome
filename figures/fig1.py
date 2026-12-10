import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
"""Fig. 1: the pair in the volume (3D, real skeletons), close-up, the two neurons' real responses and drives, the two datasets."""
import json, sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.spatial import KDTree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'kits', 'natc_robust_kit')); import mic_stage1 as m1
E = os.path.join(RESULTS, 'fig1_export') + '/'; J = json.load(open(E + 'fig1a.json'))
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
fig = figure(183, 135)
# a: the pair in the column, 3D
ax = fig.add_axes([-0.02, 0.36, 0.60, 0.66], projection='3d'); ax.set_proj_type('ortho')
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
ax.plot([x0 + 30, x0 + 130], [z0 + 10, z0 + 10], [L5bot + 30, L5bot + 30], color=C['ink'], lw=1.2); ax.text(x0 + 30, z0 + 10, L5bot + 60, '100 µm', fontsize=5.5)
label(fig, 3, 4, 'a')
fig.text(0.04, 0.965, 'Axon (presynaptic, L2/3)', fontsize=6, color=C['axon'], va='top'); fig.text(0.04, 0.945, 'Dendrite (postsynaptic, L5)', fontsize=6, color=C['dend'], va='top'); fig.text(0.04, 0.925, 'Dendrite within 5 µm of the axon', fontsize=6, color=C['prox'], va='top'); fig.text(0.04, 0.905, 'Synapses of the pair', fontsize=6, color=C['syn'], va='top')
# b: close-up around the proximity, 3D
ax2 = fig.add_axes([0.58, 0.40, 0.42, 0.56], projection='3d'); ax2.set_proj_type('ortho')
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
axc = panel(fig, 14, 84, 92, 12); axc.plot(t, a[T], color=C['axon'], lw=0.6); axc.set_ylabel('pre', fontsize=6); axc.set_xticks([]); axc.spines['bottom'].set_visible(False)
axd = panel(fig, 14, 98, 92, 12); axd.plot(t, b[T], color=C['ink'], lw=0.6); axd.axhline(np.sqrt(th), color=C['prox'], lw=0.8, ls=(0, (3, 2))); axd.set_ylabel('post', fontsize=6); axd.set_xticks([]); axd.spines['bottom'].set_visible(False)
axd.text(t[0], np.sqrt(th) * 1.9, 'sliding threshold', fontsize=5, color=C['prox'], va='bottom')
axe = panel(fig, 14, 112, 92, 13); prod = a * b * (b - th); axe.plot(t, prod[T], color=C['BCM'], lw=0.6); axe.axhline(0, color=C['ink'], lw=0.4); axe.set_ylabel('pre × post ×\n(post − θ)', fontsize=6); axe.set_xlabel('Stimulus bin (first 400 of 4,999 in the session)')
for axx in (axc, axd, axe): axx.tick_params(labelsize=5)
label(fig, 3, 80, 'c')
axe.text(0.02, 0.95, 'BCM drive of the pair = session mean = %.3f' % prod.mean(), fontsize=5.5, transform=axe.transAxes, ha='left', va='top', color=C['BCM'])
# d: the two datasets
axf = panel(fig, 118, 84, 60, 42); axf.set_axis_off()
sets = [('Published set', 148, 295371, 8128, None, 'test built and diagnosed here'), ('Held-out set', 750, 2597228, 81277, 89896, 'pre-registered confirmation')]
for k, (nm, ax_, pr, cn, sy, role) in enumerate(sets):
    y0 = 0.98 - k * 0.5; col = C['BCM'] if k else C['grey']
    axf.add_patch(plt.Rectangle((0.02, y0 - 0.44), 0.96, 0.44, fill=False, ec=col, lw=0.8, transform=axf.transAxes))
    axf.text(0.05, y0 - 0.06, nm, fontsize=6.5, fontweight='bold', transform=axf.transAxes, va='top')
    axf.text(0.05, y0 - 0.15, '%d axons · %s candidate pairs\n%s connected%s\n%s' % (ax_, format(pr, ','), format(cn, ','), (' · %s synapses' % format(sy, ',')) if sy else '', role), fontsize=5.5, transform=axf.transAxes, va='top', linespacing=1.4)
    s = 0.28 * np.sqrt(pr / 2597228); axf.add_patch(plt.Rectangle((0.95 - s, y0 - 0.06 - s), s, s, color=col, alpha=0.5, transform=axf.transAxes, lw=0))
axf.text(0.5, 0.5, '↓', fontsize=9, ha='center', va='center', transform=axf.transAxes)
label(fig, 112, 80, 'd')
save(fig, 'out/fig1')

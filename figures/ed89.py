"""Extended Data Figs 8 and 9: the raw-count dependence across the volume (3D) and by layer, area and co-travel length.
Reads ed_new.json (ed_new_data.py: descriptive, post hoc; the matched ratio of synapses per pair, top three to bottom three BCM
deciles within the 25 Hebbian x covariance strata, with bootstrap intervals over presynaptic neurons)."""
import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'); os.makedirs(OUT, exist_ok=True)

import json, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
import matplotlib.colors as mcolors
d = json.load(open(os.path.join(RESULTS, 'ed89', 'ed_new.json')))
LC = {'L2/3': '#56B4E9', 'L4': '#E69F00', 'L5': '#009E73'}
T = d['targets']; A = d['axons']
tx, ty, tz = (np.array(T[k]) for k in ('x', 'y', 'z')); tl = np.array(T['layer'])
ax_, ay_, az_ = (np.array(A[k]) for k in ('x', 'y', 'z'))
# ---------------- ED Fig. 8 ----------------
fig = figure(180, 128)
ax = fig.add_axes([-0.03, 0.36, 0.56, 0.62], projection='3d'); ax.set_proj_type('ortho')
for L in ('L2/3', 'L4', 'L5'):
    m = tl == L; ax.scatter(tx[m], tz[m], ty[m], s=0.6, color=LC[L], alpha=0.5, lw=0, depthshade=False, label='Targets in %s (%s)' % (L, format(int(m.sum()), ',')))
m = ~np.isin(tl, list(LC)); ax.scatter(tx[m], tz[m], ty[m], s=0.6, color=C['grey'], alpha=0.5, lw=0, depthshade=False, label='Targets without a layer label (%s)' % format(int(m.sum()), ','))
ax.scatter(ax_, az_, ay_, s=2.2, color=C['ink'], alpha=0.9, lw=0, depthshade=False, label='Presynaptic neurons (%d)' % len(ax_))
xa, xb, za, zb = tx.min(), tx.max(), tz.min(), tz.max(); ya, yb = ty.min(), ty.max()
ax.set_xlim(xa, xb); ax.set_ylim(za, zb); ax.set_zlim(yb + 20, ya - 20); ax.set_box_aspect((xb - xa, zb - za, yb - ya + 40)); ax.view_init(elev=18, azim=-60); ax.set_axis_off()
ax.plot([xa, xa + 200], [za, za], [yb + 40] * 2, color=C['ink'], lw=1.2); ax.text(xa + 220, za, yb + 40, '200 µm', fontsize=5.5, va='center')
ax.legend(frameon=False, fontsize=5.5, loc='upper left', bbox_to_anchor=(0.06, 0.93), markerscale=4, handletextpad=0.2)
label(fig, 3, 4, 'a')
V = d['volume']; rr = np.array([c['ratio'] for c in V])
norm = mcolors.Normalize(vmin=0.9, vmax=1.6); cmap = plt.get_cmap('viridis')
ax = fig.add_axes([0.47, 0.36, 0.50, 0.62], projection='3d'); ax.set_proj_type('ortho')
ax.scatter(tx, tz, ty, s=0.3, color=C['light'], alpha=0.25, lw=0, depthshade=False)
px = np.array([c['x'] for c in V]); pz = np.array([c['z'] for c in V]); py = np.array([c['depth'] for c in V]); n = np.array([c['pairs'] for c in V])
ax.scatter(px, pz, py, s=18 + 60 * (n - n.min()) / (n.max() - n.min()), c=rr, cmap=cmap, norm=norm, edgecolor='k', linewidth=0.3, depthshade=False, alpha=1)
ax.set_xlim(xa, xb); ax.set_ylim(za, zb); ax.set_zlim(yb + 20, ya - 20); ax.set_box_aspect((xb - xa, zb - za, yb - ya + 40)); ax.view_init(elev=18, azim=-60); ax.set_axis_off()
cax = fig.add_axes([0.90, 0.50, 0.012, 0.30]); cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax); cb.set_label('Matched ratio, top three\nto bottom three BCM deciles', fontsize=5.5); cb.ax.tick_params(labelsize=5)
cb.ax.axhline(1.0, color='w', lw=1)
label(fig, 92, 4, 'b')
# c: the 27 ratios with intervals by layer
ax = panel(fig, 18, 80, 156, 34)
order = []
for L in ('L2/3', 'L4', 'L5'):
    cs = sorted([c for c in V if c['layer'] == L], key=lambda c: (c['ix'], c['iz'])); order += cs
xs = np.arange(len(order))
for i, c in enumerate(order):
    ax.plot([i, i], [c['lo'], c['hi']], color=LC[c['layer']], lw=0.9); ax.plot(i, c['ratio'], 'o', ms=3, color=LC[c['layer']], mec='none')
ax.axhline(1, color=C['ink'], lw=0.5, ls=(0, (3, 2)))
ax.set_xticks(xs); ax.set_xticklabels(['%d,%d' % (c['ix'] + 1, c['iz'] + 1) for c in order], fontsize=5)
for k, L in enumerate(('L2/3', 'L4', 'L5')):
    ax.text(k * 9 + 4, 2.02, 'Targets in %s' % L, ha='center', fontsize=6, color=LC[L])
    if k: ax.axvline(k * 9 - 0.5, color=C['light'], lw=0.6)
ax.set_xlim(-0.7, len(order) - 0.3); ax.set_ylim(0.85, 2.1)
ax.set_xlabel('Region of the volume (lateral third along each horizontal axis)'); ax.set_ylabel('Matched ratio of synapses\nper pair (95% interval)')
label(fig, 3, 76, 'c')
save(fig, os.path.join(OUT, 'ed8'))
# ---------------- ED Fig. 9 ----------------
S = d['subsets']; e = d['codetravel_edges_um']
rows = [('All pairs', d['all'], C['BCM'])]
for k, lab in [('target layer L2/3', 'Target in L2/3'), ('target layer L4', 'Target in L4'), ('target layer L5', 'Target in L5'),
               ('target area V1', 'Target in V1'), ('target area RL', 'Target in RL'), ('target area AL', 'Target in AL'),
               ('axon layer L2/3', 'Axon from L2/3'), ('axon layer L4', 'Axon from L4'), ('axon layer L5', 'Axon from L5'),
               ('axon area V1', 'Axon from V1'), ('axon area RL', 'Axon from RL'), ('axon area AL', 'Axon from AL'),
               ('co-travel lower third', 'Co-travel ≤ %.0f µm' % e[0]), ('co-travel middle third', 'Co-travel %.0f to %.0f µm' % (e[0], e[1])), ('co-travel upper third', 'Co-travel > %.0f µm' % e[1])]:
    rows.append((lab, S[k], C['ink']))
fig = figure(180, 100)
ax = panel(fig, 40, 6, 84, 86); y = np.arange(len(rows))[::-1]
gaps = [0, 1, 4, 7, 10, 13]
yy = []; cur = 0
for i in range(len(rows)):
    if i in gaps and i: cur += 0.6
    yy.append(-(i + cur))
yy = np.array(yy)
for (lab, r, col), yv in zip(rows, yy):
    ax.plot([r['lo'], r['hi']], [yv, yv], color=col, lw=0.9); ax.plot(r['ratio'], yv, 'o', ms=3.2, color=col, mec='none')
    ax.text(2.02, yv, '%s pairs, %d axons' % (format(r['pairs'], ','), r['axons']), fontsize=5.5, va='center', ha='left', transform=ax.transData)
ax.axvline(1, color=C['ink'], lw=0.5, ls=(0, (3, 2)))
ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows], fontsize=6); ax.set_xlim(0.9, 2.0); ax.set_ylim(yy.min() - 0.7, 0.7)
ax.set_xlabel('Matched ratio of synapses per pair, top three to bottom three BCM deciles (95% interval)')
save(fig, os.path.join(OUT, 'ed9'))
print('ED 8 regions', len(V), 'ratio>1', int((rr > 1).sum()), 'ED 9 rows', len(rows), 'min lo', min(r[1]['lo'] for r in rows))

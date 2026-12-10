import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
import json, numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
from matplotlib.patches import FancyArrowPatch
F = json.load(open(os.path.join(RESULTS, 'fig4', 'fig4a.json')))
fig = figure(183, 72)
# a: deciles
ax = panel(fig, 14, 8, 74, 46); d = np.arange(1, 11); r = np.array(F['ratio']); lo = np.array(F['lo']); hi = np.array(F['hi'])
ax.axhline(1, color=C['ink'], lw=0.5, ls=(0, (3, 2)))
ax.errorbar(d, r, yerr=[r - lo, hi - r], fmt='o', ms=3, color=C['BCM'], elinewidth=0.75, capsize=1.5)
ax.set_xticks(d); ax.set_xlabel('Decile of BCM drive within matched cell\n(1: target furthest below its threshold; 10: furthest above)')
ax.set_ylabel('Synapses per candidate pair,\nrelative to matched pairs'); ax.set_ylim(0.85, 1.1); label(fig, 2, 4, 'a')
# b: the rule and its two measured consequences
ax = panel(fig, 108, 8, 70, 46)
y = np.linspace(0, 2.0, 200); th = 1.0; phi = y * (y - th)
ax.plot(y, phi, color=C['BCM'], lw=1.0); ax.axhline(0, color=C['ink'], lw=0.5); ax.axvline(th, color=C['grey'], lw=0.5, ls=(0, (3, 2)))
ax.fill_between(y, phi, 0, where=y < th, color=C['HEBB'], alpha=0.15, lw=0); ax.fill_between(y, phi, 0, where=y > th, color=C['BCM'], alpha=0.15, lw=0)
ax.set_xlim(0, 2.0); ax.set_ylim(-0.5, 2.2); ax.set_xticks([0, th, 2]); ax.set_xticklabels(['0', 'θ', '2θ']); ax.set_yticks([0])
ax.set_xlabel('Postsynaptic rate y (relative to sliding threshold θ)'); ax.set_ylabel('Plasticity signal  φ = y (y − θ)')
ax.text(0.5, -0.32, 'below threshold:\nsynapses lost', ha='center', va='center', fontsize=6, color=C['HEBB'])
ax.text(1.55, 1.1, 'above threshold:\nsynapses gained', ha='center', va='center', fontsize=6, color=C['BCM'])
ax.text(0.5, 0.62, 'measured 0.90\n[0.87, 0.92]', ha='center', va='center', fontsize=6, color=C['ink'])
ax.text(1.55, 1.85, 'measured 1.05', ha='center', va='center', fontsize=6, color=C['ink'])
ax.text(1.0, 2.05, 'axon routing: co-travel length −0.030 ($P$ = 3 × 10$^{-274}$)', ha='center', va='center', fontsize=6, color=C['ink'])
label(fig, 99, 4, 'b')
save(fig, 'out/fig4')

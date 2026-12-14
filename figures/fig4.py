"""Fig. 4: what the sliding threshold does to the wiring. a, synapses per pair by BCM decile within matched strata; b, the same
split by Hebbian quintile and c, by covariance quintile; d, the two components: connection probability and synapses per
connected pair; e, the rule and its measured consequences; f, raw synapse count and connection probability against the drive."""
import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'); os.makedirs(OUT, exist_ok=True)

import json, numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
RD = json.load(open(os.path.join(RESULTS, 'fig4', 'rawdep.json'))); d = np.arange(1, 11)
fig = figure(183, 118)
def dec(ax, k, col, lab=None):
    r = np.array(RD[k]['ratio']); lo = np.array(RD[k]['lo']); hi = np.array(RD[k]['hi'])
    ax.errorbar(d, r, yerr=[r - lo, hi - r], fmt='o', ms=2.6, color=col, elinewidth=0.7, capsize=1.2, label=lab); return r
# a
ax = panel(fig, 14, 8, 44, 40); ax.axhline(1, color=C['ink'], lw=0.5, ls=(0, (3, 2))); dec(ax, 'y', C['BCM'])
ax.set_xticks(d); ax.set_xlabel('Decile of BCM drive within matched cell'); ax.set_ylabel('Synapses per candidate pair,\nrelative to matched pairs'); ax.set_ylim(0.85, 1.1); label(fig, 2, 4, 'a')
# b, c: by quintile of the other drives
for k, x0, letter, nm in [('byH', 76, 'b', 'Hebbian'), ('byC', 136, 'c', 'covariance')]:
    ax = panel(fig, x0, 8, 42, 40); cm = plt.get_cmap('viridis')
    for g, cur in enumerate(RD[k]): ax.plot(d, cur, '-o', ms=2, lw=0.7, color=cm(0.1 + 0.2 * g), mec='none', label='%d' % (g + 1))
    ax.axhline(1, color=C['ink'], lw=0.5, ls=(0, (3, 2))); ax.set_xticks(d); ax.set_xlabel('Decile of BCM drive within matched cell'); ax.set_ylabel('Synapses per pair, relative' if k == 'byH' else '')
    ax.legend(frameon=False, fontsize=5, title='Quintile of %s drive' % nm, title_fontsize=5, ncol=5, loc='upper left', handlelength=1, columnspacing=0.6, handletextpad=0.3); ax.set_ylim(0.8, 1.2); label(fig, x0 - 12, 4, letter)
# d: the two components
ax = panel(fig, 14, 66, 44, 40); ax.axhline(1, color=C['ink'], lw=0.5, ls=(0, (3, 2)))
dec(ax, 'conn', C['BCM'], 'Probability of connection'); dec(ax, 'ycond', C['COVHEBB'], 'Synapses per connected pair')
ax.set_xticks(d); ax.set_xlabel('Decile of BCM drive within matched cell'); ax.set_ylabel('Relative to matched pairs'); ax.set_ylim(0.85, 1.1); ax.legend(frameon=False, fontsize=5.5, loc='lower right'); label(fig, 2, 62, 'd')
# e: the rule and its consequences
ax = panel(fig, 76, 66, 42, 40)
y = np.linspace(0, 2.0, 200); th = 1.0; phi = y * (y - th)
ax.plot(y, phi, color=C['BCM'], lw=1.0); ax.axhline(0, color=C['ink'], lw=0.5); ax.axvline(th, color=C['grey'], lw=0.5, ls=(0, (3, 2)))
ax.fill_between(y, phi, 0, where=y < th, color=C['HEBB'], alpha=0.15, lw=0); ax.fill_between(y, phi, 0, where=y > th, color=C['BCM'], alpha=0.15, lw=0)
ax.set_xlim(0, 2.0); ax.set_ylim(-0.65, 2.2); ax.set_xticks([0, th, 2]); ax.set_xticklabels(['0', 'θ', '2θ']); ax.set_yticks([0])
ax.set_xlabel('Postsynaptic rate y relative to threshold θ'); ax.set_ylabel('Plasticity signal φ = y (y − θ)')
r = RD['y']['ratio']; rc = RD['conn']['ratio']
ax.text(0.5, -0.5, 'Below θ, synapses lost\n(%.2f of matched)' % r[0], ha='center', va='center', fontsize=5.5, color=C['HEBB'])
ax.annotate('Above θ, synapses gained\n(%.2f of matched)' % max(r), xy=(1.62, 0.45), xytext=(0.5, 1.3), ha='center', va='center', fontsize=5.5, color=C['BCM'],
            arrowprops=dict(arrowstyle='-|>', color=C['BCM'], lw=0.5, mutation_scale=5, shrinkA=1, shrinkB=0))
ax.text(1.0, 2.05, 'Routing, co-travel −0.030', ha='center', va='center', fontsize=5.5, color=C['prox']); label(fig, 64, 62, 'e')
# f: raw binned means
ax = panel(fig, 130, 66, 34, 40); mid = np.array(RD['bins']['mid'])
ax.errorbar(mid, RD['bins']['y'], yerr=1.96 * np.array(RD['bins']['y_se']), fmt='o', ms=2.2, color=C['BCM'], elinewidth=0.6, capsize=1, label='Synapses per pair')
ax.set_xlabel('BCM drive (rank-normal)'); ax.set_ylabel('Synapses per pair (raw mean)', color=C['BCM']); ax.tick_params(axis='y', colors=C['BCM'])
axb = ax.twinx(); axb.errorbar(mid, RD['bins']['conn'], yerr=1.96 * np.array(RD['bins']['conn_se']), fmt='s', ms=3.6, mfc='white', mew=0.6, color=C['COVHEBB'], elinewidth=0.6, capsize=1, label='Probability of connection')
axb.spines['right'].set_visible(True); axb.spines['right'].set_color(C['COVHEBB']); ax.spines['left'].set_color(C['BCM'])
ax.set_zorder(axb.get_zorder() + 1); ax.patch.set_visible(False)   # the filled circles drawn over the open squares, so both series stay visible
axb.set_ylabel('Probability of connection', color=C['COVHEBB']); axb.tick_params(axis='y', colors=C['COVHEBB']); axb.spines['top'].set_visible(False); label(fig, 124, 62, 'f')
save(fig, os.path.join(OUT, 'fig4'))
print('conn', np.round(rc, 3), 'ycond', np.round(RD['ycond']['ratio'], 3), 'lo/hi ycond', np.round(RD['ycond']['lo'], 3), np.round(RD['ycond']['hi'], 3))

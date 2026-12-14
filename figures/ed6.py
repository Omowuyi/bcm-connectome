import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'); os.makedirs(OUT, exist_ok=True)
import json, numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
d = json.load(open(os.path.join(RESULTS, 'revcausal', 'revcausal.json'))); R = d['results']
real = json.load(open(os.path.join(RESULTS, 'confirm', 'confirm_real.json')))['real']
Ds = sorted({r['D'] for r in R}); cols = {Ds[0]: C['grey'], Ds[1]: C['ink']}
fig = figure(183, 60)
ax = panel(fig, 12, 8, 50, 42)
for D in Ds:
    c = [r['coef'] for r in R if r['D'] == D]; ax.hist(c, bins=20, color=cols[D], alpha=0.8, lw=0, label='D = %g (n = %d)' % (D, len(c)))
ax.axvline(real['coef'], color=C['BCM'], lw=0.8, ls=(0, (4, 2))); ax.text(real['coef'], ax.get_ylim()[1] * 0.95, ' Real counts', color=C['BCM'], fontsize=5.5, va='top')
ax.set_xlabel('BCM coefficient, condition (a) alone'); ax.set_ylabel('Reverse-causal cortices'); ax.legend(frameon=False, fontsize=5.5, loc='upper center', bbox_to_anchor=(0.6, 1.0)); label(fig, 2, 4, 'a')   # legend in the empty middle, clear of the bars
ax = panel(fig, 76, 8, 50, 42)
for D in Ds:
    c = [r['coef_d'] for r in R if r['D'] == D and r['coef_d'] is not None]; ax.hist(c, bins=20, color=cols[D], alpha=0.8, lw=0)
ax.axvline(real['coef_d'], color=C['BCM'], lw=0.8, ls=(0, (4, 2))); ax.annotate('Real\ncounts', xy=(real['coef_d'], ax.get_ylim()[1] * 0.97), xytext=(-2, 0), textcoords='offset points', color=C['BCM'], fontsize=5.5, va='top', ha='right')   # between the zero line and the dashed line
ax.axvline(0, color=C['ink'], lw=0.5); ax.set_xlabel('BCM coefficient beyond the flexible covariance term (d)'); ax.set_ylabel('Reverse-causal cortices'); label(fig, 66, 4, 'b')
ax = panel(fig, 140, 8, 38, 42)
conds = [('a', 'a'), ('b', 'b'), ('d', 'd'), ('e', 'e'), ('f', 'f'), ('g', 'g'), ('go_tight', 'GO')]
x = np.arange(len(conds))
for i, D in enumerate(Ds):
    ax.bar(x + (i - 0.5) * 0.38, [sum(1 for r in R if r['D'] == D and r[k]) for k, _ in conds], 0.38, color=cols[D], lw=0)
ax.set_xticks(x); ax.set_xticklabels([n for _, n in conds]); ax.set_ylabel('Cortices passing, of 100'); ax.set_xlabel('Condition'); ax.axhline(5, color=C['HEBB'], lw=0.5, ls=(0, (3, 2))); ax.text(6.4, 7, '5% bound', color=C['HEBB'], fontsize=5.5, ha='right'); label(fig, 130, 4, 'c')
save(fig, os.path.join(OUT, 'ed6'))
for D in Ds:
    s = [r for r in R if r['D'] == D]
    print(D, 'a', sum(r['a'] for r in s), 'b', sum(r['b'] for r in s), 'd', sum(r['d'] for r in s), 'go', sum(r['go_tight'] for r in s), 'coef a mean %.4f' % np.mean([r['coef'] for r in s]), 'coef d mean %.4f' % np.mean([r['coef_d'] for r in s if r['coef_d'] is not None]), 'min/max a', min(r['coef'] for r in s), max(r['coef'] for r in s))

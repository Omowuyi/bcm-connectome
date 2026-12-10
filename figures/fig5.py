import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
"""Fig. 5: the signature under every variant of the test, with each variant's own identifiability and the cluster-robust errors."""
import json, numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
from scipy import stats
B = None
real = json.load(open(os.path.join(RESULTS, 'confirm', 'confirm_real.json')))['real']
R = json.load(open(os.path.join(RESULTS, 'robust', 'robust.json'))) + json.load(open(os.path.join(RESULTS, 'robust', 'robust_exc.json')))
R = {r['variant']: r for r in R}
order = [('main', 'Pre-registered test'), ('theta_w100', 'θ: window 100 bins'), ('theta_w1000', 'θ: window 1,000 bins'), ('ccfilter', 'Reliability filter'),
         ('exc_only', 'Excitatory targets'), ('half1', 'Stimulus half 1'), ('half2', 'Stimulus half 2'), ('sigcorr_only', 'Signal-correlation covariate only')]
conds = [('coef', 'se', 'a'), ('coef_d', None, 'd'), ('coef_e', None, 'e'), ('coef_f', None, 'f'), ('coef_g', None, 'g')]
def rec(k): return real if k == 'main' else R[k]['real']
# main-run identifiability at 0.25 and 0.5 from the confirm run
S = json.load(open(os.path.join(RESULTS, 'confirm', 'confirm_sim.json')))['results']
def ident_main(D):
    out = {}
    for rule in ['BCM', 'COV', 'HEBB', 'NONE', 'COVHEBB']:
        s = [x for x in S if x['rule'] == rule and abs(x['D'] - D) < 1e-9]; out[rule] = (sum(x['go_tight'] for x in s), len(s))
    return out
def ident(k, D):
    if k == 'main': return ident_main(D)
    d = R[k]['ident']; return {rule: tuple(d["('%s', %s)" % (rule, D)]) for rule in ['BCM', 'COV', 'HEBB', 'NONE', 'COVHEBB']}
def ub(kk, n): return 1.0 if kk == n else stats.beta.ppf(0.95, kk + 1, n - kk)

fig = figure(183, 108)
# a: the BCM coefficient under the five conditions, every variant
ax = panel(fig, 42, 6, 72, 60); yv = np.arange(len(order))[::-1]
mk = {'a': ('o', C['BCM']), 'd': ('s', C['COV']), 'e': ('^', C['HEBB']), 'f': ('D', C['NONE']), 'g': ('v', C['COVHEBB'])}
for i, (k, name) in enumerate(order):
    r = rec(k)
    for j, (ck, sk, L) in enumerate(conds):
        x = r[ck]; m, c = mk[L]; off = (j - 2) * 0.13
        ax.plot(x, yv[i] + off, marker=m, ms=2.8, color=c, lw=0, mec='none', label=('(%s)' % L) if i == 0 else None)
    ax.errorbar(r['coef'], yv[i] - 0.26, xerr=1.96 * r['se'], fmt='none', ecolor=C['BCM'], elinewidth=0.6, capsize=1, zorder=1)
ax.axvline(0, color=C['ink'], lw=0.5); ax.set_yticks(yv); ax.set_yticklabels([n for _, n in order]); ax.set_xlim(-0.005, 0.12); ax.set_ylim(-2.0, len(order) - 0.5)
ax.set_xlabel('BCM coefficient per s.d. of the rank-normal drive\n(bar: 95% interval of condition (a))'); ax.legend(frameon=False, ncol=5, loc='lower left', handletextpad=0.2, columnspacing=0.8, title='condition', title_fontsize=6, bbox_to_anchor=(0.0, -0.02))
for i, (k, name) in enumerate(order):
    ax.text(0.118, yv[i], 'GO' if rec(k)['go'] else 'NO GO', ha='right', va='center', fontsize=6, color=C['ink'])
label(fig, 2, 4, 'a')
# b: identifiability of each variant: BCM recovered and the largest null acceptance with its bound
ax = panel(fig, 130, 6, 48, 60)
for i, (k, name) in enumerate(order):
    for D, dx, col in [(0.25, -0.17, C['grey']), (0.5, 0.17, C['ink'])]:
        I = ident(k, D); kb, nb = I['BCM']; worst = max((ub(kk, n), kk, n, rule) for rule, (kk, n) in I.items() if rule != 'BCM')
        ax.plot(kb / nb, yv[i] + dx, marker='o', ms=2.8, color=C['BCM'], mec='none', lw=0)
        ax.plot(worst[1] / worst[2], yv[i] + dx, marker='s', ms=2.6, color=col, mec='none', lw=0)
        ax.plot([worst[1] / worst[2], worst[0]], [yv[i] + dx] * 2, color=col, lw=0.6)
ax.axvline(0.05, color=C['HEBB'], lw=0.5, ls=(0, (3, 2))); ax.axvline(0.9, color=C['BCM'], lw=0.5, ls=(0, (3, 2)))
ax.set_xscale('symlog', linthresh=0.1, linscale=0.6); ax.set_xlim(-0.003, 1.05); ax.set_ylim(-2.0, len(order) - 0.5); ax.set_xticks([0, 0.05, 0.1, 0.5, 1]); ax.set_xticklabels(['0', '0.05', '0.1', '0.5', '1'])
ax.text(0.05, len(order) - 0.55, 'null bound', fontsize=5.5, color=C['HEBB'], ha='center', va='bottom'); ax.text(0.9, len(order) - 0.55, 'BCM bar', fontsize=5.5, color=C['BCM'], ha='center', va='bottom')
ax.set_yticks(yv); ax.set_yticklabels([]); ax.set_xlabel('Fraction of simulated cortices accepted')
ax.plot([], [], 'o', color=C['BCM'], ms=2.8, mec='none', label='BCM-wired (bar ≥ 0.9)'); ax.plot([], [], 's-', color=C['grey'], ms=2.6, mec='none', lw=0.6, label='worst null rule, 0.25 (+ 95% bound)')
ax.plot([], [], 's-', color=C['ink'], ms=2.6, mec='none', lw=0.6, label='worst null rule, 0.5'); ax.legend(frameon=False, loc='lower left', fontsize=5.2, handlelength=1.5, bbox_to_anchor=(-0.05, -0.03))
label(fig, 120, 4, 'b')
# c: cluster-robust standard errors
ax = panel(fig, 42, 80, 72, 16)
se = [('model', 0.0047), ('by axon', 0.0060), ('by dendrite', 0.0057), ('two-way', 0.0067)]
for i, (n, s) in enumerate(se):
    ax.errorbar(0.0957, i, xerr=1.96 * s, fmt='o', ms=2.5, color=C['BCM'], elinewidth=0.7, capsize=1.5)
ax.errorbar(0.0663, 4, xerr=1.96 * 0.0075, fmt='v', ms=2.5, color=C['COVHEBB'], elinewidth=0.7, capsize=1.5)
ax.set_yticks(range(5)); ax.set_yticklabels([n for n, _ in se] + ['two-way, condition (g)']); ax.set_xlim(0.04, 0.12); ax.axvline(0, color=C['ink'], lw=0.5)
ax.set_xlabel('BCM coefficient, 95% interval under each standard error'); ax.tick_params(axis='y', labelsize=5.5)
label(fig, 2, 78, 'c')
save(fig, 'out/fig5')

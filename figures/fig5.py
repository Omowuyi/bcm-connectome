"""Fig. 5: the signature under every variant of the test, with each variant's own identifiability and the cluster-robust errors."""
import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'); os.makedirs(OUT, exist_ok=True)

import json, numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
from scipy import stats

real = json.load(open(os.path.join(RESULTS, 'confirm', 'confirm_real.json')))['real']
R = json.load(open(os.path.join(RESULTS, 'robust', 'robust.json'))) + json.load(open(os.path.join(RESULTS, 'robust', 'robust_exc.json')))
R = {r['variant']: r for r in R}
order = [('main', 'Pre-registered test'), ('theta_w100', 'θ window, 100 bins'), ('theta_w1000', 'θ window, 1,000 bins'), ('ccfilter', 'Reliability filter'),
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

fig = figure(183, 170)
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
ax.set_xlabel('BCM coefficient per s.d. of the rank-normal drive\n(bars, 95% interval of condition (a))'); ax.legend(frameon=False, ncol=5, loc='lower left', handletextpad=0.2, columnspacing=0.8, title='Condition', title_fontsize=6, bbox_to_anchor=(0.06, -0.02))   # starts right of the zero line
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
ax.text(0.05, 1.01, 'Null bound', fontsize=5.5, color=C['HEBB'], ha='center', va='bottom', transform=ax.get_xaxis_transform(), clip_on=False)   # above the axes, where the dashed lines end
ax.text(0.9, 1.01, 'BCM bar', fontsize=5.5, color=C['BCM'], ha='right', va='bottom', transform=ax.get_xaxis_transform(), clip_on=False)
ax.set_yticks(yv); ax.set_yticklabels([]); ax.set_xlabel('Fraction of simulated cortices accepted')
ax.plot([], [], 'o', color=C['BCM'], ms=2.8, mec='none', label='BCM-wired (bar ≥ 0.9)'); ax.plot([], [], 's-', color=C['grey'], ms=2.6, mec='none', lw=0.6, label='Worst null rule at 0.25\n(with 95% bound)')
ax.plot([], [], 's-', color=C['ink'], ms=2.6, mec='none', lw=0.6, label='Worst null rule at 0.5'); ax.legend(frameon=False, loc='lower left', fontsize=5.2, handlelength=1.5, bbox_to_anchor=(0.06, -1.95), bbox_transform=ax.transData, borderaxespad=0)   # between the null bound and the BCM bar
label(fig, 120, 4, 'b')
# c: cluster-robust standard errors
ax = panel(fig, 42, 80, 54, 22)
se = [('Model', 0.0047), ('By axon', 0.0060), ('By dendrite', 0.0057), ('Two-way', 0.0067)]
for i, (n, s) in enumerate(se):
    ax.errorbar(0.0957, i, xerr=1.96 * s, fmt='o', ms=2.5, color=C['BCM'], elinewidth=0.7, capsize=1.5)
ax.errorbar(0.0663, 4, xerr=1.96 * 0.0075, fmt='v', ms=2.5, color=C['COVHEBB'], elinewidth=0.7, capsize=1.5)
ax.set_yticks(range(5)); ax.set_yticklabels([n for n, _ in se] + ['Two-way, condition (g)']); ax.set_xlim(0.04, 0.12); ax.axvline(0, color=C['ink'], lw=0.5)
ax.set_xlabel('BCM coefficient with 95% interval\nunder each standard error'); ax.tick_params(axis='y', labelsize=5.5)
label(fig, 2, 78, 'c')
# d: -log10 P of the BCM term under the five coefficient conditions, every variant
ax = panel(fig, 42, 118, 100, 44)
pk = [('p_a', 'a'), ('p_d', 'd'), ('p_e', 'e'), ('p_f', 'f'), ('p_g', 'g')]
M = np.array([[-np.log10(max(rec(k)[p], 1e-300)) for p, _ in pk] for k, _ in order])
im = ax.imshow(M, cmap='Blues', vmin=0, vmax=100, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]): ax.text(j, i, '%.0f' % M[i, j], ha='center', va='center', fontsize=5.5, color='white' if M[i, j] > 55 else C['ink'])
ax.set_xticks(range(5)); ax.set_xticklabels(['(%s)' % L for _, L in pk]); ax.set_yticks(range(len(order))); ax.set_yticklabels([n for _, n in order], fontsize=5.5)
ax.set_xlabel('−log₁₀ P of the BCM term (likelihood-ratio test)'); ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]; label(fig, 2, 114, 'e')
# e: BCM-wired recovery and the coefficient ratio (g)/(a) per variant
ax = panel(fig, 130, 83, 48, 20)
for i, (k, name) in enumerate(order):
    r = rec(k); ax.plot(r['coef_g'] / r['coef'], yv[i], 'v', ms=3, color=C['COVHEBB'], mec='none'); ax.plot(r['coef_d'] / r['coef'], yv[i], 's', ms=2.6, color=C['COV'], mec='none'); ax.plot(r['coef_e'] / r['coef'], yv[i], '^', ms=2.8, color=C['HEBB'], mec='none')
ax.axvline(1, color=C['ink'], lw=0.5, ls=(0, (3, 2))); ax.set_yticks(yv); ax.set_yticklabels([]); ax.set_xlim(0.4, 1.3); ax.set_ylim(-0.7, len(order) - 0.5)
ax.set_xlabel('Fraction of the BCM coefficient that survives\nthe flexible alternative terms'); ax.set_yticklabels([n for _, n in order], fontsize=5)
h1, = ax.plot([], [], 's', color=C['COV'], ms=2.6, mec='none'); h2, = ax.plot([], [], '^', color=C['HEBB'], ms=2.8, mec='none'); h3, = ax.plot([], [], 'v', color=C['COVHEBB'], ms=3, mec='none')
ax.legend(handles=[h1, h2, h3], labels=['Beyond covariance (d)', 'Beyond Hebbian (e)', 'Beyond saturating sum (g)'], frameon=False, fontsize=5, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.6, borderaxespad=0); label(fig, 102, 78, 'd')
save(fig, os.path.join(OUT, 'fig5'))

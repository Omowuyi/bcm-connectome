import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
import json, numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
from scipy import stats
P = json.load(open(os.path.join(RESULTS, 'pilot1d', 'pilot1d.json'))); Cf = json.load(open(os.path.join(RESULTS, 'confirm', 'confirm_real.json')))['real']
S = json.load(open(os.path.join(RESULTS, 'confirm', 'confirm_sim.json')))['results']
D = json.load(open(os.path.join(RESULTS, 'diag1d', 'diag1d.json')))
conds = [('coef', 'p_a', 'a  BCM term alone'), ('coef_d', 'p_d', 'd  beyond covariance'), ('coef_e', 'p_e', 'e  beyond Hebbian'), ('coef_f', 'p_f', 'f  beyond both'), ('coef_g', 'p_g', 'g  beyond saturating sum')]
def ci(r):
    out = []
    for ck, pk, lab in conds:
        c = r[ck]; p = r[pk]; z = stats.norm.isf(p / 2); se = r['se'] if ck == 'coef' else abs(c) / z
        out.append((lab, c, 1.96 * se, p))
    return out
fig = figure(183, 118)
# a, b: coefficient under the five coefficient conditions, exploratory and held-out
for k, (r, title, lx) in enumerate([(P['real'], 'Exploratory set: 148 axons, 295,371 pairs', 4), (Cf, 'Held-out set: 750 axons, 2,597,228 pairs', 96)]):
    ax = panel(fig, lx + 26, 10, 50, 40); rows = ci(r); y = np.arange(len(rows))[::-1]
    ax.errorbar([v for _, v, _, _ in rows], y, xerr=[e for _, _, e, _ in rows], fmt='o', ms=3, color=C['BCM'], ecolor=C['BCM'], elinewidth=0.75, capsize=1.5)
    ax.axvline(0, color=C['ink'], lw=0.5); ax.set_yticks(y); ax.set_yticklabels([l for l, _, _, _ in rows]); ax.set_xlim(-0.02, 0.21)
    ax.set_xlabel('BCM coefficient (per s.d. of drive)'); ax.set_title(title, loc='left', fontsize=7, pad=3)
    for yy, (_, v, e, p) in zip(y, rows): m, ex = ('%.0e' % p).split('e'); ax.text(0.205, yy, 'P = %s × 10$^{%d}$' % (m, int(ex)), va='center', ha='right', fontsize=5, color=C['ink'])
    label(fig, lx, 7, 'ab'[k])
# c: identifiability on the held-out table
ax = panel(fig, 10, 66, 62, 44); Ds = sorted(set(r['D'] for r in S))
for rule in ['BCM', 'COV', 'HEBB', 'COVHEBB', 'NONE']:
    fr = [np.mean([r['go_tight'] for r in S if r['rule'] == rule and r['D'] == d]) for d in Ds]
    ax.plot(Ds, fr, '-o', ms=2.5, color=C[rule], label=NAME[rule], lw=1 if rule == 'BCM' else 0.75)
ax.axhline(0.9, color=C['ink'], lw=0.5, ls=(0, (3, 2))); ax.axhline(0.05, color=C['ink'], lw=0.5, ls=(0, (3, 2)))
ax.text(1.0, 0.92, 'bar: BCM-wired ≥ 90%', fontsize=5, ha='right', va='bottom'); ax.text(1.0, 0.07, 'bar: other rules ≤ 5%', fontsize=5, ha='right', va='bottom')
ax.set_xscale('log'); ax.set_xticks([0.1, 0.2, 0.5, 1]); ax.set_xticklabels(['0.1', '0.2', '0.5', '1']); ax.set_xlabel('Development strength of simulated cortex'); ax.set_ylabel('Fraction of cortices accepting BCM')
ax.set_ylim(-0.03, 1.05); ax.legend(frameon=False, loc='center right', bbox_to_anchor=(1.0, 0.5), handlelength=1.5); label(fig, 4, 63, 'c')
# c inset: mean BCM coefficient in BCM-wired cortices vs strength, the two real coefficients marked
ax2 = panel(fig, 88, 66, 30, 44)
mb = [np.mean([r['coef'] for r in S if r['rule'] == 'BCM' and r['D'] == d]) for d in Ds]; sb = [np.std([r['coef'] for r in S if r['rule'] == 'BCM' and r['D'] == d]) for d in Ds]
ax2.fill_between(Ds, np.array(mb) - np.array(sb), np.array(mb) + np.array(sb), color=C['BCM'], alpha=0.2, lw=0); ax2.plot(Ds, mb, '-', color=C['BCM'])
for v, lab, c in [(Cf['coef'], 'held-out 0.096', C['ink']), (P['real']['coef'], 'exploratory 0.105', C['grey'])]:
    ax2.axhline(v, color=c, lw=0.6, ls=(0, (3, 2))); ax2.text(0.105, v + 0.004, lab, fontsize=5, color=c)
ax2.set_xscale('log'); ax2.set_xticks([0.1, 0.2, 0.5, 1]); ax2.set_xticklabels(['0.1', '0.2', '0.5', '1']); ax2.set_xlabel('Development strength'); ax2.set_ylabel('Fitted BCM coefficient')
ax2.set_title('BCM-wired cortices (mean ± s.d.)', loc='left', fontsize=6, pad=2)
# d: the diagnosis
ax3 = panel(fig, 147, 66, 32, 44); bases = [('g', 'raw hinge'), ('T', 'rank-normal T'), ('R', 'rank-normal R'), ('RP', 'rank-normal RP')]
groups = [('COV', 0.2), ('COV', 0.25), ('HEBB', 0.25), ('COVHEBB', 0.25)]; yy = 0; ticks = []; tl = []
for rule, d in groups:
    sel = [x for x in D if x['rule'] == rule and x['D'] == d]
    for b, bn in bases:
        v = np.array([x[b][0] for x in sel]); ax3.errorbar(v.mean(), yy, xerr=v.std(), fmt='o', ms=2.2, color=C[rule] if b != 'g' else C['ink'], elinewidth=0.6, capsize=1)
        ticks.append(yy); tl.append('%s %g, %s' % ({'COV': 'Cov.', 'HEBB': 'Hebb.', 'COVHEBB': 'Sat. sum'}[rule], d, bn.replace('rank-normal ', 'rn-'))); yy -= 1
    yy -= 0.6
ax3.axvline(0, color=C['ink'], lw=0.5, ls=(0, (3, 2))); ax3.set_yticks(ticks); ax3.set_yticklabels(tl, fontsize=4.5); ax3.set_xlabel('BCM coefficient, null wirings'); ax3.set_xlim(-0.012, 0.016)
ax3.set_title('Diagnosis: null wirings, four bases', loc='left', fontsize=6, pad=2); label(fig, 128, 63, 'd')
save(fig, 'out/fig2')

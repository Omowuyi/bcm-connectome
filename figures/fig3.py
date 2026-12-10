import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
import json, numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
from scipy import stats
S = json.load(open(os.path.join(RESULTS, 'cotravel', 'cotravel_sim.json'))); S = S['results'] if isinstance(S, dict) else S
R = json.load(open(os.path.join(RESULTS, 'cotravel', 'cotravel_real.json')))['real']
Cf = json.load(open(os.path.join(RESULTS, 'confirm', 'confirm_real.json')))['real']
fig = figure(183, 70)
# a: identifiability of the geometric test
ax = panel(fig, 10, 8, 62, 52); Ds = sorted(set(r['D'] for r in S))
for rule in ['BCM', 'COV', 'HEBB', 'COVHEBB', 'NONE']:
    ax.plot(Ds, [np.mean([r['go_tight'] for r in S if r['rule'] == rule and r['D'] == d]) for d in Ds], '-o', ms=2.5, color=C[rule], label=NAME[rule], lw=1 if rule == 'BCM' else 0.75)
ax.axhline(0.9, color=C['ink'], lw=0.5, ls=(0, (3, 2))); ax.axhline(0.05, color=C['ink'], lw=0.5, ls=(0, (3, 2)))
ax.set_xscale('log'); ax.set_xticks([0.1, 0.2, 0.5, 1]); ax.set_xticklabels(['0.1', '0.2', '0.5', '1']); ax.set_xlabel('Development strength of simulated cortex'); ax.set_ylabel('Fraction accepting BCM (geometric test)')
ax.set_ylim(-0.03, 1.05); ax.legend(frameon=False, loc='center right', handlelength=1.5); label(fig, 4, 5, 'a')
# b: the two tests on the same pairs, five conditions each
ax2 = panel(fig, 100, 8, 76, 52)
conds = [('coef', 'p_a', 'BCM term alone'), ('coef_d', 'p_d', 'beyond covariance'), ('coef_e', 'p_e', 'beyond Hebbian'), ('coef_f', 'p_f', 'beyond both'), ('coef_g', 'p_g', 'beyond saturating sum')]
y = np.arange(5)[::-1]
for off, r, col, lab in [(0.18, Cf, C['BCM'], 'Synapse count (log)'), (-0.18, R, C['prox'], 'Co-travel length (log)')]:
    v = [r[c] for c, _, _ in conds]; e = [1.96 * (r['se'] if (c == 'coef' and 'se' in r) else abs(r[c]) / stats.norm.isf(r[p] / 2)) for c, p, _ in conds]
    ax2.errorbar(v, y + off, xerr=e, fmt='o', ms=3, color=col, elinewidth=0.75, capsize=1.5, label=lab)
ax2.axvline(0, color=C['ink'], lw=0.5); ax2.set_yticks(y); ax2.set_yticklabels([l for _, _, l in conds]); ax2.set_xlim(-0.05, 0.13)
ax2.set_xlabel('BCM coefficient (per s.d. of drive)'); ax2.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.42, 1.0)); ax2.set_title('Held-out set, 2,597,228 pairs: the same model on two outcomes', loc='left', fontsize=6.5, pad=3)
label(fig, 80, 5, 'b')
save(fig, 'out/fig3')

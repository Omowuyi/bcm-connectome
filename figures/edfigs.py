import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'); os.makedirs(OUT, exist_ok=True)
import json, numpy as np, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
import matplotlib.ticker
from scipy import stats

RULES = ['BCM', 'COV', 'HEBB', 'NONE', 'COVHEBB']
def ub(k, n): return 1.0 if k == n else stats.beta.ppf(0.95, k + 1, n - k)

# ---------- ED Fig. 1: the diagnosis ----------
D = json.load(open(os.path.join(RESULTS, 'diag1d', 'diag1d.json')))
bases = [('g', 'Raw drives,\nknots 5–95%'), ('T', 'Rank-normal,\nknots 5–95%'), ('R', 'Rank-normal,\nknots 1–99%'), ('RP', 'Rank-normal,\nknots 1–99%\n+ products')]
cells = [('COV', 0.2), ('COVHEBB', 0.2), ('HEBB', 0.2), ('COV', 0.25), ('COVHEBB', 0.25), ('HEBB', 0.25)]
fig = figure(183, 70)
ax = panel(fig, 18, 8, 96, 52)
BM = [('o', C['HEBB']), ('s', C['grey']), ('o', C['BCM']), ('^', C['COVHEBB'])]
for ci, (rule, d) in enumerate(cells):
    sel = [r for r in D if r['rule'] == rule and abs(r['D'] - d) < 1e-9]
    for bi, (b, _) in enumerate(bases):
        c = np.array([r[b][0] for r in sel]); m, se = c.mean(), c.std(ddof=1) / np.sqrt(len(c)); mk, col = BM[bi]
        ax.errorbar(ci * 5 + bi, m, yerr=se, fmt=mk, ms=2.6, color=col, elinewidth=0.7, capsize=1.2, mec='none')
ax.axhline(0, color=C['ink'], lw=0.5); ax.set_xticks([ci * 5 + 1.5 for ci in range(6)]); ax.set_xticklabels(['%s\n%g' % (NAME[r], d) for r, d in cells], fontsize=5.5)
ax.set_ylabel('BCM coefficient beyond the alternative terms\n(mean ± s.e.m., 60 cortices)'); ax.set_xlabel('Wiring rule of the simulated cortex and development strength')
for bi, (b, nm) in enumerate(bases): ax.plot([], [], BM[bi][0], ms=2.6, mec='none', color=BM[bi][1], label=nm.replace('\n', ' '))
ax.legend(frameon=False, fontsize=5.2, loc='upper left', ncol=2, title='Basis of the alternative terms (left to right in each group)', title_fontsize=5.2)
ax.set_ylim(-0.006, 0.012); label(fig, 2, 4, 'a')
ax = panel(fig, 130, 8, 48, 52)
sel = [r for r in D if r['rule'] == 'BCM']
for bi, (b, nm) in enumerate(bases):
    for ci, (rule, d) in enumerate(cells):
        s_ = [r for r in D if r['rule'] == rule and abs(r['D'] - d) < 1e-9]; k = sum(r[b][2] for r in s_)
        ax.plot(bi + (ci - 2.5) * 0.12, k / len(s_), 's', ms=2.4, mec='none', color=C[rule])
    k = sum(r[b][2] for r in sel); ax.plot(bi, k / len(sel), BM[bi][0], ms=3, color=BM[bi][1], mec='none')
ax.axhline(0.05, color=C['HEBB'], lw=0.5, ls=(0, (3, 2))); ax.set_xticks(range(4)); ax.set_xticklabels(['Raw\n5–95%', 'Rank-normal\n5–95%', 'Rank-normal\n1–99%', 'Rank-normal\n1–99% + prod.'], fontsize=5.2); ax.set_ylim(-0.02, 1.05)
ax.set_ylabel('Fraction accepted'); ax.set_xlabel('Basis of the alternative terms'); ax.text(3.4, 0.07, '5% bound', fontsize=5.5, color=C['HEBB'], ha='right')
ax.text(1.5, 0.93, 'BCM-wired, 0.25 (30 cortices)', fontsize=5.5, color=C['BCM'], ha='center'); ax.text(1.5, 0.2, 'Null-wired cortices (squares, coloured by rule as in a)', fontsize=5.5, color=C['ink'], ha='center')
label(fig, 120, 4, 'b')
save(fig, os.path.join(OUT, 'ed1'))

# ---------- ED Fig. 4: effect size against development strength ----------
S = json.load(open(os.path.join(RESULTS, 'confirm', 'confirm_sim.json')))['results']; P = json.load(open(os.path.join(RESULTS, 'pilot1d', 'pilot1d.json')))
real_h = json.load(open(os.path.join(RESULTS, 'confirm', 'confirm_real.json')))['real']; real_x = P['real']
fig = figure(183, 62)
for pi, (res, real, title, xx) in enumerate([(P['results'], real_x, 'Exploratory table (148 axons, resampled to 749)', 12), (S, real_h, 'Held-out table (749 axons)', 102)]):
    ax = panel(fig, xx, 10, 76, 44)
    Ds = sorted({r['D'] for r in res if r['rule'] == 'BCM'})
    for key, col, nm in [('coef', C['BCM'], 'Condition (a)'), ('coef_g', C['COVHEBB'], 'Condition (g)')]:
        m = []; lo = []; hi = []
        for d in Ds:
            c = np.array([r[key] for r in res if r['rule'] == 'BCM' and r['D'] == d and r[key] is not None]); m.append(np.median(c)); lo.append(np.percentile(c, 2.5)); hi.append(np.percentile(c, 97.5))
        m, lo, hi = map(np.array, (m, lo, hi)); ax.fill_between(Ds, lo, hi, color=col, alpha=0.18, lw=0); ax.plot(Ds, m, '-o', color=col, ms=2.5, mec='none', label=nm + ', BCM-wired cortices')
        ax.axhline(real[key], color=col, lw=0.8, ls=(0, (4, 2)))
    if abs(real['coef'] - real['coef_g']) < 0.02:   # lines nearly coincide: labels stacked above them at the left, where the curves are lower
        top = max(real['coef'], real['coef_g']); ax.text(Ds[0], top + 0.034, 'Real counts (a) %.3f' % real['coef'], ha='left', fontsize=5.5, color=C['BCM']); ax.text(Ds[0], top + 0.008, 'Real counts (g) %.3f' % real['coef_g'], ha='left', fontsize=5.5, color=C['COVHEBB'])
    else:
        ax.text(Ds[-1], max(real['coef'], real['coef_g']) + 0.008, 'Real counts (a) %.3f' % real['coef'], ha='right', fontsize=5.5, color=C['BCM']); ax.text(Ds[-1], min(real['coef'], real['coef_g']) - 0.018, 'Real counts (g) %.3f' % real['coef_g'], ha='right', fontsize=5.5, color=C['COVHEBB'])
    ax.set_xscale('log'); ax.set_xticks(Ds); ax.set_xticklabels(['' if d == 0.25 else '%g' % d for d in Ds], fontsize=5.5); ax.set_xlabel('Development strength D of the simulated BCM wiring'); ax.set_ylabel('BCM coefficient')
    ax.set_title(title, fontsize=6.5, loc='left'); ax.set_ylim(0, 0.5 if pi == 0 else 0.32)
    if pi == 0: ax.legend(frameon=False, fontsize=5.5, loc='upper left')
    label(fig, xx - 10, 5, 'ab'[pi])
save(fig, os.path.join(OUT, 'ed4'))

# ---------- ED Fig. 3: identifiability of every variant ----------
R = json.load(open(os.path.join(RESULTS, 'robust', 'robust.json'))) + json.load(open(os.path.join(RESULTS, 'robust', 'robust_exc.json')))
R = {r['variant']: r for r in R}
order = [('theta_w100', 'θ window, 100'), ('theta_w1000', 'θ window, 1,000'), ('ccfilter', 'Reliability filter'), ('exc_only', 'Excitatory targets'), ('half1', 'Stimulus half 1'), ('half2', 'Stimulus half 2'), ('sigcorr_only', 'Signal-corr. only'), ('exc_only_cotravel', 'Excitatory, geometry')]
fig = figure(183, 70)
for di, Dv in enumerate([0.25, 0.5]):
    ax = panel(fig, 30 + di * 78, 9, 70, 44)
    M = np.array([[R[k]['ident']["('%s', %s)" % (rule, Dv)][0] for rule in RULES] for k, _ in order], float)
    im = ax.imshow(M, cmap='Blues', vmin=0, vmax=100, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            k = int(M[i, j]); bad = (j > 0 and ub(k, 100) > 0.05) or (j == 0 and k < 90)
            ax.text(j, i, '%d' % k, ha='center', va='center', fontsize=6, color='white' if k > 60 else (C['HEBB'] if bad else C['ink']), fontweight='bold' if bad else 'normal')
    ax.set_xticks(range(5)); ax.set_xticklabels([NAME[r] for r in RULES], fontsize=5.5, rotation=30, ha='right'); ax.set_yticks(range(len(order))); ax.set_yticklabels([n for _, n in order] if di == 0 else [])
    ax.set_title('Development strength %g' % Dv, fontsize=6.5, loc='left')
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    label(fig, 20 + di * 78, 5, 'ab'[di])
save(fig, os.path.join(OUT, 'ed3'))

# ---------- ED Fig. 7: pipeline agreement ----------
K = json.load(open(os.path.join(RESULTS, 'pairs', 'check_ding.json'))); ax_ids = list(K.keys())
fig = figure(183, 62)
ax = panel(fig, 20, 8, 44, 40); x = np.arange(5)
ax.bar(x - 0.2, [K[a]['their_pairs_in_our_post_set'] for a in ax_ids], 0.4, color=C['grey'], label='Published table')
ax.bar(x + 0.2, [K[a]['our_pairs'] for a in ax_ids], 0.4, color=C['BCM'], label='This pipeline'); ax.bar(x + 0.2, [K[a]['common'] for a in ax_ids], 0.4, color=C['BCM'], edgecolor='k', lw=0.4, fill=False)
ax.set_xticks(x); ax.set_xticklabels(ax_ids, fontsize=5.5, rotation=30, ha='right'); ax.set_xlabel('Axon (nucleus id)'); ax.set_ylabel('Candidate pairs onto\nresponse neurons'); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: format(int(v), ','))); ax.legend(frameon=False, fontsize=5.5, loc='upper right', bbox_to_anchor=(1.05, 1.12)); ax.set_ylim(0, 15000); label(fig, 2, 4, 'a')
ax = panel(fig, 78, 8, 40, 40)
ax.bar(x, [K[a]['dend_len_spearman'] for a in ax_ids], 0.6, color=C['prox']); ax.set_xticks(x); ax.set_xticklabels(ax_ids, fontsize=5.5, rotation=30, ha='right'); ax.set_ylim(0, 1)
ax.set_ylabel('Spearman ρ of dendritic length\n(common pairs)'); ax.set_xlabel('Axon'); label(fig, 66, 4, 'b')
ax = panel(fig, 132, 8, 46, 40)
ax.bar(x - 0.2, [100 * K[a]['common'] / K[a]['our_pairs'] for a in ax_ids], 0.4, color=C['BCM'], label='Pipeline pairs in published table')
ax.bar(x + 0.2, [100 * K[a]['n_synapses_equal_share'] for a in ax_ids], 0.4, color=C['syn'], label='Identical synapse count')
ax.set_ylim(90, 100.5); ax.set_xticks(x); ax.set_xticklabels(ax_ids, fontsize=5.5, rotation=30, ha='right'); ax.set_ylabel('Agreement (%)'); ax.set_xlabel('Axon'); ax.legend(frameon=False, fontsize=5.2, loc='upper right', bbox_to_anchor=(1.05, 1.16)); label(fig, 122, 4, 'c')
save(fig, os.path.join(OUT, 'ed7'))

# ---------- ED Fig. 2 (drives): the drives ----------
V = np.load(os.path.join(DATA, 'fig4', 'pv.npz')); n = len(V['y'])
def rz(v): return stats.norm.ppf((stats.rankdata(v) - 0.5) / len(v))
fig = figure(183, 100)
for i, k in enumerate(['BCM', 'COV', 'HEBB']):
    v = V[k] / V[k].std(); ax = panel(fig, 12 + i * 58, 8, 48, 34)
    ax.hist(v, bins=np.linspace(-6, 6, 121), color=C[k], lw=0); ax.set_yscale('log'); ax.set_xlim(-6, 6); ax.set_xlabel(('%s drive (s.d. units)' % NAME[k]) if k != 'HEBB' else 'Hebbian pair value (s.d. units)'); ax.set_ylabel('Pairs' if i == 0 else '')
    ax.set_ylim(top=ax.get_ylim()[1] * 40)
    ax.text(0.03, 0.96, 'Kurtosis %.0f\nbeyond ±6 s.d., %.2f%%' % (stats.kurtosis(v, fisher=False), 100 * np.mean(np.abs(v) > 6)), fontsize=5.5, transform=ax.transAxes, va='top')
    label(fig, 2 + i * 58, 4, 'abc'[i])
rb, rc, rh = rz(V['BCM']), rz(V['COV']), rz(V['HEBB'])
ax = panel(fig, 12, 56, 48, 36); h = ax.hexbin(rc, rb, gridsize=50, bins='log', cmap='Greys', lw=0); ax.set_xlabel('Covariance drive (rank-normal)'); ax.set_ylabel('BCM drive (rank-normal)')
ax.text(0.03, 0.95, 'r = %.2f' % np.corrcoef(rc, rb)[0, 1], transform=ax.transAxes, fontsize=5.5, va='top'); label(fig, 2, 52, 'd')
ax = panel(fig, 70, 56, 48, 36); ax.hexbin(rh, rb, gridsize=50, bins='log', cmap='Greys', lw=0); ax.set_xlabel('Hebbian pair value (rank-normal)'); ax.set_ylabel('BCM drive (rank-normal)')
ax.text(0.03, 0.95, 'r = %.2f' % np.corrcoef(rh, rb)[0, 1], transform=ax.transAxes, fontsize=5.5, va='top'); label(fig, 60, 52, 'e')
ax = panel(fig, 134, 56, 44, 36)
y = V['y']; edges = np.percentile(rb, np.linspace(0, 100, 21)); idx = np.clip(np.searchsorted(edges, rb, side='right') - 1, 0, 19)
m = np.array([y[idx == j].mean() for j in range(20)]); se = np.array([y[idx == j].std() / np.sqrt((idx == j).sum()) for j in range(20)]); mids = 0.5 * (edges[:-1] + edges[1:])
ax.errorbar(mids, m, yerr=1.96 * se, fmt='o', ms=2.3, color=C['BCM'], elinewidth=0.6, capsize=1); ax.set_xlabel('BCM drive (rank-normal), 20 bins'); ax.set_ylabel('Synapses per pair\n(raw mean ± 95% CI)')
label(fig, 120, 52, 'f')
save(fig, os.path.join(OUT, 'ed2'))

# ---------- ED Fig. 5 (strata): raw-count dependence by stratum ----------
qh = np.clip(np.searchsorted(np.percentile(rh, [20, 40, 60, 80]), rh, side='right'), 0, 4); qc = np.clip(np.searchsorted(np.percentile(rc, [20, 40, 60, 80]), rc, side='right'), 0, 4)
G = np.full((5, 5), np.nan); N = np.zeros((5, 5)); curves = {}
for a in range(5):
    for b in range(5):
        s = (qh == a) & (qc == b); yy = y[s]; bb = rb[s]; N[a, b] = s.sum()
        if s.sum() < 1000: continue
        dec = np.clip(np.searchsorted(np.percentile(bb, np.linspace(10, 90, 9)), bb, side='right'), 0, 9); mm = np.array([yy[dec == j].mean() for j in range(10)]) / yy.mean()
        curves[(a, b)] = mm; G[a, b] = mm[-3:].mean() / mm[:3].mean()
fig = figure(183, 70)
ax = panel(fig, 14, 8, 56, 50); im = ax.imshow(G, cmap='RdBu_r', vmin=0.7, vmax=1.3, origin='lower')
for a in range(5):
    for b in range(5): ax.text(b, a, '%.2f' % G[a, b] if np.isfinite(G[a, b]) else '', ha='center', va='center', fontsize=5.5, color='white' if np.isfinite(G[a, b]) and abs(G[a, b] - 1) >= 0.18 else 'k')
ax.set_xticks(range(5)); ax.set_xticklabels(['1', '2', '3', '4', '5']); ax.set_yticks(range(5)); ax.set_yticklabels(['1', '2', '3', '4', '5']); ax.set_xlabel('Quintile of covariance drive'); ax.set_ylabel('Quintile of Hebbian drive')
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label('Top 3 deciles / bottom 3 deciles of BCM drive\n(synapses per pair, within stratum)', fontsize=5.5); cb.ax.tick_params(labelsize=5.5)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]; label(fig, 2, 4, 'a')
ax = panel(fig, 104, 8, 74, 50)
for (a, b), mm in curves.items(): ax.plot(np.arange(1, 11), mm, '-', color=C['grey'], lw=0.5, alpha=0.7)
F4 = json.load(open(os.path.join(RESULTS, 'fig4', 'fig4a.json'))); ax.plot(np.arange(1, 11), F4['ratio'], '-o', color=C['BCM'], ms=3, mec='none', lw=1, label='Weighted mean over strata (Fig. 4a)')
ax.axhline(1, color=C['ink'], lw=0.5, ls=(0, (3, 2))); ax.set_xticks(range(1, 11)); ax.set_xlabel('Decile of BCM drive within stratum'); ax.set_ylabel('Synapses per pair, relative to stratum mean')
ax.legend(frameon=False, fontsize=5.5, loc='upper left'); ax.text(10, 0.72, '%d strata with ≥ 1,000 pairs' % len(curves), ha='right', fontsize=5.5); label(fig, 94, 4, 'b')
save(fig, os.path.join(OUT, 'ed5'))
print('strata', len(curves), 'G', np.nanmin(G), np.nanmax(G))

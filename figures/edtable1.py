"""Extended Data Table 1 as an image (Nature requires the body of an Extended Data table as an image): the development-strength
series of the final test on the exploratory (a) and held-out (b) tables, tabulated from the run records results/pilot1d/pilot1d.json (a) and results/confirm/confirm_sim.json (b)."""
import os
RESULTS = os.environ.get('NATC_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
DATA = os.environ.get('NATC_DATA', RESULTS)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'); os.makedirs(OUT, exist_ok=True)

import json, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from style import *
T = json.load(open(os.path.join(RESULTS, 'ed_table1', 'ed_table1.json')))
def parse(md):
    rows = [r.strip('|').split('|') for r in md.split('\n') if r.startswith('|') and not r.startswith('|---')]
    return [[c.strip() for c in r] for r in rows]
A, B = parse(T['a']), parse(T['b'])
A = [[r[0], r[1], r[2], r[3], r[5], r[4]] for r in A]   # the held-out table's column order: saturating sum, then no rule
A[0] = ['Strength', 'BCM-wired', 'Covariance', 'Hebbian', 'Saturating sum', 'No rule']
B[0] = ['Strength', 'BCM-wired', 'Covariance', 'Hebbian', 'Saturating sum', 'No rule', 'Mean coefficient']
fig = figure(180, 122)
def draw(rows, x0, y0, w, title, letter):
    ax = panel(fig, x0, y0, w, 4 + 4.6 * len(rows)); ax.set_axis_off(); n = len(rows[0]); cw = 1.0 / n
    ax.text(0, 1.0, title, fontsize=7.5, fontweight='bold', va='bottom', transform=ax.transAxes)
    H = len(rows)
    for i, r in enumerate(rows):
        y = 1 - (i + 0.5) / H * 0.95 - 0.03
        for j, c in enumerate(r):
            ax.text((j + 0.5) * cw, y, c.replace('/', ' of '), ha='center', va='center', fontsize=7, fontweight='bold' if i == 0 else 'normal', transform=ax.transAxes)
        if i == 0: ax.plot([0, 1], [y - 0.5 / H * 0.95 - 0.005] * 2, color=C['ink'], lw=0.6, transform=ax.transAxes)
    ax.plot([0, 1], [0.995, 0.995], color=C['ink'], lw=0.8, transform=ax.transAxes); ax.plot([0, 1], [0.01, 0.01], color=C['ink'], lw=0.8, transform=ax.transAxes)
    label(fig, x0 - 4, y0 - 2, letter)
draw(A, 8, 6, 168, 'Exploratory table (148 axons resampled to 749), seed 20261206', 'a')
draw(B, 8, 68, 168, 'Held-out table (749 axons), seed 20261207', 'b')
save(fig, os.path.join(OUT, 'ed_table1'))

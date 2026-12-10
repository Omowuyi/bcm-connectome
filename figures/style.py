"""Nature figure style: 89/183 mm widths, Helvetica-metric sans (Liberation Sans), 5-7 pt text, 8 pt bold lower-case panel
labels, 0.5 pt lines, no gridlines, Okabe-Ito colour-blind-safe palette, vector PDF + 300-dpi PNG."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
from matplotlib import font_manager
for f in ['/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf', '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf', '/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf']:
    font_manager.fontManager.addfont(f)
MM = 1 / 25.4
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'legend.fontsize': 6, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'lines.linewidth': 0.75, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'figure.dpi': 150, 'savefig.dpi': 300, 'axes.unicode_minus': True, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic', 'mathtext.bf': 'Liberation Sans:bold'})
C = {'BCM': '#0072B2', 'COV': '#E69F00', 'HEBB': '#D55E00', 'COVHEBB': '#009E73', 'NONE': '#7F7F7F', 'grey': '#9A9A9A', 'light': '#D9D9D9', 'ink': '#222222', 'axon': '#0072B2', 'dend': '#8C8C8C', 'prox': '#E69F00', 'syn': '#C0161D'}
NAME = {'BCM': 'BCM', 'COV': 'Covariance', 'HEBB': 'Hebbian', 'COVHEBB': 'Saturating sum', 'NONE': 'No rule'}

def figure(width_mm=183, height_mm=120):
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))

def panel(fig, x_mm, y_mm, w_mm, h_mm):
    """axes placed by millimetres from the top-left corner of the figure"""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x_mm / W, 1 - (y_mm + h_mm) / H, w_mm / W, h_mm / H])

def label(fig, x_mm, y_mm, letter):
    W, H = fig.get_size_inches() / MM
    fig.text(x_mm / W, 1 - y_mm / H, letter, fontsize=8, fontweight='bold', va='top', ha='left')

def save(fig, stem):
    fig.savefig(stem + '.pdf'); fig.savefig(stem + '.png', dpi=300); fig.savefig(stem + '.svg')
    print('saved', stem + '.{pdf,png,svg}')

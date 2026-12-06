"""Fig. 1 of the R4 manuscript: PathFusionNet as a block diagram (Reviewer 1: readable text, no overlapping
labels, equations in the text). Every label is at least 7 pt at print size; small glyphs show the type of each
path. The input sparkline and the gate bars are the real values of the window in make_fig1_data.py
(outputs/tables/fig1_sample.npz). The real-data walk-through of the same window is make_fig1_realdata.py."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Arc

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'Liberation Sans', 'text.color': 'black'})
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
OUT = os.path.join(HERE, 'outputs', 'figs')
_F1 = os.path.join(HERE, 'outputs', 'tables', 'fig1_sample.npz')
Z = np.load(_F1 if os.path.exists(_F1) else os.path.join(HERE, 'results', 'tables', 'fig1_sample.npz'), allow_pickle=True)

W, H = 7.16, 2.62
T1, T2, T3 = 8.0, 7.6, 7.2          # block titles / path names (bold) / descriptions: nothing below 7 pt
INK = '#1f242b'
PC = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']        # path colors, as in Fig. 3
ROLE = dict(inp=('#eef1f5', '#4a5563'), enc=('#e3edf8', '#2f5f98'), gate=('#fdebd3', '#b5651d'),
            fuse=('#e5f2e1', '#3d7a33'), out=('#eeeeee', '#333333'), dec=('#fff4cc', '#a37a00'))

fig = plt.figure(figsize=(W, H))
cv = fig.add_axes([0, 0, 1, 1]); cv.set_xlim(0, W); cv.set_ylim(0, H); cv.axis('off')
LW = 0.9


def txt(x, y, s, size=T3, bold=False, ha='center', va='center', **kw):
    cv.text(x, y, s, fontsize=size, fontweight='bold' if bold else 'normal', ha=ha, va=va, color='black', zorder=8, **kw)


def box(x, y, w, h, role=None, fc=None, ec=None, lw=LW, ls='-', r=0.05, z=2):
    if role: fc, ec = ROLE[role]
    cv.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    return dict(x=x, y=y, w=w, h=h, lw=lw)


def L(b):  return b['x'] - b['lw'] / 144
def R(b):  return b['x'] + b['w'] + b['lw'] / 144
def T(b):  return b['y'] + b['h'] + b['lw'] / 144
def B(b):  return b['y'] - b['lw'] / 144
def CY(b): return b['y'] + b['h'] / 2
def CX(b): return b['x'] + b['w'] / 2


def arrow(p, q, color=INK, lw=LW, ls='-', ms=7):
    cv.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0, zorder=6, joinstyle='miter', capstyle='butt'))


def line(pts, color=INK, lw=LW, ls='-'):
    xs, ys = zip(*pts); cv.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=5, solid_capstyle='butt')


# ------------------------------------------------------------------ layout
rows = [2.28, 1.905, 1.53, 1.155, 0.78, 0.405]           # gate, then paths 1-5 (centers)
rh = 0.31
px, pw = 3.00, 1.86                                      # path column
tx, tw = 1.44, 1.22                                      # token column
fx, fw = 5.10, 0.74                                      # fusion column
ox, ow = 6.06, 1.06                                      # output column

# PathFusionNet frame
box(1.30, 0.11, 4.67, 2.43, fc='none', ec='#6b6b6b', lw=0.8, ls=(0, (4, 2.5)), r=0.08, z=0)
cv.text(1.45, 2.54, 'PathFusionNet', fontsize=T3, style='italic', ha='left', va='center', color='black', zorder=9,
        bbox=dict(fc='white', ec='none', pad=1.2))

# ------------------------------------------------------------------ input window (real sparkline)
bi = box(0.06, 0.62, 1.04, 1.40, 'inp')
txt(CX(bi), bi['y'] + bi['h'] - 0.15, 'Input window', T1, True)
sx0, sx1, sy0, sy1 = bi['x'] + 0.10, bi['x'] + bi['w'] - 0.10, bi['y'] + 0.52, bi['y'] + 1.04
R_ = Z['raw']; pcol = int(Z['power_channel'])
for ci, col, lw_ in [(6, '#8a8f98', 0.8), (8, '#b0b4ba', 0.8), (pcol, 'black', 1.1)]:
    v = R_[:48, ci]; v = (v - v.min()) / (v.max() - v.min() + 1e-9)
    cv.plot(np.linspace(sx0, sx1 - 0.10, 48), sy0 + 0.04 + v * (sy1 - sy0 - 0.08), color=col, lw=lw_, zorder=4)
cv.add_patch(Rectangle((sx1 - 0.075, sy0), 0.075, sy1 - sy0, fc='#ffe9a6', ec='none', zorder=3))
txt(sx1 - 0.0375, sy0 - 0.07, 't', T3)
txt(CX(bi), bi['y'] + 0.30, '12 h, 11 channels', T3)
txt(CX(bi), bi['y'] + 0.14, '+ covariates at t', T3)

# ------------------------------------------------------------------ tokens and shared representation
bs = box(tx, 1.88, tw, 0.46, 'enc')
txt(CX(bs), CY(bs) + 0.08, 'Step tokens', T1, True); txt(CX(bs), CY(bs) - 0.09, '48 steps + covariates', T3)
bh = box(tx, 1.11, tw, 0.46, 'enc')
txt(CX(bh), CY(bh) + 0.08, 'Shared', T1, True); txt(CX(bh), CY(bh) - 0.09, 'representation', T1, True)
bv = box(tx, rows[5] - 0.23, tw, 0.46, 'enc')
txt(CX(bv), CY(bv) + 0.08, 'Inverted encoder', T1, True); txt(CX(bv), CY(bv) - 0.09, 'one token per channel', T3)

jx = 1.26                                                 # split of the input into the two tokenizations
line([(R(bi), CY(bi)), (jx, CY(bi))]); line([(jx, CY(bv)), (jx, CY(bs))])
arrow((jx, CY(bs)), (L(bs), CY(bs))); arrow((jx, CY(bv)), (L(bv), CY(bv)))
arrow((CX(bs), B(bs)), (CX(bs), T(bh)))
arrow((CX(bv) , T(bv)), (CX(bv), B(bh)))
txt(CX(bv) - 0.06, (T(bv) + B(bh)) / 2 + 0.075, 'added to', T3, ha='right'); txt(CX(bv) - 0.06, (T(bv) + B(bh)) / 2 - 0.075, 'every token', T3, ha='right')

# ------------------------------------------------------------------ gate and five paths
busx = 2.86
line([(R(bh), CY(bh)), (busx, CY(bh))]); line([(busx, rows[4]), (busx, rows[0])])
pboxes = []
specs = [('Gate', 'weights from pooled tokens'), ('1  LSTM', 'scans all 49 steps'), ('2  GRU', 'scans all 49 steps'),
         ('3  Convolution', 'last 3 steps + covariates'), ('4  Window attention', 'attends to all 49 tokens'),
         ('5  Inverted path', 'attention across channels')]
for k, yc in enumerate(rows):
    if k == 0:
        b = box(px, yc - rh / 2, pw, rh, 'gate')
    else:
        c = PC[k - 1]
        b = box(px, yc - rh / 2, pw, rh, fc='white', ec=c)
        cv.add_patch(FancyBboxPatch((px, yc - rh / 2), 0.07, rh, boxstyle='round,pad=0,rounding_size=0.035', fc=c, ec='none', zorder=3))
    pboxes.append(b)
    txt(px + 0.56, yc + 0.065, specs[k][0], T2, True, ha='left')
    txt(px + 0.56, yc - 0.075, specs[k][1], T3, ha='left')
    if k < 5:
        arrow((busx, yc), (L(b), yc))
arrow((R(bv), rows[5]), (L(pboxes[5]), rows[5]))

# glyphs (path colors), centered at gx in each row
gx = px + 0.31


def chain(yc, c, two):
    xs = [gx - 0.15, gx, gx + 0.15]
    for x in xs:
        cv.add_patch(Rectangle((x - 0.035, yc - 0.035), 0.07, 0.07, fc='white', ec=c, lw=0.9, zorder=4))
    for a_, b_ in [(xs[0], xs[1]), (xs[1], xs[2])]:
        arrow((a_ + 0.037, yc - (0.0 if not two else 0.012)), (b_ - 0.037, yc - (0.0 if not two else 0.012)), color=c, lw=0.7, ms=4.5)
    if two:
        line([(xs[0] - 0.035, yc + 0.065), (xs[2] + 0.035, yc + 0.065)], color=c, lw=0.9)
        for x in xs: line([(x, yc + 0.035), (x, yc + 0.065)], color=c, lw=0.7)


def bars(yc):
    g = np.asarray(Z['gates'])
    for j, v in enumerate(g):
        hgt = 0.04 + 0.16 * v / g.max()
        cv.add_patch(Rectangle((gx - 0.15 + j * 0.065, yc - 0.10), 0.045, hgt, fc=PC[j], ec='none', zorder=4))
    line([(gx - 0.17, yc - 0.10), (gx + 0.17, yc - 0.10)], color='#5a5a5a', lw=0.6)


bars(rows[0])
chain(rows[1], PC[0], True)
chain(rows[2], PC[1], False)
yc = rows[3]; c = PC[2]                                   # convolution: last output reads the last 4 tokens
xd = [gx - 0.18 + j * 0.06 for j in range(7)]
for j, x in enumerate(xd):
    cv.add_patch(Circle((x, yc - 0.07), 0.016, fc=c if j >= 3 else 'white', ec=c if j >= 3 else '#9a9a9a', lw=0.6, zorder=4))
cv.add_patch(Circle((xd[-1], yc + 0.075), 0.019, fc=c, ec=c, zorder=4))
for j in range(3, 7): line([(xd[-1], yc + 0.075), (xd[j], yc - 0.07)], color=c, lw=0.6)
yc = rows[4]; c = PC[3]                                   # window attention: last token attends to all
xa = [gx - 0.18 + j * 0.06 for j in range(7)]
for j, x in enumerate(xa):
    cv.add_patch(Circle((x, yc - 0.07), 0.016, fc=c if j == 6 else '#b0b0b0', ec='none', zorder=4))
for j in range(6):
    w_ = xa[6] - xa[j]; cv.add_patch(Arc(((xa[6] + xa[j]) / 2, yc - 0.07), w_, 0.05 + 0.75 * w_, theta1=0, theta2=180, color=c, lw=0.7, zorder=3))
yc = rows[5]; c = PC[4]                                   # inverted path: attention across channel tokens
xv = [gx - 0.15 + j * 0.075 for j in range(5)]
for x in xv:
    cv.add_patch(Rectangle((x - 0.018, yc - 0.10), 0.036, 0.11, fc='white', ec=c, lw=0.8, zorder=4))
for a_, b_ in [(0, 2), (1, 4), (2, 4)]:
    w_ = xv[b_] - xv[a_]; cv.add_patch(Arc(((xv[a_] + xv[b_]) / 2, yc + 0.01), w_, 0.12, theta1=0, theta2=180, color=c, lw=0.7, zorder=3))

# ------------------------------------------------------------------ fusion
bf = box(fx, rows[5] - rh / 2, fw, rows[0] + rh / 2 - (rows[5] - rh / 2), 'fuse')
for k, yc in enumerate(rows):
    arrow((R(pboxes[k]), yc), (L(bf), yc), color=ROLE['gate'][1] if k == 0 else INK)
cS = (CX(bf), CY(bf) + 0.30)
cv.add_patch(Circle(cS, 0.10, fc='white', ec=INK, lw=LW, zorder=4)); txt(cS[0], cS[1] + 0.005, 'Σ', T1, True)
txt(CX(bf), CY(bf) - 0.02, 'Weighted', T1, True); txt(CX(bf), CY(bf) - 0.17, 'fusion', T1, True)
txt(CX(bf), CY(bf) - 0.40, '+ residual', T3); txt(CX(bf), CY(bf) - 0.55, '+ output', T3); txt(CX(bf), CY(bf) - 0.69, 'head', T3)

# ------------------------------------------------------------------ forecast and decision layer
bo = box(ox, 1.62, ow, 0.50, 'out')
txt(CX(bo), CY(bo) + 0.085, 'Forecast', T1, True); txt(CX(bo), CY(bo) - 0.09, '15 min ahead', T3)
bd = box(ox, 0.25, ow, 1.02, 'dec')
txt(CX(bd), T(bd) - 0.15, 'Decision layer', T1, True)
for j, s in enumerate(['reserve sizing', 'bid shading', 'operator review', 'when paths disagree']):
    txt(CX(bd), T(bd) - 0.36 - 0.155 * j, s, T3)
arrow((R(bf), CY(bo)), (L(bo), CY(bo)))
arrow((CX(bo), B(bo)), (CX(bo), T(bd)))
arrow((R(bf), 0.55), (L(bd), 0.55), ls=(0, (3, 2)))

os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, 'fig1_architecture_r4.pdf')); fig.savefig(os.path.join(OUT, 'fig1_architecture_r4.png'), dpi=300)
print('saved')

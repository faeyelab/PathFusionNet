"""Figs. 2-4 of the R4 manuscript and Fig. S1 of the supplement, from outputs/tables/numbers.json,
outputs/robust/*.csv and the run files. One type scale (8 pt labels, 7 pt ticks), TrueType fonts, black text."""
import os, sys, glob, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from r4common import OUT, TAB, run_path, capacity

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'Liberation Sans', 'font.size': 8, 'axes.titlesize': 8.5,
                     'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'text.color': 'black',
                     'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black', 'axes.linewidth': 0.6, 'lines.linewidth': 1.2,
                     'lines.markersize': 3.5, 'grid.linewidth': 0.4, 'grid.alpha': 0.35})
FIG = os.path.join(OUT, 'figs'); N = json.load(open(os.path.join(TAB, 'numbers.json')))
COL = {'pfn': '#d62728', 'pfn_aug': '#ff7f0e', 'itransformer': '#9467bd', 'lstm': '#1f77b4', 'tcnn': '#2ca02c', 'transformer': '#8c564b'}
LAB = {'pfn': 'PathFusionNet', 'pfn_aug': 'PathFusionNet+Aug', 'itransformer': 'iTransformer', 'lstm': 'LSTM', 'tcnn': 'TCNN', 'transformer': 'Transformer'}

# ---------------------------------------------------------------- Fig. 2: robustness
R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, 'robust', 'site*.csv')))])
A = R.groupby(['model', 'family', 'kind', 'level', 'site']).rmse_pc.mean().groupby(['model', 'family', 'kind', 'level']).mean().reset_index()
clean = A[A.family == 'clean'].set_index('model').rmse_pc
A['ratio'] = A.rmse_pc / A.model.map(clean)
models = [m for m in COL if m in set(A.model)]
fig, ax = plt.subplots(2, 2, figsize=(7.16, 4.3))
for m in models:
    for k, (kind, col) in enumerate([('mcar', 'rmse_pc'), ('block', 'ratio')]):
        s = A[(A.model == m) & (A.kind == kind)].sort_values('level')
        x = [0.0] + s.level.tolist(); y = [clean[m] if col == 'rmse_pc' else 1.0] + s[col].tolist()
        ax[0, k].plot(x, y, marker='o', color=COL[m], label=LAB[m])
    s = A[(A.model == m) & (A.kind == 'pgd')].sort_values('level')
    ax[1, 0].plot(s.level, s.rmse_pc, marker='o', color=COL[m], label=LAB[m])
ax[0, 0].set(title='(a) Random missing telemetry', xlabel='Missing rate (MCAR)', ylabel='nRMSE (% of capacity)')
ax[0, 1].set(title='(b) Block outages', xlabel='Missing rate (1-12 h blocks)', ylabel='nRMSE / clean nRMSE')
ax[1, 0].set(title='(c) White-box PGD attack', xlabel=r'$\ell_\infty$ budget $\epsilon$ (normalized inputs)', ylabel='nRMSE (% of capacity)'); ax[1, 0].set_xscale('log'); ax[1, 0].set_xticks([0.005, 0.01, 0.02, 0.05]); ax[1, 0].set_xticklabels(['0.005', '0.01', '0.02', '0.05']); ax[1, 0].minorticks_off()
conds = [('ramp', 0.1, 'drift\n10%'), ('ramp', 0.2, 'drift\n20%'), ('gain', 0.2, 'gain\n+20%'), ('stuck', 0.3, 'stuck\n30%'), ('noise', 0.02, 'noise\n2%'), ('noise', 0.05, 'noise\n5%')]
w = 0.8 / len(models)
for i, m in enumerate(models):
    v = [A[(A.model == m) & (A.kind == k) & np.isclose(A.level, l)].ratio.iloc[0] for k, l, _ in conds]
    ax[1, 1].bar(np.arange(len(conds)) + (i - (len(models) - 1) / 2) * w, v, w, color=COL[m], label=LAB[m])
ax[1, 1].axhline(1, color='black', lw=0.6, ls='--'); ax[1, 1].set_xticks(range(len(conds))); ax[1, 1].set_xticklabels([c[2] for c in conds])
ax[1, 1].set(title='(d) Simulated sensor faults', ylabel='nRMSE / clean nRMSE')
for a in ax.flat: a.grid(True)
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.8, w_pad=1.2)
fig.savefig(os.path.join(FIG, 'robustness_panel_r4.pdf')); fig.savefig(os.path.join(FIG, 'robustness_panel_r4.png'), dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Fig. 3: gates
G = {int(k): np.array(v) for k, v in N['gates_site'].items()}; sites = sorted(G)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 2.05), gridspec_kw=dict(width_ratios=[1.6, 1]))
names = ['LSTM', 'GRU', 'Convolution', 'Window attention', 'Inverted path']; cols = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
bottom = np.zeros(len(sites))
for k in range(5):
    v = np.array([G[s][k] for s in sites]); a1.bar(range(len(sites)), v, 0.75, bottom=bottom, color=cols[k], label=names[k]); bottom += v
a1.set_xticks(range(len(sites))); a1.set_xticklabels(sites); a1.set(title='(a) Path weights, mean of three seeds', xlabel='Site (1-8 solar, 9-14 wind)', ylabel='Mean path weight', ylim=(0, 1))
a1.legend(ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.27), frameon=False, handlelength=1.2, columnspacing=0.8)
SW = N['gate_stats']['seed_weights']
for j, (sd, mk) in enumerate([(42, 'o'), (43, 's'), (44, '^')]):
    a2.plot(np.arange(len(sites)) + (j - 1) * 0.22, [SW[str(s)][j][2] for s in sites], ls='none', marker=mk, ms=3.6, mfc='white', mec='black', mew=0.8, label=f'seed {sd}')
a2.axvspan(7.5, 13.5, color='#56b4e9', alpha=0.15, lw=0); a2.axvspan(-0.5, 7.5, color='#e69f00', alpha=0.15, lw=0); a2.set_xlim(-0.5, 13.5)
a2.set_xticks(range(len(sites))); a2.set_xticklabels(sites); a2.set(title='(b) Convolution weight by seed', xlabel='Site (1-8 solar, 9-14 wind)', ylabel='Mean path weight', ylim=(0, 1))
a2.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.27), frameon=False, handlelength=1.0, columnspacing=0.8)
for a in (a1, a2): a.grid(True, axis='y')
fig.subplots_adjust(left=0.065, right=0.99, top=0.9, bottom=0.3, wspace=0.2); fig.savefig(os.path.join(FIG, 'gate_distribution_r4.pdf')); fig.savefig(os.path.join(FIG, 'gate_distribution_r4.png'), dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Fig. 4: disagreement (single column)
dec = pd.read_csv(os.path.join(TAB, 'deciles.csv')); cf = pd.read_csv(os.path.join(TAB, 'conflict_sites.csv'))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.95), gridspec_kw=dict(width_ratios=[1.0, 1.0]))
for t, c in [('solar', '#e69f00'), ('wind', '#56b4e9')]:
    g = dec[dec.type == t].groupby('decile').rmse.agg(['mean', 'std'])
    a1.errorbar(g.index, g['mean'], yerr=g['std'], color=c, marker='o' if t == 'solar' else 's', ms=3.5, capsize=1.5, lw=1.0, label=t)
a1.set(xlabel='Decile of $D$', ylabel='nRMSE (% of cap.)', title='(a) Error by decile of $D$'); a1.set_xticks([1, 4, 7, 10]); a1.legend(frameon=False, loc='upper left')
sig = [('D', '$D$'), ('g', 'Gate conc.'), ('spread', 'Two-iT spread'), ('level', 'Forecast level')][::-1]
x = np.arange(len(sig))
for j, (t, c) in enumerate([('solar', '#e69f00'), ('wind', '#56b4e9')]):
    v = [cf[cf.type == t][f'{k}_auroc'].mean() for k, _ in sig]; a2.plot(v, x, ls='none', marker='o' if t == 'solar' else 's', ms=4.5, color=c, label=t)
a2.axvline(0.5, color='black', lw=0.6, ls='--'); a2.set_yticks(x); a2.set_yticklabels([s[1] for s in sig]); a2.set(xlim=(0.45, 0.9), ylim=(-0.6, len(sig) - 0.4), xlabel='AUROC, worst 5%', title='(b) Risk signals')
a1.grid(True, axis='y'); a2.grid(True, axis='both')
fig.tight_layout(w_pad=0.8); fig.savefig(os.path.join(FIG, 'disagreement_panel_r4.pdf')); fig.savefig(os.path.join(FIG, 'disagreement_panel_r4.png'), dpi=220); plt.close(fig)

# ---------------------------------------------------------------- Fig. S1: training curves of the core (wind sites, seed 42)
fig, ax = plt.subplots(2, 3, figsize=(5.15, 2.4))  # printed at 0.72 of the text width
for a, s in zip(ax.flat, range(9, 15)):
    h = np.load(run_path(f'site{s}_core_seq_seed42_cs.npz'))['hist']
    a.plot(np.arange(1, len(h) + 1), h[:, 0], label='training', color='#1f77b4'); a.plot(np.arange(1, len(h) + 1), h[:, 1], label='validation', color='#d62728')
    a.set_yscale('log'); a.set_title(f'Site {s}'); a.grid(True)
    if s in (9, 12): a.set_ylabel('MSE (normalized)')
    if s >= 12: a.set_xlabel('Epoch')
ax[0, 0].legend(frameon=False); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'training_curves_r4.pdf')); plt.close(fig)
print('figures written')

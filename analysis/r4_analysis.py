"""All R4 tables and numbers (strict chronological protocol), written to outputs/tables/:
  numbers.json        every number quoted in the paper and the letter
  r4_macros.tex       the same numbers as LaTeX macros (\\newcommand), used by the manuscript
  tab_*.tex           table bodies
Errors are reported in % of nominal capacity (and MW); relative improvements are per-site relative
RMSE reductions averaged over the 14 sites, with paired t, Wilcoxon and Holm-corrected p-values across
sites and per-site Diebold-Mariano tests (Newey-West variance, 24-h Bartlett window)."""
import os, sys, glob, json, re
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from r4common import *  # noqa
from r4_models import CLASSICAL, CLASSICAL_LABEL

SEEDS = [42, 43, 44]; SITES_ = list(range(1, 15)); MAIN = 'core_seq'   # PathFusionNet = sequence-input multi-path core (user decision 2026-12-03)
RECENT = ['itransformer', 'timemixer', 'patchtst', 'difftime']
RECENT_LABEL = {'itransformer': 'iTransformer', 'timemixer': 'TimeMixer', 'patchtst': 'PatchTST', 'difftime': 'DiffTime'}
C_SHORT, C_LONG, DT = 75.0, 25.0, 0.25   # USD/MWh for shortfall / surplus, 15-min settlement
Z_RES = 1.645                            # reserve sized at the 95% one-sided quantile of the forecast error
N = {}
rng_boot = np.random.default_rng(0)


def tag(name, s, sd):
    if name.endswith('@x'): return f'site{s}_{name[:-2]}_seed{sd}{SUFFIX}x'
    return f'site{s}_{name}_seed{sd}{SUFFIX}'


_P = {}
def P(name, s, sd):
    """Seed-level test prediction in MW (cached); None if missing."""
    k = (name, s, sd)
    if k not in _P:
        f = run_path(tag(name, s, sd) + '.npz')
        if not os.path.exists(f): _P[k] = None
        else:
            z = np.load(f, allow_pickle=True); _P[k] = dict(pred=z['pred'] * float(z['prange']) + float(z['pmin']), y=z['actual'] * float(z['prange']) + float(z['pmin']),
                                                            cap=float(z['cap']), z=z)
    return _P[k]


def actual(s):
    for sd in SEEDS:
        r = P('itransformer', s, sd)
        if r is not None: return r['y']


def pred(name, s, sd):
    """Prediction in MW, including post-hoc ensembles."""
    nxt = SEEDS[(SEEDS.index(sd) + 1) % 3]
    if name == 'avg_experts':
        a, b = P('itransformer', s, sd), P('core_main', s, sd); return None if a is None or b is None else 0.5 * (a['pred'] + b['pred'])
    if name == 'it_ens2':
        a, b = P('itransformer', s, sd), P('itransformer', s, nxt); return None if a is None or b is None else 0.5 * (a['pred'] + b['pred'])
    if name == 'core_ens2':
        a, b = P('core_main', s, sd), P('core_main', s, nxt); return None if a is None or b is None else 0.5 * (a['pred'] + b['pred'])
    if name == 'pfn_ens2':  # two PathFusionNets (seed ensemble)
        a, b = P(MAIN, s, sd), P(MAIN, s, nxt); return None if a is None or b is None else 0.5 * (a['pred'] + b['pred'])
    if name == 'avg_seq':   # PathFusionNet and iTransformer, plain average
        a, b = P(MAIN, s, sd), P('itransformer', s, sd); return None if a is None or b is None else 0.5 * (a['pred'] + b['pred'])
    if name == 'cls_val':  # best classical model per site, selected on the validation loss (no test information)
        m = cls_val_model(s); return None if m is None else pred(m, s, sd)
    r = P(name, s, sd); return None if r is None else r['pred']


_CV = {}
def cls_val_model(s):
    """Classical model with the lowest validation loss at site s (minimum over epochs, mean over seeds)."""
    if s not in _CV:
        c = []
        for m in CLASSICAL:
            rs = [P(m, s, sd) for sd in SEEDS]
            if any(r is None for r in rs): _CV[s] = None; return None
            c.append((float(np.mean([r['z']['hist'][:, 1].min() for r in rs])), m))
        _CV[s] = min(c)[1]
    return _CV[s]


def site_metrics(name, s):
    """Seed-mean RMSE/MAE (% capacity, MW) and R^2 of a model at a site."""
    y = actual(s); cap = capacity(s); out = []
    for sd in SEEDS:
        p = pred(name, s, sd)
        if p is None: continue
        e = p - y; out.append(dict(rmse_mw=np.sqrt(np.mean(e ** 2)), mae_mw=np.mean(np.abs(e)), r2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)))
    if not out: return None
    m = {k: float(np.mean([o[k] for o in out])) for k in out[0]}
    m['rmse_pc'] = 100 * m['rmse_mw'] / cap; m['mae_pc'] = 100 * m['mae_mw'] / cap; m['nseed'] = len(out); m['seed_sd_pc'] = float(np.std([100 * o['rmse_mw'] / cap for o in out]))
    return m


def table_of(names):
    rows = []
    for n in names:
        for s in SITES_:
            m = site_metrics(n, s)
            if m: rows.append(dict(model=n, site=s, type='solar' if s <= 8 else 'wind', **m))
    return pd.DataFrame(rows)


def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1.0, run)
    return adj


def compare(df, ref, other, metric='rmse_pc'):
    a = df[df.model == ref].set_index('site')[metric]; b = df[df.model == other].set_index('site')[metric]
    j = a.index.intersection(b.index); a, b = a[j], b[j]
    rel = 100 * (1 - a / b)  # positive: ref better
    boot = [rel.values[rng_boot.integers(0, len(rel), len(rel))].mean() for _ in range(10000)]
    return dict(delta=float(rel.mean()), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                p_t=float(stats.ttest_rel(a, b).pvalue) if len(j) > 2 else np.nan, p_w=float(stats.wilcoxon(a, b).pvalue) if len(j) > 5 else np.nan,
                wins=int((a < b).sum()), n=int(len(j)), solar=float(rel[rel.index <= 8].mean()), wind=float(rel[rel.index > 8].mean()))


def dm_test(e1, e2, lag=96):
    """Diebold-Mariano on squared-error differential d = e2^2 - e1^2 (positive: model 1 better); Newey-West, Bartlett."""
    d = e2 ** 2 - e1 ** 2; n = len(d); dc = d - d.mean()
    g = [np.dot(dc[k:], dc[:n - k]) / n for k in range(lag + 1)]
    v = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1))
    t = d.mean() / np.sqrt(v / n); return float(t), float(2 * stats.norm.sf(abs(t)))


def dm_sites(ref, other):
    out = []
    for s in SITES_:
        y = actual(s)
        e1 = [pred(ref, s, sd) for sd in SEEDS]; e2 = [pred(other, s, sd) for sd in SEEDS]
        if any(x is None for x in e1 + e2): continue
        e1 = np.mean([(p - y) ** 2 for p in e1], 0) ** 0.5; e2 = np.mean([(p - y) ** 2 for p in e2], 0) ** 0.5  # seed-averaged squared error
        out.append((s,) + dm_test(e1, e2))
    sig_better = sum(1 for _, t, p in out if t > 0 and p < 0.05); sig_worse = sum(1 for _, t, p in out if t < 0 and p < 0.05)
    return dict(per_site=out, better=sig_better, worse=sig_worse, n=len(out))


def f2(x): return f'{x:.2f}'
def pv(p): return '--' if p is None or (isinstance(p, float) and np.isnan(p)) else ('$<$0.001' if p < 0.001 else (f'{p:.3f}' if p < 0.01 else f'{p:.2f}'))
def sgn(x, d=1): return ('$+' if x >= 0 else '$-') + f'{abs(x):.{d}f}$'
def num(x, d=2): return f'{x:.{d}f}' if x >= 0 else f'$-${abs(x):.{d}f}'
def ci(c, d=2): return f"[{num(c['ci'][0], d)}, {num(c['ci'][1], d)}]"


# =========================================================================== main comparison
ALL = CLASSICAL + RECENT + [MAIN]
df = table_of(ALL + ['core_main', 'fin_main', 'fin_seq', 'avg_seq', 'pfn_ens2', 'avg_experts', 'it_ens2', 'cls_val'])
avail = set(df.model)
N['n_runs'] = len(glob.glob(run_path('*.npz')))
pf = df[df.model == MAIN].set_index('site')
N['pfn'] = dict(rmse_pc=float(pf.rmse_pc.mean()), rmse_pc_solar=float(pf[pf.type == 'solar'].rmse_pc.mean()), rmse_pc_wind=float(pf[pf.type == 'wind'].rmse_pc.mean()),
                mae_pc=float(pf.mae_pc.mean()), r2=float(pf.r2.mean()), rmse_mw=float(pf.rmse_mw.mean()), rmse_mw_total=float(pf.rmse_mw.sum()), mae_mw=float(pf.mae_mw.mean()),
                seed_sd_pc=float(pf.seed_sd_pc.mean()), per_site={int(s): dict(rmse_pc=float(r.rmse_pc), mae_pc=float(r.mae_pc), r2=float(r.r2), rmse_mw=float(r.rmse_mw)) for s, r in pf.iterrows()})
# oracle: best classical per site and metric
best_cls = {}
for s in SITES_:
    sub = df[(df.site == s) & (df.model.isin(CLASSICAL))]
    if len(sub): best_cls[s] = dict(rmse_pc=sub.rmse_pc.min(), mae_pc=sub.mae_pc.min(), r2=sub.r2.max(), model=sub.loc[sub.rmse_pc.idxmin(), 'model'])
if len(best_cls) == 14:
    rel_r = [100 * (1 - pf.loc[s].rmse_pc / best_cls[s]['rmse_pc']) for s in SITES_]; rel_m = [100 * (1 - pf.loc[s].mae_pc / best_cls[s]['mae_pc']) for s in SITES_]
    N['vs_oracle_classical'] = dict(rmse=float(np.mean(rel_r)), mae=float(np.mean(rel_m)), rmse_solar=float(np.mean(rel_r[:8])), rmse_wind=float(np.mean(rel_r[8:])),
                                  p=float(stats.ttest_rel([pf.loc[s].rmse_pc for s in SITES_], [best_cls[s]['rmse_pc'] for s in SITES_]).pvalue),
                                  wins=int(sum(pf.loc[s].rmse_pc < best_cls[s]['rmse_pc'] for s in SITES_)),
                                  best_models={int(s): best_cls[s]['model'] for s in SITES_}, rmse_pc=float(np.mean([best_cls[s]['rmse_pc'] for s in SITES_])))
# primary classical reference: best classical model per site selected on validation
if 'cls_val' in avail:
    c = compare(df, MAIN, 'cls_val'); cm = compare(df, MAIN, 'cls_val', 'mae_pc')
    N['vs_best_classical'] = dict(rmse=c['delta'], ci=c['ci'], mae=cm['delta'], rmse_solar=c['solar'], rmse_wind=c['wind'], p=c['p_w'], p_t=c['p_t'], wins=c['wins'],
                                  best_models={int(s): cls_val_model(s) for s in SITES_}, rmse_pc=float(df[df.model == 'cls_val'].rmse_pc.mean()),
                                  same_as_oracle=int(sum(cls_val_model(s) == best_cls[s]['model'] for s in SITES_)))
    N['it_vs_best_classical'] = compare(df, 'itransformer', 'cls_val')
    if 'vs_oracle_classical' in N:
        o = N['vs_oracle_classical']; o['p_w'] = float(stats.wilcoxon([pf.loc[s].rmse_pc for s in SITES_], [best_cls[s]['rmse_pc'] for s in SITES_]).pvalue)
# every baseline individually, Holm across the 13 baselines
cmp = {m: compare(df, MAIN, m) for m in CLASSICAL + RECENT if m in avail}
hp = holm([cmp[m]['p_t'] for m in cmp]); hw = holm([cmp[m]['p_w'] for m in cmp])
for (m, c), a, b in zip(cmp.items(), hp, hw): c['p_holm'] = float(a); c['pw_holm'] = float(b)
N['cmp'] = cmp
for m in RECENT + ['cls_val'] + [c for c in CLASSICAL if c in avail]:
    if m in avail: N.setdefault('dm', {})[m] = {k: v for k, v in dm_sites(MAIN, m).items() if k != 'per_site'}
if 'itransformer' in avail:
    N['dm_it_sites'] = dm_sites(MAIN, 'itransformer')['per_site']
# equal-size ensembles and expert controls
for m in ['it_ens2', 'pfn_ens2', 'fin_seq', 'avg_seq', 'fin_main', 'core_main']:
    if m in avail: N.setdefault('ctrl', {})[m] = compare(df, MAIN, m)
if 'it_ens2' in avail:
    N['dm_ctrl'] = {m: {k: v for k, v in dm_sites(MAIN, m).items() if k != 'per_site'} for m in ['it_ens2', 'pfn_ens2', 'fin_seq', 'avg_seq', 'fin_main'] if m in avail}
    N['it_ens2_vs_it'] = compare(df, 'it_ens2', 'itransformer')
    if 'pfn_ens2' in avail:
        N['ens2_vs_ens2'] = compare(df, 'pfn_ens2', 'it_ens2'); N['dm_ens2_vs_ens2'] = {k: v for k, v in dm_sites('pfn_ens2', 'it_ens2').items() if k != 'per_site'}
    if 'fin_main' in avail: N['t1_vs_it'] = compare(df, 'fin_main', 'itransformer'); N['t1_vs_it2'] = compare(df, 'fin_main', 'it_ens2')
# error correlations: core vs expert and expert vs expert of another seed
cc, ii = [], []
for s in SITES_:
    y = actual(s)
    for sd in SEEDS:
        a, b, c = pred('itransformer', s, sd), pred(MAIN, s, sd), pred('itransformer', s, SEEDS[(SEEDS.index(sd) + 1) % 3])
        if a is None or b is None or c is None: continue
        cc.append(np.corrcoef(a - y, b - y)[0, 1]); ii.append(np.corrcoef(a - y, c - y)[0, 1])
if cc: N['err_corr'] = dict(core_vs_it=float(np.mean(cc)), it_vs_it=float(np.mean(ii)))
if {'avg_seq', 'it_ens2'} <= avail: N['het_vs_hom'] = compare(df, 'avg_seq', 'it_ens2')
zs = [float(np.mean(actual(s) < 0.01 * capacity(s))) for s in SITES_]; N['zero_share'] = 100 * float(np.mean(zs))




# per-site table (Tables I and II)
def per_site_table(sites, label, caption):
    names = [m for m in CLASSICAL + RECENT + [MAIN] if m in avail]
    cols = 'l' + ''.join(('>{\\columncolor{pfnABody}}c' if k % 2 == 0 else '>{\\columncolor{pfnBBody}}c') * 3 for k in range(len(sites)))
    L = [r'\begin{table*}[!t]', r'\centering', r'\caption{' + caption + '}', r'\label{' + label + '}', r'\scriptsize', r'\setlength{\tabcolsep}{2.2pt}', r'\renewcommand{\arraystretch}{1.08}',
         r'\resizebox{\textwidth}{!}{\begin{tabular}{' + cols + '}', r'\toprule',
         r'\multirow{2}{*}{\textbf{Model}} & ' + ' & '.join(r'\multicolumn{3}{>{\columncolor{' + ('pfnAHead' if k % 2 == 0 else 'pfnBHead') + r'}}c}{\textbf{Site ' + str(s) + ' (' + str(int(capacity(s))) + r'\,MW)}}' for k, s in enumerate(sites)) + r' \\',
         ' & ' + ' & '.join(['nRMSE & nMAE & $R^2$'] * len(sites)) + r' \\', r'\midrule']
    best = {}
    for s in sites:
        sub = df[(df.site == s) & (df.model.isin(names))]
        best[s] = (sub.rmse_pc.min(), sub.mae_pc.min(), sub.r2.max())
    for n in names:
        if n == RECENT[0]: L.append(r'\midrule\multicolumn{' + str(1 + 3 * len(sites)) + r'}{l}{\emph{Recent forecasters (compact re-implementations, same inputs as PathFusionNet)}} \\')
        if n == MAIN: L.append(r'\midrule')
        lab = CLASSICAL_LABEL.get(n) or RECENT_LABEL.get(n) or r'\textbf{PathFusionNet (ours)}'
        cells = []
        for s in sites:
            r = df[(df.site == s) & (df.model == n)]
            if not len(r): cells += ['--'] * 3; continue
            r = r.iloc[0]; v = [f'{r.rmse_pc:.2f}', f'{r.mae_pc:.2f}', f'{r.r2:.4f}']
            if abs(r.rmse_pc - best[s][0]) < 5e-3: v[0] = r'\textbf{' + v[0] + '}'
            if abs(r.mae_pc - best[s][1]) < 5e-3: v[1] = r'\textbf{' + v[1] + '}'
            if abs(r.r2 - best[s][2]) < 5e-5: v[2] = r'\textbf{' + v[2] + '}'
            cells += v
        L.append((r'\rowcolor{pfnOurs}' if n == MAIN else '') + lab + ' & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{table*}']
    return '\n'.join(L)

open(os.path.join(TAB, 'tab_solar.tex'), 'w').write(per_site_table(range(1, 9), 'tab:sites-1-8-combined',
     r'Solar sites 1--8 under the chronological protocol (training: first 60\% of each site; validation: next 16\%; test: last 24\%; scalers fitted on the training period). nRMSE and nMAE are in \% of the nominal capacity; every entry is the mean of three seeds. Bold: best value per column.'))
open(os.path.join(TAB, 'tab_wind.tex'), 'w').write(per_site_table(range(9, 15), 'tab:sites-9-14-combined',
     r'Wind sites 9--14 under the chronological protocol (same layout as Table~\ref{tab:sites-1-8-combined}).'))
N['per_model'] = {m: dict(rmse_pc=float(df[df.model == m].rmse_pc.mean()), mae_pc=float(df[df.model == m].mae_pc.mean()), r2=float(df[df.model == m].r2.mean()),
                          rmse_mw=float(df[df.model == m].rmse_mw.mean()), rmse_pc_solar=float(df[(df.model == m) & (df.type == 'solar')].rmse_pc.mean()),
                          rmse_pc_wind=float(df[(df.model == m) & (df.type == 'wind')].rmse_pc.mean())) for m in avail}

# ex-ante information set (covariates lagged by one step)
XM = [MAIN + '@x', 'itransformer@x', 'timemixer@x', 'lstm@x', 'tcnn@x', 'transformer@x']
dfx = table_of(XM)
if len(dfx) and set(XM) <= set(dfx.model) and dfx.groupby('model').size().min() == 14:
    N['exante'] = {m: dict(rmse_pc=float(dfx[dfx.model == m].rmse_pc.mean())) for m in XM}
    N['exante_cmp'] = {m: compare(dfx, MAIN + '@x', m) for m in XM[1:]}
    bx = {s: dfx[(dfx.site == s) & dfx.model.isin(['lstm@x', 'tcnn@x', 'transformer@x'])].rmse_pc.min() for s in SITES_}
    rel = [100 * (1 - dfx[(dfx.site == s) & (dfx.model == MAIN + '@x')].rmse_pc.iloc[0] / bx[s]) for s in SITES_]
    N['exante_cls'] = dict(delta=float(np.mean(rel)), wins=int(sum(r > 0 for r in rel)))
    XL = {MAIN: 'PathFusionNet', 'itransformer': 'iTransformer', 'timemixer': 'TimeMixer', 'lstm': 'LSTM', 'tcnn': 'TCNN', 'transformer': 'Transformer'}
    L = [r'\begin{table}[!t]', r'\centering', r'\caption{Information available at forecast time. nRMSE (\% of capacity, 14 sites, three seeds) with the measured covariates of the target interval (main protocol) and with their last measured values (ex-ante); $\Delta$: per-site relative nRMSE reduction of PathFusionNet relative to the model of the row under the ex-ante set ($p$: unadjusted Wilcoxon test across sites).}',
         r'\label{tab:exante}', r'\footnotesize', r'\renewcommand{\arraystretch}{1.1}', r'\resizebox{\ifdim\width>\columnwidth\columnwidth\else\width\fi}{!}{\begin{tabular}{lccc}', r'\toprule', r'\textbf{Model} & \textbf{Main} & \textbf{Ex-ante} & $\Delta$ ($p$), ex-ante \\', r'\midrule']
    for m in [MAIN, 'itransformer', 'timemixer', 'lstm', 'tcnn', 'transformer']:
        c = N['exante_cmp'].get(m + '@x'); main = N['per_model'][m]['rmse_pc'] if m in N.get('per_model', {}) else float('nan')
        row = f"{XL[m]} & {main:.2f} & {N['exante'][m + '@x']['rmse_pc']:.2f} & " + ('--' if c is None else f"{sgn(c['delta'], 1)}\\% ({pv(c['p_w'])})") + r' \\'
        L.append((r'\rowcolor{pfnOurs}' if m == MAIN else '') + row)
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']; open(os.path.join(TAB, 'tab_exante.tex'), 'w').write('\n'.join(L))

# recent forecasters + equal-size controls (Table IV)
L = [r'\begin{table}[!t]', r'\centering', r'\caption{PathFusionNet against the recent forecasters, the classical forecasters and equal-size ensembles (14 sites, three seeds). $\Delta$: mean per-site nRMSE reduction of PathFusionNet [95\% bootstrap interval]; $p$: Wilcoxon test across sites, Holm-adjusted for the recent forecasters; DM: sites where a Diebold--Mariano test favors PathFusionNet (+) or the alternative ($-$) at the 5\% level.}',
     r'\label{tab:sota_2024_2025}', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}', r'\renewcommand{\arraystretch}{1.12}', r'\resizebox{\columnwidth}{!}{\begin{tabular}{lcccc}', r'\toprule',
     r'\textbf{Model} & \textbf{nRMSE} (\%) & $\Delta$ (\%) [95\% CI] & $p$ & \textbf{DM} (+/$-$) \\', r'\midrule']
for m in RECENT:
    if m not in cmp: continue
    c = cmp[m]; dm = N.get('dm', {}).get(m)
    L.append(f"{RECENT_LABEL[m]} & {N['per_model'][m]['rmse_pc']:.2f} & {sgn(c['delta'], 2)} {ci(c)} & {pv(c['pw_holm'])} & " + (f"{dm['better']}/{dm['worse']}" if dm else '--') + r' \\')
if 'vs_best_classical' in N:
    c = N['vs_best_classical']; dm = N.get('dm', {}).get('cls_val')
    L.append(r'\midrule\rowcolor{pfnBHead}\multicolumn{5}{l}{\emph{Classical forecasters (nine models, lag-block input)}} \\')
    L.append(f"Per-site best (validation) & {c['rmse_pc']:.2f} & {sgn(c['rmse'], 2)} {ci(c)} & {pv(c['p'])} & " + (f"{dm['better']}/{dm['worse']}" if dm else '--') + r' \\')
    o = N.get('vs_oracle_classical')
    if o: L.append(f"Per-site best (test, oracle) & {o['rmse_pc']:.2f} & {sgn(o['rmse'], 2)} & {pv(o['p_w'])} & -- \\\\")
L.append(r'\midrule\rowcolor{pfnAHead}\multicolumn{5}{l}{\emph{Two-network ensembles}} \\')
for m, lab in [('it_ens2', 'Two iTransformers (seed ensemble)'), ('fin_seq', 'PathFusionNet + iTransformer, learned gate'), ('avg_seq', 'PathFusionNet + iTransformer, plain average'), ('pfn_ens2', 'Two PathFusionNets (seed ensemble)')]:
    if m not in N.get('ctrl', {}): continue
    c = N['ctrl'][m]; dm = N.get('dm_ctrl', {}).get(m)
    L.append(f"{lab} & {N['per_model'][m]['rmse_pc']:.2f} & {sgn(c['delta'], 2)} {ci(c)} & {pv(c['p_w'])} & " + (f"{dm['better']}/{dm['worse']}" if dm else '--') + r' \\')
L.append(r'\midrule'); L.append(r'\rowcolor{pfnOurs}' + f"\\textbf{{PathFusionNet (ours)}} & {N['pfn']['rmse_pc']:.2f} & -- & -- & -- \\\\")
L += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
open(os.path.join(TAB, 'tab_sota.tex'), 'w').write('\n'.join(L))

# classical forecasters one by one (Table S14)
if all(m in cmp for m in CLASSICAL) and 'vs_best_classical' in N:
    L = [r'\begin{table}[!t]', r'\centering', r'\caption{PathFusionNet against each classical forecaster and against two per-site choices among them (chronological protocol, 14 sites, three seeds). $\Delta$: mean per-site nRMSE reduction of PathFusionNet [95\% bootstrap interval]; $p$: Wilcoxon test across sites, Holm-adjusted over the 13 baselines; DM: sites where a Diebold--Mariano test favors PathFusionNet (+) or the classical model ($-$).}',
         r'\label{tab:classical}', r'\footnotesize', r'\setlength{\tabcolsep}{2.5pt}', r'\renewcommand{\arraystretch}{1.1}', r'\resizebox{\ifdim\width>\columnwidth\columnwidth\else\width\fi}{!}{\begin{tabular}{lcccccc}', r'\toprule',
         r'\textbf{Model} & \textbf{solar} & \textbf{wind} & \textbf{all} & $\Delta$ (\%) & $p$ & \textbf{DM} \\', r'\midrule']
    for m in sorted(CLASSICAL, key=lambda m: N['per_model'][m]['rmse_pc']):
        c = cmp[m]; pm_ = N['per_model'][m]; dm = N['dm'][m]
        L.append(f"{CLASSICAL_LABEL[m]} & {pm_['rmse_pc_solar']:.2f} & {pm_['rmse_pc_wind']:.2f} & {pm_['rmse_pc']:.2f} & {sgn(c['delta'], 1)} {ci(c, 1)} & {pv(c['pw_holm'])} & {dm['better']}/{dm['worse']} \\\\")
    c = N['vs_best_classical']; dm = N['dm']['cls_val']; g = df[df.model == 'cls_val']
    L.append(r'\midrule\rowcolor{pfnBBody}' + f"Per-site best (validation) & {g[g.type == 'solar'].rmse_pc.mean():.2f} & {g[g.type == 'wind'].rmse_pc.mean():.2f} & {c['rmse_pc']:.2f} & {sgn(c['rmse'], 1)} {ci(c, 1)} & {pv(c['p'])}$^\\dagger$ & {dm['better']}/{dm['worse']} \\\\")
    o = N['vs_oracle_classical']; so = np.mean([best_cls[s]['rmse_pc'] for s in SITES_ if s <= 8]); wo = np.mean([best_cls[s]['rmse_pc'] for s in SITES_ if s > 8])
    L.append(r'\rowcolor{pfnBBody}' + f"Per-site best (test, oracle) & {so:.2f} & {wo:.2f} & {o['rmse_pc']:.2f} & {sgn(o['rmse'], 1)} & {pv(o['p_w'])}$^\\dagger$ & -- \\\\")
    L.append(r'\midrule\rowcolor{pfnOurs}' + f"\\textbf{{PathFusionNet (ours)}} & {N['pfn']['rmse_pc_solar']:.2f} & {N['pfn']['rmse_pc_wind']:.2f} & {N['pfn']['rmse_pc']:.2f} & -- & -- & -- \\\\")
    L += [r'\bottomrule', r'\multicolumn{7}{l}{\scriptsize $^\dagger$Unadjusted Wilcoxon test.}', r'\end{tabular}}', r'\end{table}']
    open(os.path.join(TAB, 'tab_classical.tex'), 'w').write('\n'.join(L))

# =========================================================================== ablation (Table III)
ABL = [(MAIN, 'PathFusionNet (sequence input, five paths, adaptive gate)'),
       ('core_main', 'single-token input (window flattened into one token, previous version)'), ('core_seqk3711', r'convolution kernels $(3,7,11)$ instead of $(5,3)$'),
       ('core_seq_nodirect', 'without the direct inverted-attention path'), ('core_seq_nolstm', 'without the LSTM path'), ('core_seq_nogru', 'without the GRU path'),
       ('core_seq_noconv', 'without the convolutional path'), ('core_seq_noattn', 'without the window-attention path'), ('core_seq_norec', 'without both recurrent paths'),
       ('core_seq_gate_equal', 'gate replaced by equal weights'), ('core_seq_gate_fixed', 'gate replaced by learned input-independent weights'), ('core_seq_temp_fixed', r'temperature frozen at $\tau=1$'),
       ('fin_seq', 'iTransformer expert added, gate fitted on held-out data'), ('avg_seq', 'iTransformer expert added, plain average'),
       ('fin_main', 'previous version: single-token core with iTransformer expert')]
dfa = table_of([m for m, _ in ABL])
N['ablation'] = {}
ABL_CMP = {m: compare(pd.concat([dfa[dfa.model == MAIN], dfa[dfa.model == m]]), MAIN, m) for m, _ in ABL if m != MAIN and m in set(dfa.model) and (dfa.model == m).sum() >= 14}
for m, ph in zip(list(ABL_CMP), holm([c['p_w'] for c in ABL_CMP.values()])): ABL_CMP[m]['p_holm'] = float(ph)
L = [r'\begin{table*}[!t]', r'\centering', r'\caption{Ablation of PathFusionNet (14 sites, three seeds). Each row changes one component. $\Delta$: mean per-site nRMSE reduction of PathFusionNet relative to the row (positive: PathFusionNet is better); $p$: Wilcoxon test across sites, Holm-adjusted over the ' + str(len(ABL_CMP)) + r' rows; wins: sites where PathFusionNet has the lower error.}',
     r'\label{tab:ablation}', r'\footnotesize', r'\renewcommand{\arraystretch}{1.08}', r'\resizebox{\textwidth}{!}{\begin{tabular}{lcccccc}', r'\toprule',
     r'\textbf{Configuration} & \textbf{nRMSE solar} & \textbf{nRMSE wind} & \textbf{nRMSE all} & \textbf{nMAE all} & $\Delta$ ($p$) & \textbf{wins} \\', r'\midrule']
for m, lab in ABL:
    if m not in set(dfa.model): continue
    g = dfa[dfa.model == m]
    if m == 'core_main': L.append(r'\rowcolor{pfnAHead}\multicolumn{7}{l}{\emph{Temporal input (Section~\ref{sec:temporal_input})}} \\')
    if m == 'core_seq_nodirect': L.append(r'\midrule\rowcolor{pfnBHead}\multicolumn{7}{l}{\emph{Paths}} \\')
    if m == 'core_seq_gate_equal': L.append(r'\midrule\rowcolor{pfnCHead}\multicolumn{7}{l}{\emph{Gate}} \\')
    if m == 'fin_seq': L.append(r'\midrule\rowcolor{pfnAHead}\multicolumn{7}{l}{\emph{Adding the iTransformer as a second expert}} \\')
    r = dict(solar=g[g.type == 'solar'].rmse_pc.mean(), wind=g[g.type == 'wind'].rmse_pc.mean(), all=g.rmse_pc.mean(), mae=g.mae_pc.mean(), n=len(g))
    if m in ABL_CMP:
        c = ABL_CMP[m]; r['cmp'] = c
        cell = f"{sgn(c['delta'], 1)}\\% ({pv(c['p_holm'])})"; wins = f"{c['wins']}/{c['n']}"
    else: cell, wins = '--', '--'
    N['ablation'][m] = r
    L.append((r'\rowcolor{pfnOurs}' if m == MAIN else '') + f"{lab} & {r['solar']:.2f} & {r['wind']:.2f} & {r['all']:.2f} & {r['mae']:.2f} & {cell} & {wins} \\\\")
L += [r'\bottomrule', r'\end{tabular}}', r'\end{table*}']
open(os.path.join(TAB, 'tab_ablation.tex'), 'w').write('\n'.join(L))

# gate weights of the final model
gw = {'solar': [], 'wind': []}; gsite = {}
for s in SITES_:
    gs = []
    for sd in SEEDS:
        r = P(MAIN, s, sd)
        if r is not None and 'gates' in r['z'].files: gs.append(r['z']['gates'].mean(0))
    if gs: gsite[s] = np.mean(gs, 0); gw['solar' if s <= 8 else 'wind'].append(gsite[s])
if gsite:
    N['gates'] = {t: np.mean(v, 0).tolist() for t, v in gw.items() if v}; N['gates_site'] = {int(s): v.tolist() for s, v in gsite.items()}
    gstd = []
    for s in SITES_:
        r = P(MAIN, s, 42)
        if r is not None: gstd.append(r['z']['gates'][:, 0].std())
    N['g_within_site_sd'] = float(np.mean(gstd))  # SD of the first path weight within a site
    gs_ = np.array([gsite[s] for s in SITES_]); PN = ['LSTM', 'GRU', 'convolution', 'window attention', 'inverted path']
    dom = gs_.mean(0).argmax(); sd_within = []
    for s_ in SITES_:
        r = P(MAIN, s_, 42)
        if r is not None: sd_within.append(r['z']['gates'][:, dom].std())
    sol, win = gs_[:8].mean(0), gs_[8:].mean(0)
    N['gate_stats'] = dict(names=PN, solar=sol.tolist(), wind=win.tolist(), dom=PN[dom], dom_min=float(gs_[:, dom].min()), dom_max=float(gs_[:, dom].max()),
                           dom_sd_within=float(np.mean(sd_within)), max_diff_type=float(np.abs(sol - win).max()), max_diff_path=PN[int(np.abs(sol - win).argmax())])
    # reproducibility of the routing across seeds: per-site path weights of each seed
    seedg = {s_: np.array([P(MAIN, s_, sd)['z']['gates'].mean(0) for sd in SEEDS]) for s_ in SITES_}
    N['gate_stats'].update(seed_sd_solar=float(np.mean([seedg[s_].std(0).max() for s_ in SITES_ if s_ <= 8])), seed_sd_wind=float(np.mean([seedg[s_].std(0).max() for s_ in SITES_ if s_ > 8])),
                           unstable_solar=int(sum(len(set(seedg[s_].argmax(1))) > 1 for s_ in SITES_ if s_ <= 8)), unstable_wind=int(sum(len(set(seedg[s_].argmax(1))) > 1 for s_ in SITES_ if s_ > 8)),
                           seed_weights={int(s_): seedg[s_].tolist() for s_ in SITES_})

# feature attribution (expected gradients, seed 42): coarse shares per site, then averaged by type
af = os.path.join(TAB, 'attribution_raw.csv')
if os.path.exists(af):
    ar = pd.read_csv(af)
    def coarse(gp):
        pw = gp[gp.group.str.contains('power history') | gp.group.str.startswith('lag')].share.sum()
        cv = gp[gp.group.str.startswith('covariate')].share.sum(); wm = gp[gp.group.str.startswith('window:') & ~gp.group.str.contains('power history')].share.sum()
        irr = gp[gp.group.str.startswith('covariate at t') & gp.group.str.contains('irradiance')].share.sum(); tot = pw + cv + wm
        t1 = gp[gp.group == 'power history: t-1'].share.sum(); far = gp[gp.group == 'power history: t-13 to t-48'].share.sum()
        return pd.Series(dict(power=pw / tot, cov_t=cv / tot, window_meteo=wm / tot, cov_irr=irr / tot, ph_t1=t1 / tot, ph_far=far / tot))
    cs = ar.groupby(['site', 'type']).apply(coarse).reset_index()
    N['attribution'] = {t: {k: float(cs[cs.type == t][k].mean()) for k in ('power', 'cov_t', 'window_meteo', 'cov_irr', 'ph_t1', 'ph_far')} for t in ('solar', 'wind')}

# =========================================================================== economics
def imb_cost(b, y): return float(np.sum(np.maximum(b - y, 0) * DT * C_SHORT + np.maximum(y - b, 0) * DT * C_LONG))
LEVEL = C_LONG / (C_SHORT + C_LONG)


def bids(p, y, sig=None, nb=10):
    """Bids on the second half of the test period, quantiles calibrated on the first half (chronological)."""
    n = len(y); h = n // 2; res = y[:h] - p[:h]; out = {'plain': p[h:], 'uniform': p[h:] + np.quantile(res, LEVEL)}
    def cond(sc, se):
        edges = np.quantile(sc, np.linspace(0, 1, nb + 1)[1:-1]); bc, be = np.searchsorted(edges, sc), np.searchsorted(edges, se)
        q = np.array([np.quantile(res[bc == k], LEVEL) if (bc == k).sum() >= 20 else np.quantile(res, LEVEL) for k in range(nb)]); return p[h:] + q[be]
    out['level'] = cond(p[:h], p[h:])
    if sig is not None: out['signal'] = cond(sig[:h], sig[h:])
    return out, y[h:], 365 * 96 / (n - h)


ECO_MODELS = [MAIN, 'itransformer', 'it_ens2', 'pfn_ens2', 'fin_main', 'timemixer'] + [m for m in CLASSICAL if m in avail]
eco = []
for s in SITES_:
    y = actual(s)
    for m in ECO_MODELS:
        for sd in SEEDS:
            p = pred(m, s, sd)
            if p is None: continue
            B, ye, ann = bids(p, y)
            eco.append(dict(site=s, model=m, seed=sd, cap=capacity(s), rmse_mw=float(np.sqrt(np.mean((p - y) ** 2))), **{f'cost_{k}': imb_cost(b, ye) * ann for k, b in B.items()}))
eco = pd.DataFrame(eco)
if len(eco):
    E = eco.groupby(['model', 'site']).mean(numeric_only=True).reset_index()
    E['best_cls'] = False
    for s in SITES_:
        if s in best_cls: E.loc[(E.site == s) & (E.model == best_cls[s]['model']), 'best_cls'] = True
    capsum = sum(capacity(s) for s in SITES_)
    tot = lambda m, col: float(E[E.model == m][col].sum())
    ecoN = {}
    for m in ECO_MODELS:
        if m in set(E.model): ecoN[m] = dict(plain=tot(m, 'cost_plain'), uniform=tot(m, 'cost_uniform'), level=tot(m, 'cost_level'), sigma_mw=float(E[E.model == m].rmse_mw.sum()))
    E['val_cls'] = False
    for s in SITES_:
        if cls_val_model(s): E.loc[(E.site == s) & (E.model == cls_val_model(s)), 'val_cls'] = True
    bv = E[E.val_cls]; ecoN['best_classical'] = dict(plain=float(bv.cost_plain.sum()), uniform=float(bv.cost_uniform.sum()), level=float(bv.cost_level.sum()), sigma_mw=float(bv.rmse_mw.sum()))
    bc = E[E.best_cls]; ecoN['oracle_classical'] = dict(plain=float(bc.cost_plain.sum()), uniform=float(bc.cost_uniform.sum()), level=float(bc.cost_level.sum()), sigma_mw=float(bc.rmse_mw.sum()))
    ecoN['capacity_mw'] = capsum
    # reserve held against forecast error, fleet total (MW) and difference to PathFusionNet
    for m in list(ecoN):
        if isinstance(ecoN[m], dict): ecoN[m]['reserve_mw'] = Z_RES * ecoN[m]['sigma_mw']
    N['eco'] = ecoN
    # value of accuracy: imbalance cost per MW-yr vs nRMSE (pp), pooled with site fixed effects
    E['cost_per_mw'] = E.cost_plain / E.cap; E['rmse_pc'] = 100 * E.rmse_mw / E.cap
    Ed = E.copy(); Ed['c_dm'] = Ed.cost_per_mw - Ed.groupby('site').cost_per_mw.transform('mean'); Ed['r_dm'] = Ed.rmse_pc - Ed.groupby('site').rmse_pc.transform('mean')
    slope = float(np.sum(Ed.c_dm * Ed.r_dm) / np.sum(Ed.r_dm ** 2)); N['value_per_pp'] = slope  # USD per MW-yr per percentage point of nRMSE
    Ed['c_lv'] = (Ed.cost_level / Ed.cap) - (Ed.cost_level / Ed.cap).groupby(Ed.site).transform('mean')
    N['value_per_pp_level'] = float(np.sum(Ed.c_lv * Ed.r_dm) / np.sum(Ed.r_dm ** 2))
    rr = Ed[['c_dm', 'r_dm']]; N['value_fit_r2'] = float(np.corrcoef(rr.c_dm, rr.r_dm)[0, 1] ** 2)
    e = ecoN; V = {}
    V['res_pfn'], V['res_it'], V['res_cls'], V['res_it2'] = e[MAIN]['reserve_mw'], e['itransformer']['reserve_mw'], e['best_classical']['reserve_mw'], e['it_ens2']['reserve_mw']
    V['res_save_it'] = V['res_it'] - V['res_pfn']; V['res_save_cls'] = V['res_cls'] - V['res_pfn']; V['res_save_it_per_gw'] = 1000 * V['res_save_it'] / capsum
    for k in ('it', 'cls'):
        V[f'res_usd_{k}_lo'] = V[f'res_save_{k}'] * 8760 * 10 / 1e3; V[f'res_usd_{k}_hi'] = V[f'res_save_{k}'] * 8760 * 40 / 1e3   # thousand USD per year
    V['model_it'] = e['itransformer']['plain'] - e[MAIN]['plain']; V['model_cls'] = e['best_classical']['plain'] - e[MAIN]['plain']; V['model_it2'] = e['it_ens2']['plain'] - e[MAIN]['plain']
    V['model_it_level'] = e['itransformer']['level'] - e[MAIN]['level']
    V['rule_level'] = e[MAIN]['plain'] - e[MAIN]['level']; V['rule_uniform'] = e[MAIN]['plain'] - e[MAIN]['uniform']
    V['rule_level_pct'] = 100 * V['rule_level'] / e[MAIN]['plain']; V['rule_uniform_pct'] = 100 * V['rule_uniform'] / e[MAIN]['plain']; V['model_it_pct'] = 100 * V['model_it'] / e['itransformer']['plain']
    V['rule_vs_model'] = V['rule_level'] / V['model_it'] if V['model_it'] > 0 else float('nan')
    N['value'] = V
    V['model_t1'] = e['fin_main']['plain'] - e[MAIN]['plain']; V['model_ens2'] = e[MAIN]['plain'] - e['pfn_ens2']['plain']
    V['model_it2_level'] = e['it_ens2']['level'] - e[MAIN]['level']; V['model_cls_level'] = e['best_classical']['level'] - e[MAIN]['level']
    V['rule_level_it'] = e['itransformer']['plain'] - e['itransformer']['level']; V['rule_level_cls'] = e['best_classical']['plain'] - e['best_classical']['level']
    rows = [('best_classical', 'Best classical model per site (validation)', N['vs_best_classical']['rmse_pc']), ('itransformer', 'iTransformer', N['per_model']['itransformer']['rmse_pc']),
            ('it_ens2', 'Two iTransformers', N['per_model']['it_ens2']['rmse_pc']), (MAIN, r'\textbf{PathFusionNet (ours)}', N['pfn']['rmse_pc']),
            ('pfn_ens2', 'Two PathFusionNets', N['per_model']['pfn_ens2']['rmse_pc'])]
    L = [r'\begin{table}[!t]', r'\centering', r'\caption{Value of accuracy and of the bidding rule for the 14-site fleet (' + f"{capsum:.0f}" + r'\,MW). Reserve: $1.645\,\sigma$ summed over sites (MW). Annual imbalance cost (USD million) under plain bidding, uniform quantile shading, and level-conditioned shading (prices USD~75/25 per MWh for shortfall/surplus); mean of three seeds.}',
         r'\label{tab:value}', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}', r'\renewcommand{\arraystretch}{1.12}', r'\resizebox{\columnwidth}{!}{\begin{tabular}{lccccc}', r'\toprule',
         r'& & & \multicolumn{3}{c}{\cellcolor{pfnBHead}\textbf{Imbalance cost (USD M/yr)}} \\', r'\textbf{Forecaster} & \textbf{nRMSE} & \textbf{Reserve} & \cellcolor{pfnBBody}\textbf{plain} & \cellcolor{pfnBBody}\textbf{uniform} & \cellcolor{pfnBBody}\textbf{level} \\', r'\midrule']
    for k, lab, r_ in rows:
        L.append((r'\rowcolor{pfnOurs}' if k == MAIN else '') + f"{lab} & {r_:.2f} & {e[k]['reserve_mw']:.2f} & {e[k]['plain']/1e6:.3f} & {e[k]['uniform']/1e6:.3f} & {e[k]['level']/1e6:.3f} \\\\")
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']; open(os.path.join(TAB, 'tab_value.tex'), 'w').write('\n'.join(L))


# =========================================================================== robustness, disagreement, signal-conditioned bidding
ROB = os.path.join(OUT, 'robust')
rob_files = sorted(glob.glob(os.path.join(ROB, 'site*.csv')))
if len(rob_files) == 14:
    R = pd.concat([pd.read_csv(f) for f in rob_files]); R = R.groupby(['model', 'family', 'kind', 'level', 'site']).mean(numeric_only=True).reset_index()
    A = R.groupby(['model', 'family', 'kind', 'level']).rmse_pc.mean().reset_index()
    clean = A[A.family == 'clean'].set_index('model').rmse_pc
    A['ratio'] = A.apply(lambda r: r.rmse_pc / clean[r.model], axis=1)
    N['rob'] = {f"{r.model}|{r.family}|{r.kind}|{r.level}": dict(rmse_pc=float(r.rmse_pc), ratio=float(r.ratio)) for r in A.itertuples()}
    RL = {'pfn': 'PathFusionNet', 'pfn_aug': 'PathFusionNet+Aug', 'itransformer': 'iTransformer', 'lstm': 'LSTM', 'tcnn': 'TCNN', 'transformer': 'Transformer'}
    models = [m for m in RL if m in set(A.model)]
    PRINTED = []  # conditions shown in Tables S5-S7; the most-robust counts use exactly these
    def rtable(rows, caption, label, fname):
        L = [r'\begin{table*}[!t]', r'\centering', r'\caption{' + caption + '}', r'\label{' + label + '}', r'\footnotesize', r'\renewcommand{\arraystretch}{1.08}', r'\resizebox{\textwidth}{!}{\begin{tabular}{l' + 'c' * len(models) + '}', r'\toprule',
             r'\textbf{Condition} & ' + ' & '.join(r'\textbf{' + RL[m] + '}' for m in models) + r' \\', r'\midrule']
        for lab, key in rows:
            if key is None: L.append(r'\multicolumn{' + str(1 + len(models)) + r'}{l}{\emph{' + lab + r'}} \\'); continue
            if key[0] != 'clean' and key not in PRINTED: PRINTED.append(key)
            vals = {m: A[(A.model == m) & (A.family == key[0]) & (A.kind == key[1]) & (np.isclose(A.level, key[2]))] for m in models}
            cells = []; vv = {m: (v.rmse_pc.iloc[0], v.ratio.iloc[0]) for m, v in vals.items() if len(v)}
            best = min(v[0] for v in vv.values()) if vv else None
            for m in models:
                if m not in vv: cells.append('--'); continue
                c = f'{vv[m][0]:.2f} ({vv[m][1]:.2f})'; cells.append(r'\textbf{' + c + '}' if abs(vv[m][0] - best) < 1e-9 else c)
            L.append(lab + ' & ' + ' & '.join(cells) + r' \\')
        L += [r'\bottomrule', r'\end{tabular}}', r'\end{table*}']; open(os.path.join(TAB, fname), 'w').write('\n'.join(L))
    rtable([('Clean test period', ('clean', 'clean', 0.0)), ('Random (MCAR) missing telemetry, forward-fill imputation', None)] + [(f'\\quad {int(r*100)}\\% missing', ('missing', 'mcar', r)) for r in [0.05, 0.1, 0.2, 0.3, 0.5]] +
           [('Block outages (1--12 h, all channels), forward-fill imputation', None)] + [(f'\\quad {int(r*100)}\\% missing', ('missing', 'block', r)) for r in [0.05, 0.1, 0.2, 0.3, 0.5]],
           r'Robustness to missing telemetry (chronological protocol, seed 42). Inputs of the test period are corrupted in the raw sensor domain, imputed by forward filling, and mapped through the unchanged scalers; no model is retrained. Entries: nRMSE in \% of capacity averaged over the 14 sites and three corruption seeds (ratio to the clean nRMSE); bold: best per row.', 'tab:missing', 'tab_missing.tex')
    rtable([('Clean test period', ('clean', 'clean', 0.0)), ('Additive drift on all meteorological channels (fraction of range at the end of the period)', None)] + [(f'\\quad ramp to {int(l*100)}\\%', ('drift', 'ramp', l)) for l in [0.05, 0.1, 0.2]] +
           [('Gain error on the key sensor', None)] + [(f'\\quad gain {l:+.0%}'.replace('%', '\\%'), ('drift', 'gain', l)) for l in [0.1, 0.2, -0.1]] +
           [('Stuck-at fault on the key sensor (2--24 h blocks)', None)] + [(f'\\quad {int(l*100)}\\% of the time', ('drift', 'stuck', l)) for l in [0.1, 0.3]] +
           [('Gaussian noise on all channels', None)] + [(f'\\quad $\\sigma={int(l*100)}\\%$ of range', ('drift', 'noise', l)) for l in [0.01, 0.02, 0.05]],
           r'Robustness to simulated sensor faults (chronological protocol, seed 42; nRMSE in \% of capacity, ratio to the clean nRMSE in parentheses; bold: best per row).', 'tab:drift', 'tab_drift.tex')
    rtable([('Clean test period', ('clean', 'clean', 0.0)), (r'White-box FGSM ($\ell_\infty$ budget $\epsilon$, normalized inputs)', None)] + [(f'\\quad $\\epsilon={e}$', ('adv', 'fgsm', e)) for e in [0.005, 0.01, 0.02, 0.05]] +
           [('White-box PGD (10 steps)', None)] + [(f'\\quad $\\epsilon={e}$', ('adv', 'pgd', e)) for e in [0.005, 0.01, 0.02, 0.05]] +
           [('Transfer from the LSTM (lag inputs; window-only models not applicable)', None)] + [(f'\\quad $\\epsilon={e}$', ('adv', 'transfer_lstm', e)) for e in [0.01, 0.05]] +
           [('Transfer from iTransformer (window inputs; lag-only models not applicable)', None)] + [(f'\\quad $\\epsilon={e}$', ('adv', 'transfer_itr', e)) for e in [0.01, 0.05]],
           r'Robustness to adversarial inputs (chronological protocol, seed 42). White-box attacks use the gradient of each model with respect to all of its inputs; transfer attacks apply examples crafted on one model to the others that consume the same inputs, and the entry of the source model is its own white-box error. nRMSE in \% of capacity (ratio to clean); bold: best per row.', 'tab:adversarial', 'tab_adversarial.tex')
    # most-robust counts
    wins = {}
    for key in PRINTED:
        sub = A[(A.family == key[0]) & (A.kind == key[1]) & np.isclose(A.level, key[2]) & A.model.isin(models)]
        if len(sub): b = sub.loc[sub.rmse_pc.idxmin()].model; wins[b] = wins.get(b, 0) + 1
    N['rob_best_counts'] = {k: int(v) for k, v in wins.items()}; N['rob_nconds'] = len(PRINTED)
    N['rob_printed'] = [[k[0], k[1], float(k[2])] for k in PRINTED]
    N['rob_ranks'] = {}
    for key in [('missing', 'mcar', 0.3), ('missing', 'block', 0.3), ('missing', 'mcar', 0.5)]:
        sub = A[(A.family == key[0]) & (A.kind == key[1]) & np.isclose(A.level, key[2])].sort_values('rmse_pc'); N['rob_ranks']['|'.join(map(str, key))] = sub.model.tolist()
    # disagreement index and alternative risk signals (seed 42)
    cf, deciles, bidsig = [], [], []
    for s in SITES_:
        z = np.load(os.path.join(ROB, f'site{s}_diag.npz')); d = get_site(s)
        y = to_mw(z['actual'], d); p = to_mw(z['clean_pred'], d); reads = to_mw(z['clean_reads'], d); D = reads.std(1); g = z['clean_gates'].max(1)  # gate concentration
        itA, itB = pred('itransformer', s, 42), pred('itransformer', s, 43); spread = np.abs(itA - itB)
        e = np.abs(y - p); worst = e >= np.quantile(e, 0.95); top = D >= np.quantile(D, 0.9)
        def sig_stats(sg):
            t = sg >= np.quantile(sg, 0.9)
            return dict(auroc=float(roc_auc_score(worst, sg)), capture=float(worst[t].sum() / worst.sum()) if worst.sum() else np.nan, rho=float(stats.spearmanr(sg, e).correlation))
        cap = capacity(s)
        row = dict(site=s, type='solar' if s <= 8 else 'wind', rmse_top=100 * float(np.sqrt(np.mean((y[top] - p[top]) ** 2))) / cap, rmse_rest=100 * float(np.sqrt(np.mean((y[~top] - p[~top]) ** 2))) / cap,
                   best_override=100 * float(min(np.sqrt(np.mean((y[top] - reads[top, k]) ** 2)) for k in range(reads.shape[1]))) / cap,
                   mean_override=100 * float(np.mean([np.sqrt(np.mean((y[top] - reads[top, k]) ** 2)) for k in range(reads.shape[1])])) / cap,
                   inside=float(np.mean((p >= reads.min(1) - 1e-6) & (p <= reads.max(1) + 1e-6))),
                   ratio_block=float(to_mw(z['block30_reads'], d).std(1).mean() / D.mean()), ratio_ramp=float(to_mw(z['ramp20_reads'], d).std(1).mean() / D.mean()), ratio_pgd=float(to_mw(z['pgd02_reads'], d).std(1).mean() / D.mean()))
        for nm, sg in [('D', D), ('spread', spread), ('g', g), ('level', p)]:
            for k, v in sig_stats(sg).items(): row[f'{nm}_{k}'] = v
        cf.append(row)
        dec = pd.qcut(D, 10, labels=False, duplicates='drop')
        for k in range(10): deciles.append(dict(site=s, type=row['type'], decile=k + 1, rmse=100 * float(np.sqrt(np.mean((y[dec == k] - p[dec == k]) ** 2))) / cap))
        # signal-conditioned bidding for PathFusionNet seed 42
        B, ye, ann = bids(p, y, sig=D); B2, _, _ = bids(p, y, sig=g)
        Bs, _, _ = bids(itA, y, sig=spread)
        bidsig.append(dict(site=s, type=row['type'], plain=imb_cost(B['plain'], ye) * ann, uniform=imb_cost(B['uniform'], ye) * ann, level=imb_cost(B['level'], ye) * ann, D=imb_cost(B['signal'], ye) * ann,
                           g=imb_cost(B2['signal'], ye) * ann, it_plain=imb_cost(Bs['plain'], ye) * ann, it_level=imb_cost(Bs['level'], ye) * ann, it_spread=imb_cost(Bs['signal'], ye) * ann))
    CF = pd.DataFrame(cf); DEC = pd.DataFrame(deciles); BS = pd.DataFrame(bidsig)
    N['conflict'] = {t: CF[CF.type == t].mean(numeric_only=True).to_dict() if t != 'all' else CF.mean(numeric_only=True).to_dict() for t in ['solar', 'wind', 'all']}
    N['deciles'] = {t: DEC[DEC.type == t].groupby('decile').rmse.agg(['mean', 'std']).reset_index().to_dict('list') for t in ['solar', 'wind']}
    N['bid'] = {t: (BS[BS.type == t] if t != 'all' else BS).sum(numeric_only=True).to_dict() for t in ['solar', 'wind', 'all']}
    N['bid_wins_D_vs_uniform'] = int((BS.D < BS.uniform).sum()); N['bid_wins_level_vs_D'] = int((BS.level < BS.D).sum())
    CF.to_csv(os.path.join(TAB, 'conflict_sites.csv'), index=False); DEC.to_csv(os.path.join(TAB, 'deciles.csv'), index=False); BS.to_csv(os.path.join(TAB, 'bidding_sites.csv'), index=False)

# =========================================================================== long-tail regimes (seed-mean, % capacity)
def runs_len(mask):
    out = np.zeros(len(mask), dtype=int); i = 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]: j += 1
            out[i:j] = j - i; i = j
        else: i += 1
    return out

TAILM = [MAIN, 'itransformer', 'it_ens2', 'lstm', 'tcnn', 'transformer']
if all(m in avail for m in TAILM):
    rows = []
    for s in SITES_:
        d = get_site(s); raw = d['raw']; te = d['idx_test']; pos = te + N_LAGS; y = actual(s); cap = capacity(s)
        ks = key_sensor(raw, s); sens = raw[ks].values.astype(float); power = raw['Power(MW)'].values.astype(float); full_idx = raw.index
        trmask = np.zeros(len(raw), bool); trmask[: N_LAGS + len(d['idx_train'])] = True  # thresholds from the training period only
        reg = {}
        if s <= 8:
            day = sens > 0; dates = full_idx.normalize()
            dm = pd.Series(np.where(day, sens, np.nan), index=full_idx).groupby(dates).mean(); nday = pd.Series(day.astype(int), index=full_idx).groupby(dates).sum(); valid = nday >= 16
            trd = pd.Series(trmask, index=full_idx).groupby(dates).all()
            q10, q05 = dm[valid & trd].quantile(0.10), dm[valid & trd].quantile(0.05)
            reg['Overcast days (bottom 10\\% daily irradiance), daytime'] = dates.isin(dm[valid & (dm <= q10)].index) & day
            reg['Severely overcast days (bottom 5\\%), daytime'] = dates.isin(dm[valid & (dm <= q05)].index) & day
            od = (valid & (dm <= q10)); odr = pd.Series(runs_len(od.values.astype(bool)), index=od.index)
            reg['$\\geq 2$ consecutive overcast days, daytime'] = dates.isin(odr[odr >= 2].index) & day
            imax = np.nanpercentile(sens[trmask], 99); d1h = np.abs(sens - np.roll(sens, 4)); d1h[:4] = 0
            reg['Irradiance transition ($|\\Delta I|>30\\%$ of range in 1 h)'] = (d1h > 0.3 * imax) & day
        else:
            calm = sens < 3.0; rl = runs_len(calm)
            reg['Calm wind ($<3$ m/s)'] = calm; reg['Extended calm ($\\geq 6$ h)'] = rl >= 24; reg['Extended calm ($\\geq 12$ h)'] = rl >= 48; reg['Extended calm ($\\geq 24$ h)'] = rl >= 96
            reg['High wind ($>$95th percentile)'] = sens > np.nanpercentile(sens[trmask], 95)
            d2h = np.abs(sens - np.roll(sens, 8)); d2h[:8] = 0; reg['Wind ramp ($>5$ m/s in 2 h)'] = d2h > 5.0
        reg['Upper tail of generation ($\\geq$ 90th pct.)'] = power >= np.nanpercentile(power[trmask], 90)
        dp = np.abs(np.diff(power, prepend=power[0])); reg['Ramp tail ($|\\Delta P|$ $\\geq$ 95th pct.)'] = dp >= np.nanpercentile(dp[trmask], 95)
        reg['All test samples'] = np.ones(len(raw), bool)
        for nm, mask in reg.items():
            mm = np.asarray(mask)[pos]
            if mm.sum() < 30: continue
            for m in TAILM:
                r = [100 * np.sqrt(np.mean((pred(m, s, sd)[mm] - y[mm]) ** 2)) / cap for sd in SEEDS]
                rows.append(dict(site=s, type='solar' if s <= 8 else 'wind', regime=nm, model=m, n=int(mm.sum()), frac=float(mm.mean()), rmse=float(np.mean(r))))
    TL = pd.DataFrame(rows); TL.to_csv(os.path.join(TAB, 'tail_raw.csv'), index=False)
    ag = TL.groupby(['type', 'regime', 'model']).agg(rmse=('rmse', 'mean'), n=('n', 'sum'), frac=('frac', 'mean'), ns=('site', 'nunique')).reset_index()
    LAB = {MAIN: 'PathFusionNet', 'itransformer': 'iTransformer', 'it_ens2': '2$\\times$iTransformer', 'lstm': 'LSTM', 'tcnn': 'TCNN', 'transformer': 'Transformer'}
    L = [r'\begin{table*}[!t]', r'\centering', r'\caption{Long-tail and volatile operating regimes (chronological protocol; regime thresholds from the training period; nRMSE in \% of capacity, averaged over the sites of each technology and three seeds; share = fraction of test samples in the regime). $\Delta_{\text{iT}}$: relative nRMSE reduction of PathFusionNet over iTransformer; Degr.: nRMSE of PathFusionNet in the regime divided by its nRMSE on all test samples. A site with fewer than 30 samples in a regime is left out of that row, and a row is shown only if at most two sites are left out; $n$ and share refer to the included sites.}',
         r'\label{tab:longtail}', r'\footnotesize', r'\renewcommand{\arraystretch}{1.08}', r'\resizebox{\textwidth}{!}{\begin{tabular}{lcc' + 'c' * len(TAILM) + 'cc}', r'\toprule',
         r'\textbf{Regime} & \textbf{Share} & $n$ & ' + ' & '.join(r'\textbf{' + LAB[m] + '}' for m in TAILM) + r' & $\Delta_{\text{iT}}$ & \textbf{Degr.} \\', r'\midrule']
    N['tail'] = {}
    for typ, title in [('solar', 'Solar sites (1--8)'), ('wind', 'Wind sites (9--14)')]:
        L.append(r'\multicolumn{' + str(5 + len(TAILM)) + r'}{l}{\emph{' + title + r'}} \\')
        sub = ag[ag.type == typ]; ref = sub[(sub.regime == 'All test samples') & (sub.model == MAIN)].rmse.iloc[0]
        order = [r for r in dict.fromkeys(TL[TL.type == typ].regime) if r != 'All test samples'] + ['All test samples']
        for rg in order:
            t = sub[sub.regime == rg].set_index('model')
            if MAIN not in t.index or t.loc[MAIN].ns < (8 if typ == 'solar' else 6) - 2: continue
            vals = [t.loc[m].rmse for m in TAILM]; cells = [f'{v:.2f}' for v in vals]; k = int(np.argmin(vals)); cells[k] = r'\textbf{' + cells[k] + '}'
            dl = 100 * (1 - vals[0] / vals[1]); N['tail'][f'{typ}|{rg}'] = dict(vals=dict(zip(TAILM, vals)), d_it=dl, degr=vals[0] / ref, best=TAILM[k], frac=float(t.loc[MAIN].frac))
            L.append(f"{rg} & {100*t.loc[MAIN].frac:.1f}\\% & {int(t.loc[MAIN].n)} & " + ' & '.join(cells) + f" & {sgn(dl, 1)}\\% & {vals[0]/ref:.2f} \\\\")
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{table*}']; open(os.path.join(TAB, 'tab_longtail.tex'), 'w').write('\n'.join(L))

# =========================================================================== compute cost
tt = {}
for m in ['core_main', 'itransformer', 'fin_main', MAIN]:
    v = [float(P(m, s, sd)['z']['train_time']) for s in SITES_ for sd in SEEDS if P(m, s, sd) is not None]
    if v: tt[m] = float(np.mean(v))
r = P(MAIN, 1, 42)
if r is not None:
    N['compute'] = dict(params=int(r['z']['params']), params_it=int(P('itransformer', 1, 42)['z']['params']), params_lstmcnn=int(P('lstmcnn', 1, 42)['z']['params']), train_s=tt, lat_us=float(np.mean([float(P(MAIN, s, 42)['z']['lat_sample_ms']) * 1000 for s in SITES_ if P(MAIN, s, 42) is not None])))
N['test_period'] = {int(s): [str(get_site(s)['index'][get_site(s)['idx_test'][0]].date()), str(get_site(s)['index'][get_site(s)['idx_test'][-1]].date())] for s in SITES_}


def conv(o):
    if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [conv(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    return o
json.dump(conv(N), open(os.path.join(TAB, 'numbers.json'), 'w'), indent=1)
print('runs:', N['n_runs'], '| PFN nRMSE %:', round(N['pfn']['rmse_pc'], 3), '| vs best classical:', {k: round(v, 2) for k, v in N.get('vs_best_classical', {}).items() if isinstance(v, float)})
for m, c in N['cmp'].items(): print(f"  vs {m:12s} delta={c['delta']:+.2f}% [{c['ci'][0]:+.2f},{c['ci'][1]:+.2f}] p_t={c['p_t']:.3g} p_holm={c['p_holm']:.3g} wins={c['wins']}/{c['n']}" + (f" DM+={N['dm'][m]['better']} DM-={N['dm'][m]['worse']}" if m in N.get('dm', {}) else ''))
for m, c in N.get('ctrl', {}).items(): print(f"  ctrl {m:12s} delta={c['delta']:+.2f}% [{c['ci'][0]:+.2f},{c['ci'][1]:+.2f}] p_t={c['p_t']:.3g} wins={c['wins']}/{c['n']}")


# =========================================================================== supplementary tables S3, S8, S9
if 'dm_it_sites' in N:
    dms = {s: (t, p) for s, t, p in N['dm_it_sites']}
    L = [r'\begin{table}[!t]', r'\centering', r'\caption{Per-site errors in MW and Diebold--Mariano tests of PathFusionNet against iTransformer (chronological protocol; seed-averaged squared errors; Newey--West variance with a 24-h Bartlett window). Positive DM statistics favor PathFusionNet.}',
         r'\label{tab:dm}', r'\footnotesize', r'\setlength{\tabcolsep}{3.5pt}', r'\renewcommand{\arraystretch}{1.08}', r'\resizebox{\ifdim\width>\columnwidth\columnwidth\else\width\fi}{!}{\begin{tabular}{cccccccc}', r'\toprule',
         r'\textbf{Site} & \textbf{Cap.} & \multicolumn{2}{c}{\cellcolor{pfnAHead}\textbf{RMSE (MW)}} & \multicolumn{2}{c}{\cellcolor{pfnBHead}\textbf{MAE (MW)}} & \textbf{DM} & $p$ \\',
         r' & (MW) & \cellcolor{pfnABody}PFN & \cellcolor{pfnABody}iT & \cellcolor{pfnBBody}PFN & \cellcolor{pfnBBody}iT & & \\', r'\midrule']
    for s in SITES_:
        a = df[(df.site == s) & (df.model == MAIN)].iloc[0]; b = df[(df.site == s) & (df.model == 'itransformer')].iloc[0]; t, p = dms[s]
        L.append(f"{s} & {capacity(s):.0f} & {a.rmse_mw:.2f} & {b.rmse_mw:.2f} & {a.mae_mw:.2f} & {b.mae_mw:.2f} & {t:+.2f} & {pv(p)} \\\\")
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']; open(os.path.join(TAB, 'tab_dm.tex'), 'w').write('\n'.join(L))
if 'conflict' in N:
    C = N['conflict']
    L = [r'\begin{table}[!t]', r'\centering', r'\caption{Conflict diagnostics and label-free risk signals on the test period (seed 42; mean over the sites of each technology). AUROC: identification of the 5\% largest absolute errors; capture: share of those errors in the top decile of the signal (chance 0.10). nRMSE in \% of capacity.}',
         r'\label{tab:conflict}', r'\footnotesize', r'\renewcommand{\arraystretch}{1.08}', r'\resizebox{\ifdim\width>\columnwidth\columnwidth\else\width\fi}{!}{\begin{tabular}{lccc}', r'\toprule', r'\textbf{Quantity} & \textbf{Solar} & \textbf{Wind} & \textbf{All} \\', r'\midrule']
    for nm, lab in [('D', 'Disagreement index $D$'), ('g', r'Gate concentration $\max_k w_k$'), ('spread', 'Spread of two iTransformers'), ('level', r'Forecast level $\hat{y}_t$')]:
        L.append(r'\rowcolor{pfnAHead}\multicolumn{4}{l}{\emph{' + lab + r'}} \\')
        for k, kl in [('auroc', r'\quad AUROC, worst 5\%'), ('capture', r'\quad capture by the top decile'), ('rho', r'\quad Spearman $\rho$ with $|e|$')]:
            L.append(kl + ' & ' + ' & '.join(f"{C[t][f'{nm}_{k}']:.2f}" for t in ['solar', 'wind', 'all']) + r' \\')
    L.append(r'\rowcolor{pfnBHead}\multicolumn{4}{l}{\emph{Resolution of conflicts (top decile of $D$)}} \\')
    for k, kl in [('rmse_rest', r'\quad nRMSE, bottom 90\% of $D$'), ('rmse_top', r'\quad nRMSE, top 10\% of $D$'), ('best_override', r'\quad nRMSE of the best single-candidate override'),
                  ('mean_override', r'\quad nRMSE of the average override'), ('inside', r'\quad forecast inside the range of the candidates')]:
        L.append(kl + ' & ' + ' & '.join(f"{C[t][k]:.2f}" for t in ['solar', 'wind', 'all']) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']; open(os.path.join(TAB, 'tab_conflict.tex'), 'w').write('\n'.join(L))
    B = N['bid']
    L = [r'\begin{table}[!t]', r'\centering', r'\caption{Signal-conditioned bidding (seed 42; quantiles calibrated on the first half of the test period and evaluated on the second; prices USD~75/25 per MWh for shortfall/surplus). Annual imbalance cost in USD million summed over the sites of each technology; in parentheses, the reduction in \% relative to plain bidding with the same forecaster.}',
         r'\label{tab:bidding}', r'\footnotesize', r'\setlength{\tabcolsep}{4pt}', r'\renewcommand{\arraystretch}{1.08}', r'\resizebox{\ifdim\width>\columnwidth\columnwidth\else\width\fi}{!}{\begin{tabular}{lccc}', r'\toprule', r'\textbf{Rule} & \textbf{Solar} & \textbf{Wind} & \textbf{All} \\', r'\midrule',
         r'\rowcolor{pfnAHead}\multicolumn{4}{l}{\emph{PathFusionNet forecast}} \\']
    def rowb(lab, key, base):
        return lab + ' & ' + ' & '.join(f"{B[t][key]/1e6:.3f}" + ('' if key == base else " (" + num(100*(1-B[t][key]/B[t][base]), 1) + ")") for t in ['solar', 'wind', 'all']) + r' \\'
    for key, lab in [('plain', r'Plain bid $b_t=\hat{y}_t$'), ('uniform', 'Uniform shading'), ('level', 'Shading by forecast level'), ('D', 'Shading by $D$'), ('g', r'Shading by $\max_k w_k$')]:
        L.append(rowb(lab, key, 'plain'))
    L.append(r'\rowcolor{pfnBHead}\multicolumn{4}{l}{\emph{iTransformer forecast}} \\')
    for key, lab in [('it_plain', 'Plain bid'), ('it_level', 'Shading by forecast level'), ('it_spread', 'Shading by two-iTransformer spread')]:
        L.append(rowb(lab, key, 'it_plain'))
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']; open(os.path.join(TAB, 'tab_bidding.tex'), 'w').write('\n'.join(L))
json.dump(conv(N), open(os.path.join(TAB, 'numbers.json'), 'w'), indent=1)

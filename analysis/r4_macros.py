"""Writes outputs/tables/r4_macros.tex (one \\newcommand per number) from outputs/tables/numbers.json.
PathFusionNet = the sequence-input multi-path core (MAIN in r4_analysis.py). p-value macros expand to a
complete math expression such as $p=0.010$ or $p<0.001$; signed macros carry their sign in math mode."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from r4common import TAB

N = json.load(open(os.path.join(TAB, 'numbers.json')))
M = {}


def P(p):
    if p is None or (isinstance(p, float) and np.isnan(p)): return '--'
    return '$p<0.001$' if p < 0.001 else (f'$p={p:.3f}$' if p < 0.01 else f'$p={p:.2f}$')


def f(x, d=2): return f'{x:.{d}f}'
def sg(x, d=2): return ('$+' if x >= 0 else '$-') + f'{abs(x):.{d}f}$'
def ci(c, d=1): return (f"[{c['ci'][0]:.{d}f}, {c['ci'][1]:.{d}f}]\\%").replace('[-', '[$-$').replace(', -', ', $-$')
def big(n): return f'{n:,}'.replace(',', '{,}')


pf = N['pfn']; cmp = N['cmp']; ctrl = N['ctrl']; dm = N['dm']; dmc = N.get('dm_ctrl', {}); V = N.get('value', {}); E = N.get('eco', {}); A = N['ablation']; PM = N['per_model']
# ---------------------------------------------------------------- general
M['PfnRmse'] = f(pf['rmse_pc']); M['PfnRmseSolar'] = f(pf['rmse_pc_solar']); M['PfnRmseWind'] = f(pf['rmse_pc_wind']); M['SeedSD'] = f(pf['seed_sd_pc'], 3)
M['CapTotal'] = big(sum([50, 130, 30, 130, 110, 35, 30, 30, 99, 200, 99, 66, 36, 96])); M['ZeroShare'] = f(N['zero_share'], 0); M['NRuns'] = big(N['n_runs'])
# ---------------------------------------------------------------- recent forecasters
it = cmp['itransformer']
M['ItDelta'] = f(it['delta'], 1); M['ItCI'] = ci(it); M['ItPH'] = P(it['pw_holm']); M['ItWins'] = str(it['wins']); M['ItRmse'] = f(PM['itransformer']['rmse_pc'])
M['ItDmBetter'] = str(dm['itransformer']['better']); M['ItDmWorse'] = str(dm['itransformer']['worse']); M['ItSolar'] = f(it['solar'], 1); M['ItWind'] = f(it['wind'], 1)
for k, key in [('Tm', 'timemixer'), ('Pt', 'patchtst'), ('Dt', 'difftime')]:
    M[f'{k}Delta'] = f(cmp[key]['delta'], 1); M[f'{k}PH'] = P(cmp[key]['pw_holm'])
M['RecentPHMax'] = f(max(cmp[k]['pw_holm'] for k in ('itransformer', 'timemixer', 'patchtst', 'difftime')), 2)
# ---------------------------------------------------------------- classical
c = N['vs_best_classical']
M['ClsDelta'] = f(c['rmse'], 1); M['ClsCI'] = ci(c); M['ClsP'] = P(c['p']); M['ClsWins'] = str(c['wins']); M['ClsRmse'] = f(c['rmse_pc'])
M['ClsDeltaSolar'] = f(c['rmse_solar'], 1); M['ClsDeltaWind'] = sg(c['rmse_wind'], 1); M['ClsMae'] = f(c['mae'], 1)
M['ClsDmBetter'] = str(dm['cls_val']['better']); M['ClsDmWorse'] = str(dm['cls_val']['worse'])
M['ClsNArch'] = str(len(set(c['best_models'].values()))); M['ClsSameOracle'] = str(c['same_as_oracle'])
o = N['vs_oracle_classical']; M['ClsOrDelta'] = f(o['rmse'], 1); M['ClsOrP'] = P(o['p_w']); M['ClsOrRmse'] = f(o['rmse_pc'])
ic = N['it_vs_best_classical']; M['ItVsCls'] = sg(ic['delta'], 1); M['ItVsClsP'] = P(ic['p_w']); M['ItVsClsSolar'] = sg(ic['solar'], 1); M['ItVsClsWind'] = sg(ic['wind'], 1)
fixed = {m: cmp[m] for m in ['cnn', 'lstm', 'lstmcnn', 'icb', 'tcnn', 'transformer', 'etsformer', 'informer', 'xlstm']}
M['ClsFixedMin'] = f(min(v['delta'] for v in fixed.values()), 1); M['ClsFixedMax'] = f(max(v['delta'] for v in fixed.values()), 1)
M['ClsFixedWinsMin'] = str(min(v['wins'] for v in fixed.values())); M['ClsFixedPHMax'] = f(max(v['pw_holm'] for v in fixed.values()), 2)
M['ClsFixedDmWorseMax'] = str(max(dm[m]['worse'] for m in fixed)); M['ClsFixedDmWorseN'] = str(sum(dm[m]['worse'] > 0 for m in fixed))
M['LstmCnnDelta'] = f(cmp['lstmcnn']['delta'], 1); M['LstmCnnRmse'] = f(PM['lstmcnn']['rmse_pc'])
M['DmWorseTotal'] = str(sum(v['worse'] for k, v in dm.items() if k != 'cls_val')); M['DmTotal'] = str(sum(v['n'] for k, v in dm.items() if k != 'cls_val'))
# ---------------------------------------------------------------- ensembles and the iTransformer as a second expert
M['ItTwoRmse'] = f(PM['it_ens2']['rmse_pc']); M['ItTwoVsIt'] = f(N['it_ens2_vs_it']['delta'], 1)
M['ItTwoDelta'] = f(ctrl['it_ens2']['delta'], 1); M['ItTwoP'] = P(ctrl['it_ens2']['p_w']); M['ItTwoWins'] = str(ctrl['it_ens2']['wins'])
M['ItTwoDmBetter'] = str(dmc['it_ens2']['better']); M['ItTwoDmWorse'] = str(dmc['it_ens2']['worse'])
e2 = N['ens2_vs_ens2']; M['EnsDelta'] = f(e2['delta'], 1); M['EnsCI'] = ci(e2); M['EnsP'] = P(e2['p_w']); M['EnsWins'] = str(e2['wins'])
M['EnsDmBetter'] = str(N['dm_ens2_vs_ens2']['better']); M['EnsDmWorse'] = str(N['dm_ens2_vs_ens2']['worse']); M['PfnTwoRmse'] = f(PM['pfn_ens2']['rmse_pc'])
M['PfnTwoGain'] = f(-ctrl['pfn_ens2']['delta'], 1)
M['ExpGateDelta'] = sg(ctrl['fin_seq']['delta'], 1); M['ExpGateP'] = P(ctrl['fin_seq']['p_w']); M['ExpGateRmse'] = f(PM['fin_seq']['rmse_pc'])
M['ExpAvgDelta'] = sg(ctrl['avg_seq']['delta'], 1); M['ExpAvgP'] = P(ctrl['avg_seq']['p_w'])
M['CorrCoreIt'] = f(N['err_corr']['core_vs_it']); M['CorrItIt'] = f(N['err_corr']['it_vs_it'])
# ---------------------------------------------------------------- single-token input (previous version) and the first-round R4 model
M['TOneDelta'] = f(ctrl['core_main']['delta'], 1); M['TOneP'] = P(ctrl['core_main']['p_w']); M['TOneWins'] = str(ctrl['core_main']['wins'])
M['TOneFusedDelta'] = f(ctrl['fin_main']['delta'], 1); M['TOneFusedP'] = P(ctrl['fin_main']['p_w'])
M['TOneFusedVsIt'] = f(N['t1_vs_it']['delta'], 1); M['TOneFusedVsItTwo'] = sg(N['t1_vs_it2']['delta'], 1); M['TOneFusedVsItTwoP'] = P(N['t1_vs_it2']['p_w'])
M['TOneRmse'] = f(PM['core_main']['rmse_pc']); M['TOneFusedRmse'] = f(PM['fin_main']['rmse_pc'])
# ---------------------------------------------------------------- ablation of the sequence core
def abl(k): return A[k]['cmp'] if k in A and 'cmp' in A[k] else None
def ph(c): return c.get('p_holm', c['p_w'])   # Holm-adjusted over the rows of the ablation table
if abl('core_seqk3711'): M['AblKDelta'] = sg(abl('core_seqk3711')['delta'], 1); M['AblKP'] = P(ph(abl('core_seqk3711'))); M['AblKWind'] = sg(abl('core_seqk3711')['wind'], 1); M['AblKAbs'] = f(abs(abl('core_seqk3711')['delta']), 1); M['AblKWindAbs'] = f(abs(abl('core_seqk3711')['wind']), 1); M['AblKWins'] = str(abl('core_seqk3711')['wins'])
paths = {k: abl(k) for k in ['core_seq_nodirect', 'core_seq_nolstm', 'core_seq_nogru', 'core_seq_noconv', 'core_seq_noattn', 'core_seq_norec'] if abl(k)}
if len(paths) == 6:
    M['AblPathMin'] = f(min(v['delta'] for v in paths.values()), 1); M['AblPathMax'] = f(max(v['delta'] for v in paths.values()), 1)
    M['AblPathPMin'] = f(min(ph(v) for v in paths.values()), 3)
    for k, nm in [('core_seq_nodirect', 'Direct'), ('core_seq_nolstm', 'Lstm'), ('core_seq_nogru', 'Gru'), ('core_seq_noconv', 'Conv'), ('core_seq_noattn', 'Attn'), ('core_seq_norec', 'Rec')]:
        M[f'Abl{nm}'] = sg(paths[k]['delta'], 1); M[f'Abl{nm}P'] = P(ph(paths[k])); M[f'Abl{nm}Wins'] = str(paths[k]['wins'])
        M[f'Abl{nm}Solar'] = sg(paths[k]['solar'], 1); M[f'Abl{nm}Wind'] = sg(paths[k]['wind'], 1); M[f'Abl{nm}Praw'] = P(paths[k]['p_w'])
        M[f'Abl{nm}Abs'] = f(abs(paths[k]['delta']), 1); M[f'Abl{nm}WindAbs'] = f(abs(paths[k]['wind']), 1); M[f'Abl{nm}SolarAbs'] = f(abs(paths[k]['solar']), 1)
gates = {k: abl(k) for k in ['core_seq_gate_equal', 'core_seq_gate_fixed', 'core_seq_temp_fixed'] if abl(k)}
if len(gates) == 3:
    for k, nm in [('core_seq_gate_equal', 'Equal'), ('core_seq_gate_fixed', 'Fixed'), ('core_seq_temp_fixed', 'Temp')]:
        M[f'AblGate{nm}'] = sg(gates[k]['delta'], 1); M[f'AblGate{nm}P'] = P(ph(gates[k])); M[f'AblGate{nm}Wins'] = str(gates[k]['wins'])
        M[f'AblGate{nm}Solar'] = sg(gates[k]['solar'], 1); M[f'AblGate{nm}Wind'] = sg(gates[k]['wind'], 1); M[f'AblGate{nm}Abs'] = f(abs(gates[k]['delta']), 1)
# the text cites Table IV for these rows, so it reports the Holm-adjusted p of that table
for k, nm in [('core_main', 'TOneP'), ('fin_main', 'TOneFusedP'), ('fin_seq', 'AblExpGateP'), ('avg_seq', 'AblExpAvgP')]:
    if abl(k): M[nm] = P(ph(abl(k)))
# ---------------------------------------------------------------- ex-ante information set
if 'exante' in N:
    X = N['exante']; XC = N['exante_cmp']; xm = [k for k in X if k.startswith('core_seq')][0]
    M['XPfn'] = f(X[xm]['rmse_pc']); M['XIt'] = f(X['itransformer@x']['rmse_pc']); M['XItDelta'] = f(XC['itransformer@x']['delta'], 1)
    M['XItP'] = P(XC['itransformer@x']['p_w']); M['XItWins'] = str(XC['itransformer@x']['wins']); M['XClsDelta'] = sg(N['exante_cls']['delta'], 1); M['XClsWins'] = str(N['exante_cls']['wins'])
    M['XPfnRise'] = f(100 * (X[xm]['rmse_pc'] / pf['rmse_pc'] - 1), 0); M['XItRise'] = f(100 * (X['itransformer@x']['rmse_pc'] / PM['itransformer']['rmse_pc'] - 1), 0)
    M['XItDeltaSg'] = sg(XC['itransformer@x']['delta'], 1); M['XItCI'] = ci(XC['itransformer@x'])
    M['XLstm'] = f(X['lstm@x']['rmse_pc']); M['XLstmDelta'] = sg(XC['lstm@x']['delta'], 1); M['XLstmP'] = P(XC['lstm@x']['p_w']); M['XLstmWins'] = str(XC['lstm@x']['wins'])
    M['XTransformer'] = f(X['transformer@x']['rmse_pc']); M['XTransformerDelta'] = sg(XC['transformer@x']['delta'], 1); M['XTransformerP'] = P(XC['transformer@x']['p_w'])
    M['XLstmRise'] = f(100 * (X['lstm@x']['rmse_pc'] / PM['lstm']['rmse_pc'] - 1), 0)
# ---------------------------------------------------------------- compute
cp = N.get('compute', {})
if cp:
    M['Params'] = f(cp['params'] / 1e6, 2); M['ParamsItTwo'] = f(2 * cp['params_it'] / 1e6, 2); M['ParamsLstmCnn'] = f(cp['params_lstmcnn'] / 1e3, 0)
    M['TrainCore'] = f(cp['train_s']['core_seq'], 0); M['TrainExpert'] = f(cp['train_s']['itransformer'], 0); M['TrainTOne'] = f(cp['train_s']['core_main'], 0); M['Latency'] = f(cp['lat_us'], 0)
# ---------------------------------------------------------------- value of accuracy and of the bidding rule
if V:
    M['ResPfn'] = f(V['res_pfn'], 2); M['ResIt'] = f(V['res_it'], 2); M['ResItTwo'] = f(V['res_it2'], 2); M['ResCls'] = f(V['res_cls'], 2)
    M['ResItMW'] = f(V['res_save_it'], 1); M['ResClsMW'] = f(V['res_save_cls'], 1); M['ResItPerGW'] = f(V['res_save_it_per_gw'], 1)
    M['ResItUsdLo'] = f(V['res_usd_it_lo'], 0); M['ResItUsdHi'] = f(V['res_usd_it_hi'], 0)
    for k, key in [('Pfn', 'core_seq'), ('It', 'itransformer'), ('ItTwo', 'it_ens2'), ('Cls', 'best_classical'), ('TOne', 'fin_main'), ('PfnTwo', 'pfn_ens2')]:
        M[f'Cost{k}Plain'] = f(E[key]['plain'] / 1e6, 2); M[f'Cost{k}Level'] = f(E[key]['level'] / 1e6, 2)
    M['ValModelIt'] = f(V['model_it'] / 1e3, 0); M['ValModelItPct'] = f(V['model_it_pct'], 1); M['ValModelCls'] = f(V['model_cls'] / 1e3, 0); M['ValModelItTwo'] = f(V['model_it2'] / 1e3, 0)
    M['ValModelItLevel'] = f(V['model_it_level'] / 1e3, 0); M['ValModelClsLevel'] = f(V['model_cls_level'] / 1e3, 0); M['ValModelItTwoLevel'] = f(V['model_it2_level'] / 1e3, 0)
    M['ValTOnePlainAbs'] = f(abs(V['model_t1']) / 1e3, 0); M['ValTOneLevel'] = f((E['fin_main']['level'] - E['core_seq']['level']) / 1e3, 0)
    M['ValRuleM'] = f(V['rule_level'] / 1e6, 2); M['ValRuleItM'] = f(V['rule_level_it'] / 1e6, 2); M['ValRuleClsM'] = f(V['rule_level_cls'] / 1e6, 2)
    rules = [V['rule_level'], V['rule_level_it'], V['rule_level_cls']]
    M['ValRuleRangeLo'] = f(min(rules) / 1e6, 1); M['ValRuleRangeHi'] = f(max(rules) / 1e6, 1)
    M['BidLevel'] = f(V['rule_level_pct'], 1); M['BidUniform'] = f(V['rule_uniform_pct'], 1)
    M['RuleVsModel'] = f(V['rule_level'] / V['model_it_level'], 0)   # rule value / accuracy value, both with the level rule
    M['ValPerPP'] = f(N['value_per_pp'], 0); M['ValFitRsq'] = f(N['value_fit_r2'], 2)
    M['ValPerPPFleet'] = f(N['value_per_pp'] * 1141 / 1e6, 2)
# ---------------------------------------------------------------- gates
if 'gate_stats' in N:
    G = N['gate_stats']; ci_ = G['names'].index('convolution'); li = G['names'].index('LSTM')
    M['GateConvSolar'] = f(100 * G['solar'][ci_], 0); M['GateConvWind'] = f(100 * G['wind'][ci_], 0); M['GateLstmSolar'] = f(100 * G['solar'][li], 0)
    M['GateSeedSdSolar'] = f(G['seed_sd_solar']); M['GateSeedSdWind'] = f(G['seed_sd_wind']); M['GateUnstableSolar'] = str(G['unstable_solar']); M['GateUnstableWind'] = str(G['unstable_wind'])
    M['GateLstmWind'] = f(100 * G['wind'][li], 0); M['GateDomMin'] = f(100 * G['dom_min'], 0); M['GateDomMax'] = f(100 * G['dom_max'], 0); M['GateSdWithin'] = f(G['dom_sd_within'])
# ---------------------------------------------------------------- feature attribution
if 'attribution' in N:
    for t, k in (('solar', 'Sol'), ('wind', 'Wnd')):
        a_ = N['attribution'][t]
        for key, nm in [('power', 'Power'), ('cov_t', 'Cov'), ('window_meteo', 'Win'), ('cov_irr', 'Irr'), ('ph_t1', 'PhOne'), ('ph_far', 'PhFar')]:
            if key in a_: M[f'Attr{k}{nm}'] = f(100 * a_[key], 0)
# ---------------------------------------------------------------- long-tail regimes
if 'tail' in N:
    T_ = {k: v for k, v in N['tail'].items() if 'All test samples' not in k}
    def tk(typ, sub): return next(v for k, v in T_.items() if k.startswith(typ + '|') and sub in k)
    M['TailN'] = str(len(T_)); M['TailWinsIt'] = str(sum(v['d_it'] > 0 for v in T_.values()))
    M['TailRampDegrSol'] = f(tk('solar', 'Ramp tail')['degr'], 1); M['TailRampDegrWnd'] = f(tk('wind', 'Ramp tail')['degr'], 1)
    M['TailTransDegr'] = f(tk('solar', 'Irradiance transition')['degr'], 1); M['TailWindRampDegr'] = f(tk('wind', 'Wind ramp')['degr'], 1)
    M['TailWindRampDit'] = f(tk('wind', 'Wind ramp')['d_it'], 1); M['TailHighWindDit'] = f(tk('wind', 'High wind')['d_it'], 1)
    M['TailCalmDit'] = sg(tk('wind', 'Calm wind')['d_it'], 1); M['TailCalmAbs'] = f(abs(tk('wind', 'Calm wind')['d_it']), 1)
    M['TailOvercastDit'] = f(tk('solar', 'Overcast days (bottom 10')['d_it'], 1); M['TailRampDitSol'] = f(tk('solar', 'Ramp tail')['d_it'], 1); M['TailRampDitWnd'] = f(tk('wind', 'Ramp tail')['d_it'], 1)
    worst = [k.split('|')[1] for k, v in T_.items() if v['d_it'] <= 0]; M['TailLossN'] = str(len(worst))
    M['TailWndUpAbs'] = f(abs(tk('wind', 'Upper tail')['d_it']), 1)

# ---------------------------------------------------------------- robustness (seed 42, mean of 14 sites and three corruption seeds)
if 'rob' in N:
    RB = N['rob']
    def rb(m, fam, kind, lvl, key='rmse_pc'):
        k = f'{m}|{fam}|{kind}|{float(lvl)}'; return RB[k][key] if k in RB else None
    MODELS = ['pfn', 'pfn_aug', 'itransformer', 'lstm', 'tcnn', 'transformer']
    def best_at(fam, kind, lvl, models=MODELS):
        v = {m: rb(m, fam, kind, lvl) for m in models if rb(m, fam, kind, lvl) is not None}; return min(v, key=v.get)
    M['RobMcarBestUpTo'] = str(max([0] + [int(100 * l) for l in (0.05, 0.1, 0.2, 0.3, 0.5) if best_at('missing', 'mcar', l) == 'pfn']))
    M['RobMcarThirtyPfn'] = f(rb('pfn', 'missing', 'mcar', 0.3)); M['RobMcarThirtyIt'] = f(rb('itransformer', 'missing', 'mcar', 0.3)); M['RobMcarThirtyRatio'] = f(rb('pfn', 'missing', 'mcar', 0.3, 'ratio'))
    M['RobMcarFiftyPfn'] = f(rb('pfn', 'missing', 'mcar', 0.5)); M['RobMcarFiftyIt'] = f(rb('itransformer', 'missing', 'mcar', 0.5)); M['RobMcarFiftyRatio'] = f(rb('pfn', 'missing', 'mcar', 0.5, 'ratio'))
    M['RobBlockFiveRatio'] = f(rb('pfn', 'missing', 'block', 0.05, 'ratio')); M['RobBlockThirtyPfn'] = f(rb('pfn', 'missing', 'block', 0.3)); M['RobBlockThirtyRatio'] = f(rb('pfn', 'missing', 'block', 0.3, 'ratio'))
    spread_ = [(max(v) - min(v)) / min(v) for l in (0.05, 0.1, 0.2, 0.3, 0.5) for v in [[rb(m, 'missing', 'block', l) for m in ('pfn', 'pfn_aug', 'itransformer', 'lstm', 'transformer')]]]
    M['RobBlockSpread'] = f(100 * max(spread_), 0)
    M['RobRampFivePfn'] = f(rb('pfn', 'drift', 'ramp', 0.05)); M['RobRampFiveIt'] = f(rb('itransformer', 'drift', 'ramp', 0.05))
    M['RobRampTwentyPfn'] = f(rb('pfn', 'drift', 'ramp', 0.2)); M['RobRampTwentyIt'] = f(rb('itransformer', 'drift', 'ramp', 0.2))
    M['RobGainTwentyRatio'] = f(rb('pfn', 'drift', 'gain', 0.2, 'ratio'))
    M['RobStuckThirtyPfn'] = f(rb('pfn', 'drift', 'stuck', 0.3)); M['RobStuckThirtyAug'] = f(rb('pfn_aug', 'drift', 'stuck', 0.3)); M['RobStuckThirtyIt'] = f(rb('itransformer', 'drift', 'stuck', 0.3))
    M['RobNoiseTwoPfn'] = f(rb('pfn', 'drift', 'noise', 0.02)); M['RobNoiseTwoLstm'] = f(rb('lstm', 'drift', 'noise', 0.02)); M['RobNoiseTwoIt'] = f(rb('itransformer', 'drift', 'noise', 0.02))
    for m, nm in [('pfn', 'Pfn'), ('itransformer', 'It'), ('lstm', 'Lstm'), ('pfn_aug', 'Aug'), ('tcnn', 'Tcnn')]:
        M[f'RobPgdFive{nm}'] = f(rb(m, 'adv', 'pgd', 0.05)); M[f'RobPgdFive{nm}Ratio'] = f(rb(m, 'adv', 'pgd', 0.05, 'ratio'))
    M['RobTransferFivePfn'] = f(rb('pfn', 'adv', 'transfer_itr', 0.05)); M['RobTransferFiveAug'] = f(rb('pfn_aug', 'adv', 'transfer_itr', 0.05))
    M['RobAugClean'] = f(rb('pfn_aug', 'clean', 'clean', 0.0)); M['RobAugCleanCost'] = f(100 * (rb('pfn_aug', 'clean', 'clean', 0.0) / rb('pfn', 'clean', 'clean', 0.0) - 1), 0)
    M['RobAugPgdGain'] = f(100 * (1 - rb('pfn_aug', 'adv', 'pgd', 0.05) / rb('pfn', 'adv', 'pgd', 0.05)), 0)
    bc = N['rob_best_counts']; M['RobNConds'] = str(N['rob_nconds']); M['RobBestPfn'] = str(bc.get('pfn', 0)); M['RobBestLstm'] = str(bc.get('lstm', 0))
    M['RobBestTransformer'] = str(bc.get('transformer', 0)); M['RobBestAug'] = str(bc.get('pfn_aug', 0)); M['RobBestIt'] = str(bc.get('itransformer', 0))
    # fault and attack conditions printed in Tables S6-S7 that both models face (the iTransformer entry of the
    # transfer-from-iTransformer rows is its own white-box error, so those rows are excluded)
    conds = [(fa, ki, str(float(lv))) for fa, ki, lv in N['rob_printed'] if fa in ('drift', 'adv')]
    both = [c for c in conds if f'pfn|{"|".join(c)}' in RB and f'itransformer|{"|".join(c)}' in RB and c[1] != 'transfer_itr']
    M['RobPfnBeatsIt'] = str(sum(RB[f'pfn|{"|".join(c)}']['rmse_pc'] < RB[f'itransformer|{"|".join(c)}']['rmse_pc'] for c in both)); M['RobPfnItN'] = str(len(both))
# ---------------------------------------------------------------- disagreement index and label-free risk signals (seed 42)
if 'conflict' in N:
    C = N['conflict']
    for nm, key in [('D', 'D'), ('Level', 'level'), ('Spread', 'spread'), ('G', 'g')]:
        M[f'Conf{nm}Auroc'] = f(C['all'][f'{key}_auroc']); M[f'Conf{nm}AurocSolar'] = f(C['solar'][f'{key}_auroc']); M[f'Conf{nm}AurocWind'] = f(C['wind'][f'{key}_auroc'])
        M[f'Conf{nm}Capture'] = f(C['all'][f'{key}_capture'])
    M['ConfTop'] = f(C['all']['rmse_top']); M['ConfRest'] = f(C['all']['rmse_rest']); M['ConfTopRatio'] = f(C['all']['rmse_top'] / C['all']['rmse_rest'], 1)
    M['ConfBestOverride'] = f(C['all']['best_override']); M['ConfMeanOverride'] = f(C['all']['mean_override']); M['ConfInside'] = f(100 * C['all']['inside'], 0)
    M['ConfRatioRamp'] = f(C['all']['ratio_ramp']); M['ConfRatioBlock'] = f(C['all']['ratio_block']); M['ConfRatioPgd'] = f(C['all']['ratio_pgd'])
    M['ConfCaptureX'] = f(C['all']['D_capture'] / 0.10, 1); M['ConfDCapturePct'] = f(100 * C['all']['D_capture'], 0)
if 'bid' in N:
    Bd = N['bid']['all']
    def red(k, base='plain'): return f(100 * (1 - Bd[k] / Bd[base]), 1)
    M['BidSigPlain'] = f(Bd['plain'] / 1e6, 2); M['BidSigUniformPct'] = red('uniform'); M['BidSigLevelPct'] = red('level'); M['BidSigDPct'] = red('D'); M['BidSigGPct'] = red('g')
    M['BidSigItLevelPct'] = red('it_level', 'it_plain'); M['BidSigItSpreadPct'] = red('it_spread', 'it_plain')
    M['BidSigLevelVsD'] = f((Bd['D'] - Bd['level']) / 1e3, 0)
    M['BidWinsDUniform'] = str(N['bid_wins_D_vs_uniform']); M['BidWinsLevelD'] = str(N['bid_wins_level_vs_D'])

out = ['% generated by r4_experiments/r4_macros.py from outputs/tables/numbers.json; do not edit by hand']
for k, v in sorted(M.items()):
    out.append(f'\\newcommand{{\\v{k}}}{{{v}}}')
open(os.path.join(TAB, 'r4_macros.tex'), 'w').write('\n'.join(out) + '\n')
print(len(M), 'macros written')

"""Robustness and conflict diagnostics under the strict chronological protocol (seed 42 of every model;
PathFusionNet = the sequence-input multi-path core):
missing telemetry (MCAR, block outages), simulated sensor faults, white-box and transfer attacks, and the
per-sample counterfactual forecasts behind the path-disagreement index. Port of
../r3_experiments/run_robustness_final.py to r4common.get_site and the R4 checkpoints."""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r4common import *  # noqa
from common import corrupt_missing, corrupt_drift
from r4_train import build_fused, build_core, tag_of
from r4_models import build_classical
from sota_models import iTransformerLite

p = argparse.ArgumentParser(); p.add_argument('--sites', default='1-14'); p.add_argument('--gpu', type=int, default=1)
p.add_argument('--models', default='pfn,pfn_aug,itransformer,lstm,tcnn,transformer')
args = p.parse_args(); device = torch.device(f'cuda:{args.gpu}')
ROB = os.path.join(OUT, 'robust')


def load_models(d, site):
    n_ch, n_cov, tc = d['X_seq'].shape[2], d['X_cov'].shape[1], d['power_channel']; M = {}
    for name in args.models.split(','):
        if name in ('pfn', 'pfn_aug'):   # PathFusionNet = sequence-input multi-path core (R4); 'cs' = core, sequence input
            v = 'seq' if name == 'pfn' else 'seq_aug'
            m = build_core(v, d); m.load_state_dict(torch.load(run_path(tag_of('core_' + v, site, 42) + '.pth'), map_location='cpu')); M[name] = (m.to(device).eval(), 'cs')
        elif name in ('pfn_t1', 'pfn_t1_aug'):  # single-token two-level model of the first R4 draft
            v = 'main' if name == 'pfn_t1' else 'aug'
            m = build_fused(v, d); m.load_state_dict(torch.load(run_path(tag_of('fin_' + v, site, 42) + '.pth'), map_location='cpu')); M[name] = (m.to(device).eval(), 'it')
        elif name == 'itransformer':
            m = iTransformerLite(n_ch, n_cov, target_ch=tc); m.load_state_dict(torch.load(run_path(tag_of('itransformer', site, 42) + '.pth'), map_location='cpu')); M[name] = (m.to(device).eval(), 'itr')
        else:
            m = build_classical(name, d['X'].shape[1]); m.load_state_dict(torch.load(run_path(tag_of(name, site, 42) + '.pth'), map_location='cpu')); M[name] = (m.to(device).eval(), 'lag')
    return M


@torch.no_grad()
def predict_m(model, kind, X, Xs, Xc, bs=4096):
    out = []
    for i in range(0, len(X), bs):
        if kind == 'lag': o = model(X[i:i + bs])
        elif kind == 'itr': o = model(Xs[i:i + bs], Xc[i:i + bs])
        else: o = model(X[i:i + bs], Xs[i:i + bs], Xc[i:i + bs])[0]
        out.append(o.squeeze(-1).float().cpu())
    return torch.cat(out).numpy()


def fwd_kind(model, kind, ins):
    if kind == 'lag': return model(ins[0])
    if kind == 'itr': return model(*ins)
    if kind == 'cs': return model(None, *ins)[0]
    return model(*ins)[0]


@torch.no_grad()
def counterfactuals(m, Xs, Xc, bs=2048):
    """Forecast, core-gate weights and the single-path forecasts (gate forced onto each path) of the sequence core."""
    P_, G_, R_ = [], [], []
    for i in range(0, len(Xs), bs):
        a, b = Xs[i:i + bs], Xc[i:i + bs]
        y, _, g = m.forward_feat(None, a, b)
        R_.append(torch.stack([m.forward_feat(None, a, b, force_gate=k)[0].squeeze(-1) for k in range(m.num_paths)], 1)); P_.append(y.squeeze(-1)); G_.append(g)
    return torch.cat(P_), torch.cat(G_), torch.cat(R_)


def grad_chunks(model, kind, ins, y, bs=2048):
    """Input gradient of the MSE loss, computed in chunks to bound GPU memory. Only the sign is used by FGSM/PGD,
    and the per-sample sign does not depend on the chunking (the chunk loss is a positive multiple of each sample's share)."""
    gs = [torch.empty_like(t) for t in ins]
    for i in range(0, len(y), bs):
        sub = [t[i:i + bs].clone().detach().requires_grad_(True) for t in ins]
        with torch.backends.cudnn.flags(enabled=False):
            loss = F.mse_loss(fwd_kind(model, kind, sub).squeeze(-1), y[i:i + bs]); g = torch.autograd.grad(loss, sub)
        for k in range(len(ins)): gs[k][i:i + bs] = g[k]
    return gs


def attack(model, kind, X, Xs, Xc, y, eps, steps):
    ins0 = {'lag': [X], 'itr': [Xs, Xc], 'cs': [Xs, Xc], 'it': [X, Xs, Xc]}[kind]; cur = [t.clone() for t in ins0]; alpha = eps if steps == 1 else eps / 4
    for _ in range(steps):
        gs = grad_chunks(model, kind, cur, y)
        cur = [torch.max(torch.min(c + alpha * g.sign(), o + eps), o - eps).clamp(0, 1).detach() for c, g, o in zip(cur, gs, ins0)]
    if kind == 'lag': return cur[0], Xs, Xc
    if kind in ('itr', 'cs'): return X, cur[0], cur[1]
    return tuple(cur)


for site in parse_range(args.sites):
    t0 = time.time(); d = get_site(site); te = d['idx_test']; yte = d['y'][te]; yt = torch.tensor(yte).to(device)
    M = load_models(d, site)
    X0, S0, C0 = torch.tensor(d['X'][te]).unsqueeze(1).to(device), torch.tensor(d['X_seq'][te]).to(device), torch.tensor(d['X_cov'][te]).to(device)
    rows, diag = [], {}

    def evaluate(fam, kind_, lvl, seed, X, Xs, Xc):
        for name, (m, k) in M.items():
            rows.append(dict(site=site, model=name, family=fam, kind=kind_, level=lvl, seed=seed, **metrics_mw(yte, predict_m(m, k, X, Xs, Xc), d)))

    def perturbed(raw_p):
        Xp, _, Sp, Cp, _, _, _ = build_inputs(raw_p, d['scalers'])
        return torch.tensor(Xp[te]).unsqueeze(1).to(device), torch.tensor(Sp[te]).to(device), torch.tensor(Cp[te]).to(device)

    evaluate('clean', 'clean', 0.0, 0, X0, S0, C0)
    if 'pfn' in M:
        y_, gB_, r_ = counterfactuals(M['pfn'][0], S0, C0)
        diag.update(clean_pred=y_.cpu().numpy(), clean_gates=gB_.reshape(len(te), -1).cpu().numpy(), clean_reads=r_.cpu().numpy())
    for mode in ['mcar', 'block']:
        for rate in [0.05, 0.1, 0.2, 0.3, 0.5]:
            for seed in range(3):
                X, Xs, Xc = perturbed(corrupt_missing(d['raw'], rate, mode, np.random.default_rng(1000 * seed + int(rate * 100))))
                evaluate('missing', mode, rate, seed, X, Xs, Xc)
                if mode == 'block' and rate == 0.3 and seed == 0 and 'pfn' in M:
                    y_, _, r_ = counterfactuals(M['pfn'][0], Xs, Xc); diag.update(block30_pred=y_.cpu().numpy(), block30_reads=r_.cpu().numpy())
    for kind_, lvls, nseed in [('ramp', [0.05, 0.1, 0.2], 1), ('gain', [0.1, 0.2, -0.1], 1), ('stuck', [0.1, 0.3], 3), ('noise', [0.01, 0.02, 0.05], 3)]:
        for lvl in lvls:
            for seed in range(nseed):
                X, Xs, Xc = perturbed(corrupt_drift(d['raw'], kind_, lvl, site, np.random.default_rng(7 + seed)))
                evaluate('drift', kind_, lvl, seed, X, Xs, Xc)
                if kind_ == 'ramp' and lvl == 0.2 and 'pfn' in M:
                    y_, _, r_ = counterfactuals(M['pfn'][0], Xs, Xc); diag.update(ramp20_pred=y_.cpu().numpy(), ramp20_reads=r_.cpu().numpy())
    for eps in [0.005, 0.01, 0.02, 0.05]:
        for name, (m, k) in M.items():
            for att, steps in [('fgsm', 1), ('pgd', 10)]:
                X, Xs, Xc = attack(m, k, X0, S0, C0, yt, eps, steps)
                rows.append(dict(site=site, model=name, family='adv', kind=att, level=eps, seed=0, **metrics_mw(yte, predict_m(m, k, X, Xs, Xc), d)))
                if name == 'pfn' and att == 'pgd' and eps == 0.02:
                    y_, _, r_ = counterfactuals(m, Xs, Xc); diag.update(pgd02_pred=y_.cpu().numpy(), pgd02_reads=r_.cpu().numpy())
        if 'lstm' in M:
            X, Xs, Xc = attack(M['lstm'][0], 'lag', X0, S0, C0, yt, eps, 10)
            for name, (m, k) in M.items():
                if k == 'lag': rows.append(dict(site=site, model=name, family='adv', kind='transfer_lstm', level=eps, seed=0, **metrics_mw(yte, predict_m(m, k, X, Xs, Xc), d)))
        if 'itransformer' in M:
            X, Xs, Xc = attack(M['itransformer'][0], 'itr', X0, S0, C0, yt, eps, 10)
            for name, (m, k) in M.items():
                if k in ('itr', 'cs'): rows.append(dict(site=site, model=name, family='adv', kind='transfer_itr', level=eps, seed=0, **metrics_mw(yte, predict_m(m, k, X, Xs, Xc), d)))
    pd.DataFrame(rows).to_csv(os.path.join(ROB, f'site{site}.csv'), index=False)
    np.savez(os.path.join(ROB, f'site{site}_diag.npz'), actual=yte, ts=d['index'][te].values.astype('datetime64[s]').astype(np.int64), **diag)
    print(f'site {site} done in {time.time()-t0:.0f}s, {len(rows)} rows, models={list(M)}', flush=True)

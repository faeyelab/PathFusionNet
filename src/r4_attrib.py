"""Expected-gradient (SHAP-style) attributions of PathFusionNet (sequence-input multi-path core, seed 42) over its
two input blocks under the strict chronological protocol: the 48-step multivariate window and the covariates of
the target interval. Background = training period, explained samples = test period. The power history of the
window is split by recency (t-1, t-2..t-4, t-5..t-12, t-13..t-48) to show how far back the model reads.
Usage: python r4_attrib.py [GPU]"""
import os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r4common import *  # noqa
from r4_train import build_core, tag_of
device = torch.device(f'cuda:{int(sys.argv[1]) if len(sys.argv) > 1 else 1}')
N_EXPL, N_BG, M = 1500, 256, 24


def recency(j, L=48):
    k = L - j  # window position j = 0..47 holds t-48..t-1
    return 'power history: t-1' if k == 1 else ('power history: t-2 to t-4' if k <= 4 else ('power history: t-5 to t-12' if k <= 12 else 'power history: t-13 to t-48'))


rows = []
for site in range(1, 15):
    d = get_site(site)
    model = build_core('seq', d); model.load_state_dict(torch.load(run_path(tag_of('core_seq', site, 42) + '.pth'), map_location='cpu')); model = model.to(device).eval()
    rng = np.random.default_rng(site); te = rng.choice(d['idx_test'], N_EXPL, replace=False); bg = rng.choice(d['idx_train'], N_BG, replace=False)
    T = lambda idx: [torch.tensor(d['X_seq'][idx]).to(device), torch.tensor(d['X_cov'][idx]).to(device)]
    Xe, Xb = T(te), T(bg)
    gen = torch.Generator(device=device).manual_seed(site)
    A = [torch.zeros_like(t) for t in Xe]
    for m in range(M):
        bi = torch.randint(0, N_BG, (N_EXPL,), generator=gen, device=device); a = torch.rand(N_EXPL, generator=gen, device=device)
        ins = [(b[bi] + a.view(-1, *([1] * (t.dim() - 1))) * (t - b[bi])).detach().requires_grad_(True) for t, b in zip(Xe, Xb)]
        with torch.backends.cudnn.flags(enabled=False):
            out = model(None, *ins)[0]; gs = torch.autograd.grad(out.sum(), ins)
        for k, (g, t, b) in enumerate(zip(gs, Xe, Xb)): A[k] += g * (t - b[bi])
    A = [(a / M).abs().mean(0).cpu().numpy() for a in A]   # window: (48, C); covariates: (n_cov,)
    raw_cols = list(d['raw'].columns); cov_cols = [c for c in raw_cols if c != 'Power(MW)']
    contrib = {}
    for ci, c in enumerate(raw_cols):
        for j in range(A[0].shape[0]):
            key = recency(j) if c == 'Power(MW)' else 'window: ' + c
            contrib[key] = contrib.get(key, 0) + A[0][j, ci]
    for c, v in zip(cov_cols, A[1]):
        key = 'covariate at t: ' + c; contrib[key] = contrib.get(key, 0) + v
    tot = sum(contrib.values())
    for k, v in contrib.items(): rows.append(dict(site=site, type='solar' if is_solar(site) else 'wind', group=k, share=float(v / tot)))
    print(f'site {site}: ' + ', '.join(f'{k}={v/tot:.2f}' for k, v in sorted(contrib.items(), key=lambda kv: -kv[1])[:5]), flush=True)
df = pd.DataFrame(rows); df.to_csv(os.path.join(TAB, 'attribution_raw.csv'), index=False)
agg = df.groupby(['type', 'group']).share.mean().reset_index(); agg.to_csv(os.path.join(TAB, 'attribution_groups.csv'), index=False)
for t in ['solar', 'wind']: print(f'== {t}'); print(agg[agg.type == t].sort_values('share', ascending=False).head(8).round(3).to_string())

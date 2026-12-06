"""Unified R4 training under the strict chronological protocol (r4common.get_site).

Every model, PathFusionNet and all baselines, is trained with the same protocol: AdamW (lr 1e-3,
weight decay 1e-5), mini-batches of 1024, gradient clipping at 1.0, ReduceLROnPlateau (factor 0.5,
patience 10), early stopping on the validation loss (patience 20, at most 150 epochs), seeds 42-44.
Prediction-level gates are fitted on one half of the validation period (chronologically shuffled
halves, as in R3) with early stopping on the other half (patience 15, at most 60 epochs).

Job names
  classical : cnn lstm lstmcnn icb tcnn transformer etsformer informer xlstm   (lag block input)
  recent    : itransformer timemixer patchtst difftime                         (window + covariates)
  it_aug    : iTransformer trained with input-noise / feature-masking augmentation
  core_<v>  : multi-path core; v = main (default) | nolstm nogru noconv noattn norec nodirect
              gate_equal gate_fixed temp_fixed | aug | seq (sequence input) | seqk3711
  fin_<v>   : PathFusionNet = core_<v> + iTransformer expert (it_aug for v=aug) + held-out gate
  gate_trainset | gate_joint | gate_scratch : expert-gate ablations (R3 names pfnit_both_frozen,
              pfnit_both, pfnit_scratch)
"""
import os, sys, time, copy, json
import numpy as np, torch, torch.nn as nn, torch.optim as optim
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r4common import *  # noqa
from pfnv import PathFusionNetV2
from pfnit import PathFusionNetIT
from sota_models import build_sota, iTransformerLite
from r4_models import build_classical, CLASSICAL, PathFusionNetSeq, PathFusionNetITSeq

EPOCHS, PATIENCE, BS = int(os.environ.get('PFN_MAX_EPOCHS', 150)), 20, 1024
CORE_SPECS = {
    'main': {}, 'nolstm': dict(base_paths=('gru', 'conv', 'attn')), 'nogru': dict(base_paths=('lstm', 'conv', 'attn')),
    'noconv': dict(base_paths=('lstm', 'gru', 'attn')), 'noattn': dict(base_paths=('lstm', 'gru', 'conv')), 'norec': dict(base_paths=('conv', 'attn')),
    'nodirect': dict(direct=False), 'gate_equal': dict(gate_mode='equal'), 'gate_fixed': dict(gate_mode='fixed'),
    'temp_fixed': dict(base_kwargs=dict(gate_mode='fixed_temp')), 'aug': {},
}
SEQ_SPECS = {'seq': {}, 'seqk3711': dict(conv_kernels=(3, 7, 11)), 'seq_aug': {},
             # ablations of the sequence-input core (the evaluated PathFusionNet of R4)
             'seq_nolstm': dict(base_paths=('gru', 'conv', 'attn')), 'seq_nogru': dict(base_paths=('lstm', 'conv', 'attn')),
             'seq_noconv': dict(base_paths=('lstm', 'gru', 'attn')), 'seq_noattn': dict(base_paths=('lstm', 'gru', 'conv')),
             'seq_norec': dict(base_paths=('conv', 'attn')), 'seq_nodirect': dict(direct=False),
             'seq_gate_equal': dict(gate_mode='equal'), 'seq_gate_fixed': dict(gate_mode='fixed'), 'seq_temp_fixed': dict(gate_mode='fixed_temp')}
RECENT = ['itransformer', 'timemixer', 'patchtst', 'difftime']


def tag_of(name, site, seed):
    """'name@x' = the same job on the ex-ante information set (covariates lagged by one step)."""
    if name.endswith('@x'):
        return f'site{site}_{name[:-2]}_seed{seed}{SUFFIX}x'
    return f'site{site}_{name}_seed{seed}{SUFFIX}'


def deps(name, site, seed):
    if name.endswith('@x'):
        return [t[:-0] if False else t + 'x' for t in deps(name[:-2], site, seed)]
    if name.startswith('fin_'):
        v = name[4:]
        return [tag_of('core_' + v, site, seed), tag_of('it_aug' if v == 'aug' else 'itransformer', site, seed)]
    if name in ('gate_trainset', 'gate_joint'):
        return [tag_of('core_main', site, seed), tag_of('itransformer', site, seed)]
    return []


def build_core(v, d):
    n_ch, n_cov, tc = d['X_seq'].shape[2], d['X_cov'].shape[1], d['power_channel']
    if v in SEQ_SPECS:
        return PathFusionNetSeq(n_ch, n_cov, tc, **SEQ_SPECS[v])
    return PathFusionNetV2(d['X'].shape[1], n_ch, n_cov, tc, **CORE_SPECS[v])


def build_fused(v, d, gate_init=0.0):
    n_ch, n_cov, tc = d['X_seq'].shape[2], d['X_cov'].shape[1], d['power_channel']
    core = build_core(v, d)
    cls = PathFusionNetITSeq if v in SEQ_SPECS else PathFusionNetIT
    return cls(d['X'].shape[1], n_ch, n_cov, tc, gate_init=gate_init, core=core)


def augment(gen, ts, sd=0.02, rate=0.1):
    out = []
    for t in ts:
        n = torch.randn(t.shape, generator=gen, device=t.device) * sd
        k = (torch.rand(t.shape, generator=gen, device=t.device) > rate).float()
        out.append(((t + n) * k).clamp(0, 1))
    return out


class Job:
    def __init__(self, name, site, seed, device):
        self.tag = tag_of(name, site, seed)
        self.exante = name.endswith('@x')
        name = name[:-2] if self.exante else name
        self.name, self.site, self.seed, self.device = name, site, seed, device

    # ---------------------------------------------------------------- model + forward definitions
    def setup(self, d, T):
        n, dev = self.name, self.device
        self.aug = n in ('it_aug', 'core_aug', 'core_seq_aug'); self.every = 1
        if n in CLASSICAL:
            self.model = build_classical(n, d['X'].shape[1]); self.kind = 'lag'
        elif n in RECENT or n == 'it_aug':
            base = 'itransformer' if n == 'it_aug' else n
            self.model = build_sota(base, d['X_seq'].shape[2], d['X_cov'].shape[1], d['power_channel']); self.kind = 'seq'
            if n == 'difftime': self.every = 5
        elif n.startswith('core_'):
            self.model = build_core(n[5:], d); self.kind = 'v'
        elif n.startswith('fin_') or n in ('gate_trainset', 'gate_joint', 'gate_scratch'):
            v = n[4:] if n.startswith('fin_') else 'main'
            self.model = build_fused(v, d, gate_init=1.4 if n == 'gate_scratch' else 0.0); self.kind = 'it'
            if n != 'gate_scratch':
                cdep, edep = deps(n + ('@x' if self.exante else ''), self.site, self.seed)
                self.model.B.load_state_dict(torch.load(run_path(cdep + '.pth'), map_location='cpu'))
                self.model.A.load_state_dict(torch.load(run_path(edep + '.pth'), map_location='cpu'))
            if n.startswith('fin_') or n == 'gate_trainset':
                for q in list(self.model.A.parameters()) + list(self.model.B.parameters()):
                    q.requires_grad_(False)
        else:
            raise ValueError(n)
        self.model = self.model.to(dev)

    def fwd(self, T, b):
        k = self.kind
        if k == 'lag': return self.model(T['X'][b])
        if k == 'seq': return self.model(T['Xs'][b], T['Xc'][b])
        return self.model(T['X'][b], T['Xs'][b], T['Xc'][b])[0]

    def loss(self, T, b, gen):
        X, Xs, Xc, y = T['X'][b], T['Xs'][b], T['Xc'][b], T['y'][b]
        if self.aug: X, Xs, Xc = augment(gen, (X, Xs, Xc))
        k, m = self.kind, self.model
        if self.name == 'difftime': return m.loss(Xs, Xc, y)
        if k == 'it': return m.losses(X, Xs, Xc, y)
        if k == 'lag': o = m(X)
        elif k == 'seq': o = m(Xs, Xc)
        else: o = m(X, Xs, Xc)[0]
        return nn.functional.mse_loss(o.squeeze(-1), y)

    @torch.no_grad()
    def predict(self, T, idx, bs=4096):
        self.model.eval(); out = []
        for i in range(0, len(idx), bs):
            out.append(self.fwd(T, idx[i:i + bs]).squeeze(-1).float().cpu())
        return torch.cat(out).numpy()

    # ---------------------------------------------------------------- training
    def train(self, d, T):
        dev = self.device; n = self.name
        tr = torch.tensor(d['idx_train']).to(dev); va = torch.tensor(d['idx_val']).to(dev)
        epochs, patience = EPOCHS, PATIENCE
        if n.startswith('fin_'):  # stacking-style: fit the gate on one half of the validation period only
            vperm = torch.tensor(d['idx_val'])[torch.randperm(len(d['idx_val']), generator=torch.Generator().manual_seed(self.seed))]
            tr, va = vperm[: len(vperm) // 2].to(dev), vperm[len(vperm) // 2:].to(dev); epochs, patience = 60, 15
        m = self.model
        if n == 'gate_joint':
            opt = optim.AdamW([{'params': list(m.A.parameters()) + list(m.B.parameters()), 'lr': 1e-4}, {'params': m.gate.parameters(), 'lr': 1e-3}], weight_decay=1e-5)
        else:
            opt = optim.AdamW([q for q in m.parameters() if q.requires_grad], lr=1e-3, weight_decay=1e-5)
        sched = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)
        gen = torch.Generator(device=dev).manual_seed(self.seed)
        yva = d['y'][va.cpu().numpy()]
        best, best_state, wait, hist = float('inf'), None, 0, []
        for ep in range(epochs):
            m.train(); perm = tr[torch.randperm(len(tr), generator=gen, device=dev)]; tl = 0.0
            for i in range(0, len(perm), BS):
                b = perm[i:i + BS]; opt.zero_grad()
                l = self.loss(T, b, gen); l.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tl += l.item() * len(b)
            if self.every > 1 and ep % self.every != self.every - 1:
                hist.append((tl / len(tr), np.nan)); continue
            vl = float(np.mean((self.predict(T, va) - yva) ** 2)); sched.step(vl); hist.append((tl / len(tr), vl))
            if vl < best:
                best, wait, best_state = vl, 0, copy.deepcopy(m.state_dict())
            else:
                wait += self.every
                if wait >= patience: break
        if best_state is None: best_state = copy.deepcopy(m.state_dict())
        m.load_state_dict(best_state); m.eval()
        return hist

    def run(self, d, T):
        set_seed(self.seed); t0 = time.time()
        self.setup(d, T)
        hist = self.train(d, T); ttrain = time.time() - t0
        te = torch.tensor(d['idx_test']).to(self.device); yte = d['y'][d['idx_test']]
        pred = self.predict(T, te); mn = metrics(yte, pred); mw = metrics_mw(yte, pred, d)
        extra = {}
        with torch.no_grad():
            if self.kind == 'v':
                extra['gates'] = torch.cat([self.model(T['X'][b], T['Xs'][b], T['Xc'][b], return_all=True)[1].reshape(len(b), -1).cpu() for b in te.split(4096)]).numpy()
            if self.kind == 'it':
                parts = [self.model(T['X'][b], T['Xs'][b], T['Xc'][b], return_all=True) for b in te.split(4096)]
                extra['gates'] = torch.cat([p[1].reshape(p[1].shape[0], -1).cpu() for p in parts]).numpy()
                extra['pred_expert'] = torch.cat([p[2].squeeze(-1).cpu() for p in parts]).numpy()
                extra['pred_core'] = torch.cat([p[3].squeeze(-1).cpu() for p in parts]).numpy()
            xb = te[:1024]
            for _ in range(3): self.fwd(T, xb)
            torch.cuda.synchronize(self.device); t1 = time.perf_counter()
            for _ in range(20): self.fwd(T, xb)
            torch.cuda.synchronize(self.device); lat = (time.perf_counter() - t1) / 20 * 1000
        torch.save(self.model.state_dict(), run_path(self.tag + '.pth'))
        np.savez(run_path(self.tag + '.npz'), pred=pred, actual=yte, idx_test=d['idx_test'], hist=np.array(hist, dtype=float),
                 rmse=mn['rmse'], mae=mn['mae'], r2=mn['r2'], rmse_mw=mw['rmse_mw'], mae_mw=mw['mae_mw'], rmse_pc=mw['rmse_pc'], mae_pc=mw['mae_pc'],
                 pmin=d['pmin'], prange=d['prange'], cap=d['cap'], params=count_params(self.model), lat_batch_ms=lat, lat_sample_ms=lat / 1024,
                 epochs=len(hist), train_time=ttrain, **extra)
        return f'{self.tag}: rmse={mn["rmse"]:.5f} ({mw["rmse_pc"]:.2f}% cap) mae={mn["mae"]:.5f} r2={mn["r2"]:.4f} params={count_params(self.model):,} epochs={len(hist)} time={ttrain:.0f}s'


def site_tensors(d, device):
    return dict(X=torch.tensor(d['X']).unsqueeze(1).to(device), Xs=torch.tensor(d['X_seq']).to(device),
                Xc=torch.tensor(d['X_cov']).to(device), y=torch.tensor(d['y']).to(device))

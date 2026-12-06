"""Compact re-implementations of recent forecasters, adapted to single-step forecasting from a
48-step multivariate look-back window (all raw channels) plus the exogenous covariates at the
target step. Inputs: xseq (B, L, C) oldest->newest, xcov (B, n_cov)."""
import math, torch, torch.nn as nn, torch.nn.functional as F


class PatchTSTLite(nn.Module):
    """Channel-independent patching + shared Transformer encoder (Nie et al., ICLR 2023)."""
    def __init__(self, n_ch, n_cov, L=48, patch=8, stride=4, d=64, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.patch, self.stride = patch, stride
        self.P = (L - patch) // stride + 1
        self.embed = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.zeros(1, self.P, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.Linear(n_ch * self.P * d + n_cov, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))
        self.n_ch, self.d = n_ch, d

    def forward(self, xseq, xcov):
        B, L, C = xseq.shape
        x = xseq.transpose(1, 2).unfold(-1, self.patch, self.stride)  # (B,C,P,patch)
        z = self.embed(x) + self.pos
        z = self.encoder(z.reshape(B * C, self.P, self.d)).reshape(B, C * self.P * self.d)
        return self.head(torch.cat([z, xcov], -1))


class iTransformerLite(nn.Module):
    """Inverted Transformer: each variate's window is one token, attention across variates
    (Liu et al., ICLR 2024); an extra token carries the covariates at the target step."""
    def __init__(self, n_ch, n_cov, L=48, d=128, heads=8, layers=2, dropout=0.1, target_ch=0):
        super().__init__()
        self.embed = nn.Linear(L, d)
        self.cov_embed = nn.Linear(n_cov, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.Linear(2 * d, 128), nn.GELU(), nn.Linear(128, 1))
        self.target_ch = target_ch

    def forward(self, xseq, xcov):
        tokens = self.embed(xseq.transpose(1, 2))  # (B,C,d)
        cov = self.cov_embed(xcov).unsqueeze(1)
        z = self.encoder(torch.cat([tokens, cov], 1))
        return self.head(torch.cat([z[:, self.target_ch], z[:, -1]], -1))


class _Decomp(nn.Module):
    def __init__(self, k=5):
        super().__init__(); self.k = k

    def forward(self, x):  # (B,L,C)
        xp = F.pad(x.transpose(1, 2), (self.k // 2, self.k // 2), mode='replicate')
        trend = F.avg_pool1d(xp, self.k, stride=1).transpose(1, 2)
        return x - trend, trend


class _PDM(nn.Module):
    """Past-decomposable mixing: seasonal bottom-up, trend top-down (Wang et al., ICLR 2024)."""
    def __init__(self, lengths, n_ch, dropout=0.1):
        super().__init__()
        self.decomp = _Decomp(5)
        self.season_up = nn.ModuleList([nn.Sequential(nn.Linear(lengths[i], lengths[i + 1]), nn.GELU(), nn.Linear(lengths[i + 1], lengths[i + 1])) for i in range(len(lengths) - 1)])
        self.trend_down = nn.ModuleList([nn.Sequential(nn.Linear(lengths[i + 1], lengths[i]), nn.GELU(), nn.Linear(lengths[i], lengths[i])) for i in range(len(lengths) - 1)])
        self.ch_mix = nn.Sequential(nn.Linear(n_ch, 2 * n_ch), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * n_ch, n_ch))
        self.norm = nn.ModuleList([(nn.LayerNorm(n_ch) if n_ch > 1 else nn.Identity()) for _ in lengths])  # LayerNorm over a single channel would zero the signal

    def forward(self, xs):  # list of (B,L_s,C), fine -> coarse
        seas, trend = zip(*[self.decomp(x) for x in xs]); seas, trend = list(seas), list(trend)
        for i in range(len(xs) - 1):  # bottom-up seasonal
            seas[i + 1] = seas[i + 1] + self.season_up[i](seas[i].transpose(1, 2)).transpose(1, 2)
        for i in reversed(range(len(xs) - 1)):  # top-down trend
            trend[i] = trend[i] + self.trend_down[i](trend[i + 1].transpose(1, 2)).transpose(1, 2)
        out = []
        for i, x in enumerate(xs):
            y = seas[i] + trend[i]
            out.append(self.norm[i](x + self.ch_mix(y)))
        return out


class TimeMixerLite(nn.Module):
    def __init__(self, n_ch, n_cov, L=48, scales=(1, 2, 4), blocks=2, dropout=0.1):
        super().__init__()
        self.scales = scales
        lengths = [L // s for s in scales]
        self.blocks = nn.ModuleList([_PDM(lengths, n_ch, dropout) for _ in range(blocks)])
        self.predictors = nn.ModuleList([nn.Linear(l, 1) for l in lengths])  # future multipredictor mixing (H=1)
        self.head = nn.Sequential(nn.Linear(n_ch + n_cov, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, xseq, xcov):
        xs = [xseq if s == 1 else F.avg_pool1d(xseq.transpose(1, 2), s).transpose(1, 2) for s in self.scales]
        for b in self.blocks:
            xs = b(xs)
        pred = sum(self.predictors[i](x.transpose(1, 2)).squeeze(-1) for i, x in enumerate(xs))  # (B,C)
        return self.head(torch.cat([pred, xcov], -1))


class DiffTimeLite(nn.Module):
    """Conditional denoising-diffusion forecaster (DDPM training, DDIM sampling) for the
    next-step target given an encoding of the window and covariates (Rasul et al., 2021 style)."""
    def __init__(self, n_ch, n_cov, L=48, d=128, T=100, dropout=0.1):
        super().__init__()
        self.T = T
        betas = torch.linspace(1e-4, 0.02, T)
        alphas = 1 - betas
        self.register_buffer('abar', torch.cumprod(alphas, 0))
        self.cond = nn.Sequential(nn.Flatten(), nn.Linear(L * n_ch, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, d))
        self.cov = nn.Linear(n_cov, d)
        self.temb = nn.Sequential(nn.Linear(32, d), nn.GELU(), nn.Linear(d, d))
        self.eps_net = nn.Sequential(nn.Linear(1 + 3 * d, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1))

    def _t_embed(self, t):
        half = 16
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * freqs[None]
        return torch.cat([a.sin(), a.cos()], -1)

    def _eps(self, y_t, t, h):
        return self.eps_net(torch.cat([y_t, self.temb(self._t_embed(t)), h], -1))

    def encode(self, xseq, xcov):
        return torch.cat([self.cond(xseq), self.cov(xcov), torch.zeros(xseq.shape[0], 0, device=xseq.device)], -1)

    def loss(self, xseq, xcov, y):
        y0 = (2 * y - 1).unsqueeze(-1)
        t = torch.randint(0, self.T, (y0.shape[0],), device=y0.device)
        eps = torch.randn_like(y0)
        ab = self.abar[t][:, None]
        y_t = ab.sqrt() * y0 + (1 - ab).sqrt() * eps
        h = torch.cat([self.cond(xseq), self.cov(xcov)], -1)
        return F.mse_loss(self._eps(y_t, t, h), eps)

    @torch.no_grad()
    def forward(self, xseq, xcov, K=8, steps=20):
        B = xseq.shape[0]
        h = torch.cat([self.cond(xseq), self.cov(xcov)], -1)
        h = h.repeat_interleave(K, 0)
        ts = torch.linspace(self.T - 1, 0, steps, device=xseq.device).long()
        y = torch.randn(B * K, 1, device=xseq.device)
        for i, t in enumerate(ts):
            tt = torch.full((B * K,), int(t), device=xseq.device)
            eps = self._eps(y, tt, h)
            ab = self.abar[t]
            y0 = (y - (1 - ab).sqrt() * eps) / ab.sqrt()
            if i + 1 < steps:
                ab_prev = self.abar[ts[i + 1]]
                y = ab_prev.sqrt() * y0 + (1 - ab_prev).sqrt() * eps  # DDIM, eta = 0
            else:
                y = y0
        y = ((y + 1) / 2).clamp(0, 1).view(B, K).mean(1, keepdim=True)
        return y


SOTA_SPECS = {'patchtst': PatchTSTLite, 'itransformer': iTransformerLite, 'timemixer': TimeMixerLite, 'difftime': DiffTimeLite}


def build_sota(name, n_ch, n_cov, target_ch):
    if name == 'itransformer':
        return iTransformerLite(n_ch, n_cov, target_ch=target_ch)
    return SOTA_SPECS[name](n_ch, n_cov)

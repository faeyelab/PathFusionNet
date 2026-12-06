"""PathFusionNet-V: PathFusionNet with an additional inverted (variate-level) attention path
over the 48-step multivariate window, borrowed from iTransformer. Also provides mini-batch
training of the base model on lag inputs (pfn_full_mb) and on the flattened window (pfn_win_mb)."""
import torch, torch.nn as nn, torch.nn.functional as F
from common import PathFusionNet, MultiHeadAttention


class InvertedAttentionPath(nn.Module):
    """Each raw channel's 48-step window is one token; a further token carries the covariates at
    the target step; attention and feed-forward layers mix across variates (Liu et al., ICLR 2024)."""
    def __init__(self, n_ch, n_cov, L, hidden, d=128, heads=8, layers=2, dropout=0.1, target_ch=0):
        super().__init__()
        self.embed = nn.Linear(L, d); self.cov_embed = nn.Linear(n_cov, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.out = nn.Sequential(nn.Linear(2 * d, hidden), nn.GELU())
        self.target_ch = target_ch

    def forward(self, xseq, xcov):
        tokens = self.embed(xseq.transpose(1, 2))
        cov = self.cov_embed(xcov).unsqueeze(1)
        z = self.encoder(torch.cat([tokens, cov], 1))
        return self.out(torch.cat([z[:, self.target_ch], z[:, -1]], -1)).unsqueeze(1)  # (B,1,hidden)


class PathFusionNetV(nn.Module):
    def __init__(self, input_dim, n_ch, n_cov, target_ch, hidden=256, base_paths=('lstm', 'gru', 'conv', 'attn'), L=48):
        super().__init__()
        self.base = PathFusionNet(input_dim, hidden, 1, paths=base_paths)
        del self.base.path_gates  # replaced by a (P+1)-way gate below
        self.ivar = InvertedAttentionPath(n_ch, n_cov, L, hidden, target_ch=target_ch)
        self.ivar_proj = nn.Linear(hidden, hidden)
        P = len(base_paths) + 1
        self.num_paths = P; self.path_names = list(base_paths) + ['ivar']
        self.gate = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, P))

    def forward(self, x, xseq, xcov, return_all=False):
        h = self.base.input_proj(x)
        outs = self.base.path_outputs(x, h) + [self.ivar_proj(self.ivar(xseq, xcov))]
        stacked = torch.stack(outs, dim=2)
        gates = F.softmax(self.gate(h) / self.base.temperature, dim=-1)
        combined = (stacked * gates.unsqueeze(-1)).sum(dim=2)
        feat = self.base.fusion_layer(combined) + h
        out = self.base.output_proj(feat[:, -1, :])
        return (out, gates[:, -1, :]) if return_all else (out, gates.mean(dim=(0, 1)))


class PathFusionNetV2(nn.Module):
    """PathFusionNet whose shared input representation is the sum of the lag-vector projection and
    an inverted-attention encoding of the multivariate window; all four paths and the gate operate
    on this representation, and a fifth path passes the inverted encoding through directly."""
    def __init__(self, input_dim, n_ch, n_cov, target_ch, hidden=256, base_paths=('lstm', 'gru', 'conv', 'attn'), L=48, d=128, layers=2,
                 base_kwargs=None, direct=True, gate_mode='adaptive'):
        super().__init__()
        self.base = PathFusionNet(input_dim, hidden, 1, paths=base_paths, **(base_kwargs or {}))
        del self.base.path_gates
        self.ivar = InvertedAttentionPath(n_ch, n_cov, L, hidden, d=d, layers=layers, target_ch=target_ch)
        self.mix = nn.LayerNorm(hidden)
        self.use_direct = direct; self.gate_mode = gate_mode
        self.direct = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden)) if direct else None
        P = len(base_paths) + (1 if direct else 0)
        self.num_paths = P; self.path_names = list(base_paths) + (['ivar'] if direct else [])
        if gate_mode == 'fixed': self.fixed_logits = nn.Parameter(torch.zeros(P))
        self.gate = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, P))

    def core_gates(self, h):
        if self.gate_mode == 'equal': return torch.full(h.shape[:2] + (self.num_paths,), 1.0 / self.num_paths, device=h.device)
        if self.gate_mode == 'fixed': return F.softmax(self.fixed_logits, dim=-1).expand(h.shape[0], h.shape[1], self.num_paths)
        return F.softmax(self.gate(h) / self.base.temperature, dim=-1)

    def forward(self, x, xseq, xcov, return_all=False, force_gate=None):
        hv = self.ivar(xseq, xcov)                       # (B,1,hidden) inverted encoding
        h = self.mix(self.base.input_proj(x) + hv)      # shared representation for paths and gate
        outs = self.base.path_outputs(x, h) + ([self.direct(hv)] if self.use_direct else [])
        stacked = torch.stack(outs, dim=2)
        gates = self.core_gates(h)
        if force_gate is not None:
            g = torch.zeros_like(gates); g[..., force_gate] = 1.0; gates = g
        combined = (stacked * gates.unsqueeze(-1)).sum(dim=2)
        feat = self.base.fusion_layer(combined) + h
        out = self.base.output_proj(feat[:, -1, :])
        return (out, gates[:, -1, :]) if return_all else (out, gates.mean(dim=(0, 1)))

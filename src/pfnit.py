"""PathFusionNet-iT: a complete iTransformer as an expert path of PathFusionNet, fused at the
prediction level by a content-aware gate. The iTransformer expert can be warm-started from a
trained checkpoint (and frozen or fine-tuned), so the fused model starts at iTransformer's
accuracy and learns when to blend in the PathFusionNet-V2 forecast."""
import torch, torch.nn as nn, torch.nn.functional as F
from pfnv import PathFusionNetV2
from sota_models import iTransformerLite


class PathFusionNetIT(nn.Module):
    def __init__(self, input_dim, n_ch, n_cov, target_ch, hidden=256, L=48, gate_init=1.4, core=None):
        super().__init__()
        self.A = iTransformerLite(n_ch, n_cov, L=L, target_ch=target_ch)          # expert path: iTransformer
        self.B = core if core is not None else PathFusionNetV2(input_dim, n_ch, n_cov, target_ch, hidden=hidden, L=L)  # multi-path core
        d = self.A.embed.out_features
        self.gate = nn.Sequential(nn.Linear(2 * d + hidden, hidden // 2), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden // 2, 1))
        nn.init.zeros_(self.gate[-1].weight); nn.init.constant_(self.gate[-1].bias, gate_init)  # start close to the iTransformer forecast

    def forward_A(self, xseq, xcov):
        A = self.A
        tokens = A.embed(xseq.transpose(1, 2)); cov = A.cov_embed(xcov).unsqueeze(1)
        z = A.encoder(torch.cat([tokens, cov], 1))
        zf = torch.cat([z[:, A.target_ch], z[:, -1]], -1)
        return A.head(zf), zf

    def forward_B(self, x, xseq, xcov, force_gate=None):
        B = self.B
        hv = B.ivar(xseq, xcov); h = B.mix(B.base.input_proj(x) + hv)
        outs = B.base.path_outputs(x, h) + ([B.direct(hv)] if getattr(B, 'use_direct', True) else [])
        gates = B.core_gates(h) if hasattr(B, 'core_gates') else F.softmax(B.gate(h) / B.base.temperature, dim=-1)
        if force_gate is not None:
            g = torch.zeros_like(gates); g[..., force_gate] = 1.0; gates = g
        combined = (torch.stack(outs, dim=2) * gates.unsqueeze(-1)).sum(dim=2)
        feat = (B.base.fusion_layer(combined) + h)[:, -1, :]
        return B.base.output_proj(feat), feat, gates[:, -1, :]

    @torch.no_grad()
    def counterfactuals(self, x, xseq, xcov):
        """Final forecast, the expert-gate weight g, the core gates, and the counterfactual final
        forecasts obtained by forcing the core gate to each one-hot vector plus the iTransformer forecast."""
        yA, zA = self.forward_A(xseq, xcov)
        yB, fB, gB = self.forward_B(x, xseq, xcov)
        g = torch.sigmoid(self.gate(torch.cat([zA, fB], -1)))
        y = g * yA + (1 - g) * yB
        reads = []
        for k in range(self.B.num_paths):
            yBk, _, _ = self.forward_B(x, xseq, xcov, force_gate=k)
            reads.append(g * yA + (1 - g) * yBk)
        reads.append(yA)
        return y.squeeze(-1), g.squeeze(-1), gB, torch.cat(reads, -1)

    def forward(self, x, xseq, xcov, return_all=False):
        yA, zA = self.forward_A(xseq, xcov)
        yB, fB, gB = self.forward_B(x, xseq, xcov)
        g = torch.sigmoid(self.gate(torch.cat([zA, fB], -1)))
        y = g * yA + (1 - g) * yB
        if return_all:
            return y, torch.cat([g, gB], -1), yA, yB
        return y, g.mean(0)

    def losses(self, x, xseq, xcov, target, aux=0.3):
        y, _, yA, yB = self.forward(x, xseq, xcov, return_all=True)
        t = target.unsqueeze(-1)
        return F.mse_loss(y, t) + aux * (F.mse_loss(yA, t) + F.mse_loss(yB, t))

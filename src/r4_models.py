"""Model classes used only in R4:
  * the six classical baselines that R3 did not retrain (ported from the original notebooks
    1dCNN.ipynb, lstm_cnn.ipynb, icb.ipynb, ETS_Former.ipynb, Informer.ipynb, sLSTM.ipynb);
    LSTM, TCNN and Transformer are taken from ../r3_experiments/common.py;
  * PathFusionNetSeq: the multi-path core with the look-back window fed as a 48-step SEQUENCE
    (plus one token for the covariates at the target step) instead of a single token, so that the
    recurrent, convolutional and attention paths have a genuine temporal receptive field;
  * PathFusionNetITSeq: the prediction-level fusion of PathFusionNetSeq with the iTransformer expert.
All classical models take the lag block x of shape (B, 1, d) and return (B, 1)."""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import PathFusionNet, SimpleLSTM, TCNN, TimeSeriesTransformer
from pfnv import InvertedAttentionPath
from pfnit import PathFusionNetIT


# ------------------------------------------------------------------ classical baselines
class Simple1DCNN(nn.Module):
    """1dCNN.ipynb: convolutions along the feature axis of the lag block (one input channel)."""
    def __init__(self, d):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 10, 5); self.conv2 = nn.Conv1d(10, 20, 5); self.conv3 = nn.Conv1d(20, 30, 5)
        self.pool = nn.AdaptiveAvgPool1d(1); self.fc1 = nn.Linear(30, 128); self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(F.max_pool1d(self.conv1(x), 2)); x = F.relu(F.max_pool1d(self.conv2(x), 2)); x = F.relu(F.max_pool1d(self.conv3(x), 2))
        return self.fc2(F.relu(self.fc1(self.pool(x).flatten(1))))


class HybridLSTMCNN(nn.Module):
    """lstm_cnn.ipynb: 2-layer LSTM (64) followed by three kernel-1 convolutions (32/64/128)."""
    def __init__(self, d, hidden=64, layers=2, ch=32, k=1):
        super().__init__()
        self.lstm = nn.LSTM(d, hidden, num_layers=layers, batch_first=True)
        self.c1 = nn.Conv1d(hidden, ch, k); self.c2 = nn.Conv1d(ch, 2 * ch, k); self.c3 = nn.Conv1d(2 * ch, 4 * ch, k)
        self.pool = nn.AdaptiveAvgPool1d(1); self.fc = nn.Linear(4 * ch, 1)

    def forward(self, x):
        o, _ = self.lstm(x); o = o.permute(0, 2, 1)
        o = F.relu(self.c3(F.relu(self.c2(F.relu(self.c1(o))))))
        return self.fc(self.pool(o).flatten(1))


class ICB(nn.Module):
    def __init__(self, cin, hid, drop=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(cin, hid, 1); self.conv2 = nn.Conv1d(cin, hid, 3, 1, padding=1); self.conv3 = nn.Conv1d(hid, cin, 1)
        self.drop = nn.Dropout(drop); self.act = nn.GELU()

    def forward(self, x):
        x1 = self.conv1(x); x2 = self.conv2(x)
        return self.conv3(x1 * self.drop(self.act(x2)) + x2 * self.drop(self.act(x1)))


class ICBModel(nn.Module):
    """icb.ipynb: interactive convolution block along the feature axis, max-pool, linear head."""
    def __init__(self, d, filters=64, drop=0.2):
        super().__init__()
        self.icb = ICB(1, filters, drop); self.pool = nn.MaxPool1d(2); self.fc = nn.Linear(d // 2, 1)

    def forward(self, x):
        return self.fc(self.pool(self.icb(x)).flatten(1))


class XLSTMCell(nn.Module):
    def __init__(self, i, h):
        super().__init__()
        self.h = h
        self.Wf, self.Wi, self.Wc, self.Wo, self.We = nn.Linear(i + h, h), nn.Linear(i + h, h), nn.Linear(i + h, h), nn.Linear(i + h, h), nn.Linear(i + h, h)

    def forward(self, x, h, c):
        z = torch.cat([x, h], 1)
        f, i, ch, o, e = torch.sigmoid(self.Wf(z)), torch.sigmoid(self.Wi(z)), torch.tanh(self.Wc(z)), torch.sigmoid(self.Wo(z)), torch.sigmoid(self.We(z))
        c = f * c + i * ch; h = o * torch.tanh(c); h = e * torch.exp(h) + (1 - e) * h
        return h, c


class XLSTMAttention(nn.Module):
    """sLSTM.ipynb: four stacked xLSTM cells (256) with exponential gating and attention pooling."""
    def __init__(self, d, hidden=256, layers=4):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        self.cells = nn.ModuleList([XLSTMCell(d if k == 0 else hidden, hidden) for k in range(layers)])
        self.att = nn.Linear(hidden, 1); self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        B, T, _ = x.shape
        h = [x.new_zeros(B, self.hidden) for _ in range(self.layers)]; c = [x.new_zeros(B, self.hidden) for _ in range(self.layers)]
        outs = []
        for t in range(T):
            inp = x[:, t]
            for k in range(self.layers):
                h[k], c[k] = self.cells[k](inp if k == 0 else h[k - 1], h[k], c[k])
            outs.append(h[-1])
        o = torch.stack(outs, 1); a = torch.softmax(self.att(o), 1)
        return self.fc((a * o).sum(1))


class ESA(nn.Module):
    def __init__(self, d, alpha=0.9):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha)); self.v0 = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        out = [self.alpha * x[:, 0] + (1 - self.alpha) * self.v0]
        for t in range(1, x.shape[1]):
            out.append(self.alpha * x[:, t] + (1 - self.alpha) * out[-1])
        return torch.stack(out, 1)


class ETSFormerLite(nn.Module):
    """ETS_Former.ipynb: Transformer encoder followed by exponential-smoothing attention."""
    def __init__(self, d, d_model=64, nhead=8, layers=2, ff=256, dropout=0.1):
        super().__init__()
        self.emb = nn.Linear(d, d_model)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model, nhead, ff, dropout, batch_first=True), layers)
        self.esa = ESA(d_model); self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        return self.fc(self.esa(self.enc(self.emb(x)))[:, -1])


class ProbSparse(nn.Module):
    """ProbSparse self-attention of Informer.ipynb; the number of active keys is clamped to at least
    one (the notebook's factor*int(log(L)) is zero for a single-token input)."""
    def __init__(self, d_model, nhead, factor=5):
        super().__init__()
        self.h, self.d, self.factor = nhead, d_model, factor

    def forward(self, x):
        B, L, _ = x.shape; dk = self.d // self.h
        q = k = v = x.view(B, L, self.h, dk).transpose(1, 2)
        s = q @ k.transpose(-2, -1) / math.sqrt(dk)
        u = max(1, min(L, self.factor * int(np.log(max(L, 1)))))
        top, ix = torch.topk(s, u, -1)
        att = torch.softmax(top, -1)
        vv = torch.gather(v.unsqueeze(2).expand(-1, -1, L, -1, -1), 3, ix.unsqueeze(-1).expand(-1, -1, -1, -1, dk))
        return (att.unsqueeze(-2) @ vv).squeeze(-2).transpose(1, 2).reshape(B, L, self.d)


class InformerLite(nn.Module):
    """Informer.ipynb: encoder layers interleaved with ProbSparse attention, last-step decoder."""
    def __init__(self, d, d_model=64, nhead=8, layers=2, ff=256, dropout=0.1):
        super().__init__()
        self.emb = nn.Linear(d, d_model); self.pos = nn.Parameter(torch.zeros(1, 500, d_model))
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model, nhead, ff, dropout, batch_first=True) for _ in range(layers)])
        self.ps = ProbSparse(d_model, nhead); self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        z = self.emb(x) + self.pos[:, :x.shape[1]]
        for layer in self.layers:
            z = self.ps(layer(z))
        return self.fc(z[:, -1])


class _Unwrap(nn.Module):
    """Adapts the R3 classical models (which return (y, None)) to return y only."""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return self.m(x)[0]


CLASSICAL = ['cnn', 'lstm', 'lstmcnn', 'icb', 'tcnn', 'transformer', 'etsformer', 'informer', 'xlstm']
CLASSICAL_LABEL = {'cnn': 'CNN', 'lstm': 'LSTM', 'lstmcnn': 'LSTM--CNN', 'icb': 'ICB', 'tcnn': 'TCNN', 'transformer': 'Transformer',
                   'etsformer': 'ETSFormer', 'informer': 'Informer', 'xlstm': 'xLSTM'}


def build_classical(name, d):
    if name == 'cnn': return Simple1DCNN(d)
    if name == 'lstm': return _Unwrap(SimpleLSTM(d, 256, 1, 2))
    if name == 'lstmcnn': return HybridLSTMCNN(d)
    if name == 'icb': return ICBModel(d)
    if name == 'tcnn': return _Unwrap(TCNN(d))
    if name == 'transformer': return _Unwrap(TimeSeriesTransformer(d, d_model=64))
    if name == 'etsformer': return ETSFormerLite(d)
    if name == 'informer': return InformerLite(d)
    if name == 'xlstm': return XLSTMAttention(d)
    raise ValueError(name)


# ------------------------------------------------------------------ sequence-input multi-path core
class PathFusionNetSeq(nn.Module):
    """Multi-path core of PathFusionNet with a genuine temporal input. Each of the 48 look-back steps
    (all raw channels at that step) is one token and a 49th token carries the covariates at the target
    step; the inverted encoding of the window (Path 5) is added to every token. The LSTM, GRU,
    convolutional and causal-attention paths therefore run over T=49 positions, the gate pools the
    shared representation over time (GlobalAvgPool), and the forecast is read from the last position."""
    def __init__(self, n_ch, n_cov, target_ch, hidden=256, L=48, conv_kernels=None, base_paths=('lstm', 'gru', 'conv', 'attn'),
                 direct=True, gate_mode='adaptive'):
        """Ablation options (defaults = the evaluated model): direct=False drops Path 5 (the inverted encoding still
        enters the shared representation); gate_mode 'equal' (weights 1/P), 'fixed' (learned input-independent
        weights) or 'fixed_temp' (adaptive gate, temperature frozen at 1)."""
        super().__init__()
        self.base = PathFusionNet(n_ch, hidden, 1, paths=base_paths, conv_kernels=conv_kernels,
                                  gate_mode='fixed_temp' if gate_mode == 'fixed_temp' else 'adaptive')
        del self.base.path_gates
        self.step_proj = nn.Linear(n_ch, hidden); self.cov_proj = nn.Linear(n_cov, hidden)
        self.pos = nn.Parameter(torch.zeros(1, L + 1, hidden)); nn.init.normal_(self.pos, std=0.02)
        self.ivar = InvertedAttentionPath(n_ch, n_cov, L, hidden, target_ch=target_ch)
        self.mix = nn.LayerNorm(hidden)
        self.direct = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden)) if direct else None
        P = len(base_paths) + (1 if direct else 0)
        self.num_paths = P; self.path_names = list(base_paths) + (['ivar'] if direct else []); self.use_direct = direct; self.gate_mode = gate_mode
        if gate_mode == 'fixed': self.fixed_logits = nn.Parameter(torch.zeros(P))
        self.gate = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, P))

    def shared(self, xseq, xcov):
        hv = self.ivar(xseq, xcov)                                              # (B,1,h)
        tok = torch.cat([self.step_proj(xseq), self.cov_proj(xcov).unsqueeze(1)], 1) + self.pos
        return self.mix(tok + hv), hv                                           # (B,T,h)

    def forward_feat(self, x, xseq, xcov, force_gate=None):
        h, hv = self.shared(xseq, xcov)
        T = h.shape[1]
        outs = self.base.path_outputs(None, h) + ([self.direct(hv).expand(-1, T, -1)] if self.direct is not None else [])
        if self.gate_mode == 'equal': gates = torch.full((h.shape[0], self.num_paths), 1.0 / self.num_paths, device=h.device)
        elif self.gate_mode == 'fixed': gates = F.softmax(self.fixed_logits, dim=-1).expand(h.shape[0], self.num_paths)
        else: gates = F.softmax(self.gate(h.mean(1)) / self.base.temperature, dim=-1)  # pooled over time -> (B,P)
        if force_gate is not None:
            g = torch.zeros_like(gates); g[..., force_gate] = 1.0; gates = g
        combined = (torch.stack(outs, 2) * gates[:, None, :, None]).sum(2)
        feat = (self.base.fusion_layer(combined) + h)[:, -1, :]
        return self.base.output_proj(feat), feat, gates

    def forward(self, x, xseq, xcov, return_all=False):
        y, _, g = self.forward_feat(x, xseq, xcov)
        return (y, g) if return_all else (y, g.mean(0))


class PathFusionNetITSeq(PathFusionNetIT):
    """Prediction-level fusion of the sequence-input core with the iTransformer expert."""
    def forward_B(self, x, xseq, xcov, force_gate=None):
        return self.B.forward_feat(x, xseq, xcov, force_gate=force_gate)

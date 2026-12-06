"""
Shared code for the R3 (round-3 revision) experiments of PathFusionNet.

Design rule: the data pipeline, split, and the reference PathFusionNet model are
reproduced *exactly* as in PathFusionNet.ipynb so that clean-data numbers match
the published tables (the saved checkpoints in results_PathFusionNet-only/ are
reused for every test-time perturbation study).
"""
import os, math, time, json, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
CKPT_DIR = os.path.join(ROOT, 'checkpoints')  # not used by the R4 pipeline
OUT_DIR = os.path.join(os.environ.get('PFN_OUT', os.path.join(ROOT, 'outputs')), 'cache')
os.makedirs(OUT_DIR, exist_ok=True)

SOLAR_DIR = os.path.join(ROOT, 'data/data_solar')
WIND_DIR = os.path.join(ROOT, 'data/data_wind')
SITES = [
    ("Solar station site 1 (Nominal capacity-50MW).xlsx", SOLAR_DIR, 50),
    ("Solar station site 2 (Nominal capacity-130MW).xlsx", SOLAR_DIR, 130),
    ("Solar station site 3 (Nominal capacity-30MW).xlsx", SOLAR_DIR, 30),
    ("Solar station site 4 (Nominal capacity-130MW).xlsx", SOLAR_DIR, 130),
    ("Solar station site 5 (Nominal capacity-110MW).xlsx", SOLAR_DIR, 110),
    ("Solar station site 6 (Nominal capacity-35MW).xlsx", SOLAR_DIR, 35),
    ("Solar station site 7 (Nominal capacity-30MW).xlsx", SOLAR_DIR, 30),
    ("Solar station site 8 (Nominal capacity-30MW).xlsx", SOLAR_DIR, 30),
    ("Wind farm site 1 (Nominal capacity-99MW).xlsx", WIND_DIR, 99),
    ("Wind farm site 2 (Nominal capacity-200MW).xlsx", WIND_DIR, 200),
    ("Wind farm site 3 (Nominal capacity-99MW).xlsx", WIND_DIR, 99),
    ("Wind farm site 4 (Nominal capacity-66MW).xlsx", WIND_DIR, 66),
    ("Wind farm site 5 (Nominal capacity-36MW).xlsx", WIND_DIR, 36),
    ("Wind farm site 6 (Nominal capacity-96MW).xlsx", WIND_DIR, 96),
]
N_LAGS = 48
SEED = 42


def is_solar(site_number):
    return site_number <= 8


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# Data pipeline (mirrors load_and_preprocess_data in the notebook)
# ----------------------------------------------------------------------------
_RAW_CACHE = {}


def load_raw(site_number):
    """Raw dataframe indexed by timestamp, columns stripped, target renamed to Power(MW)."""
    if site_number in _RAW_CACHE:
        return _RAW_CACHE[site_number].copy()
    file, ddir, _ = SITES[site_number - 1]
    cache = os.path.join(OUT_DIR, f'raw_site_{site_number}.pkl')
    if os.path.exists(cache):
        data = pd.read_pickle(cache)
    else:
        data = pd.read_excel(os.path.join(ddir, file))
        data['Time(year-month-day h:m:s)'] = pd.to_datetime(data['Time(year-month-day h:m:s)'], errors='coerce')
        data.set_index('Time(year-month-day h:m:s)', inplace=True)
        data.columns = data.columns.str.strip()
        if 'Power (MW)' in data.columns:
            data.rename(columns={'Power (MW)': 'Power(MW)'}, inplace=True)
        data.to_pickle(cache)
    _RAW_CACHE[site_number] = data
    return data.copy()


def key_sensor(raw, site_number):
    cols = list(raw.columns)
    if is_solar(site_number):
        for c in ['Total solar irradiance (W/m2)', 'Global horizontal irradiance (W/m2)']:
            if c in cols:
                return c
    else:
        for c in cols:
            if 'wheel hub (m/s)' in c:
                return c
        for c in cols:
            if 'Wind speed' in c:
                return c
    raise ValueError('no key sensor')


def meteo_columns(raw):
    return [c for c in raw.columns if c != 'Power(MW)']


def build_features(raw, scalers=None, n_lags=N_LAGS):
    """Replicates the notebook: ffill -> MinMax on all columns -> 48 lags of scaled power
    -> drop first n_lags rows -> MinMax on X.  If `scalers` is given (fitted on clean
    data) they are applied instead of refitted, so perturbed inputs are mapped through
    the same normalisation the model was trained with."""
    df = raw.copy()
    df = df.ffill().bfill()  # bfill only matters for injected leading NaNs (keeps row alignment)
    if scalers is None:
        sc1 = MinMaxScaler().fit(df.values)
    else:
        sc1 = scalers[0]
    ds = pd.DataFrame(sc1.transform(df.values), columns=df.columns, index=df.index)
    lag_cols = {}
    for lag in range(1, n_lags + 1):
        lag_cols[f'lag_{lag}'] = ds['Power(MW)'].shift(lag)
    ds = pd.concat([ds, pd.DataFrame(lag_cols, index=ds.index)], axis=1)
    ds = ds.iloc[n_lags:]
    X = ds.drop(columns=['Power(MW)'])
    y = ds['Power(MW)']
    if scalers is None:
        sc2 = MinMaxScaler().fit(X.values)
    else:
        sc2 = scalers[1]
    Xs = sc2.transform(X.values).astype(np.float32)
    return Xs, y, (sc1, sc2), list(X.columns)


def split_indices(n, seed=SEED):
    idx = np.arange(n)
    idx_temp, idx_test = train_test_split(idx, test_size=0.2, random_state=seed)
    idx_train, idx_val = train_test_split(idx_temp, test_size=0.25, random_state=seed)
    return idx_train, idx_val, idx_test


def split_indices_chrono(n, frac=(0.6, 0.16, 0.24)):
    a = int(frac[0] * n); b = int((frac[0] + frac[1]) * n)
    return np.arange(0, a), np.arange(a, b), np.arange(b, n)


def build_windows(raw, scalers, n_lags=N_LAGS):
    """Multivariate look-back window for the sequence baselines: for every row t kept by
    build_features (rows n_lags..N-1), the scaled values of ALL raw channels at steps
    t-n_lags..t-1 (shape N' x n_lags x d_raw) and the scaled exogenous covariates at step t."""
    df = raw.copy().ffill().bfill()
    vals = scalers[0].transform(df.values).astype(np.float32)  # (N, d_raw), same scaler as the lag features
    cols = list(df.columns); pcol = cols.index('Power(MW)')
    N = len(vals)
    idx = np.arange(n_lags, N)[:, None] + np.arange(-n_lags, 0)[None, :]
    X_seq = vals[idx]  # (N', n_lags, d_raw), oldest -> newest
    X_cov = np.delete(vals[n_lags:], pcol, axis=1)  # covariates at step t
    return X_seq, X_cov, pcol


def window_features(d):
    """Flattened 48-step multivariate window (all channels) + covariates at t, as one feature vector."""
    return np.concatenate([d['X_seq'].reshape(len(d['X_seq']), -1), d['X_cov']], axis=1).astype(np.float32)


def get_site_data(site_number, split='random', windows=False):
    raw = load_raw(site_number)
    Xs, y, scalers, cols = build_features(raw)
    idx_train, idx_val, idx_test = split_indices(len(Xs)) if split == 'random' else split_indices_chrono(len(Xs))
    d = dict(raw=raw, X=Xs, y=y.values.astype(np.float32), index=y.index, cols=cols, scalers=scalers,
             idx_train=idx_train, idx_val=idx_val, idx_test=idx_test,
             n_meteo=len(cols) - N_LAGS, split=split)
    if windows:
        d['X_seq'], d['X_cov'], d['power_channel'] = build_windows(raw, scalers)
    return d


def to_tensor(X, device):
    return torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(device)


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    """Identical to the notebook (pre-LN, causal mask, residual)."""

    def __init__(self, hidden_dim, num_heads=8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        B, T, _ = x.shape
        xn = self.norm(x)
        Q = self.q_proj(xn).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(xn).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(xn).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        attn = self.dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, T, self.hidden_dim)
        return self.out_proj(out) + x


class PatchAttentionPath(nn.Module):
    """Patch-level (PatchTST-style) attention over the look-back window.
    The 48 lagged power values are split into P = 48/patch non-overlapping patches
    (oldest -> newest); every patch token is concatenated with the exogenous
    covariates, embedded, and processed by causal multi-head attention.  patch=1
    gives step-level (token per lag) attention, the most expensive setting."""

    def __init__(self, d_in, n_lags, patch, hidden_dim, num_heads=8):
        super().__init__()
        assert n_lags % patch == 0
        self.n_lags, self.patch, self.P = n_lags, patch, n_lags // patch
        self.n_meteo = d_in - n_lags
        self.embed = nn.Linear(patch + self.n_meteo, hidden_dim)
        self.pos = nn.Parameter(torch.zeros(1, self.P, hidden_dim))
        self.attn = MultiHeadAttention(hidden_dim, num_heads)

    def forward(self, x):  # x: (B,1,d) normalised raw input
        B = x.shape[0]
        meteo = x[:, 0, :self.n_meteo]
        lags = x[:, 0, self.n_meteo:].flip(-1)  # lag_48 ... lag_1 (oldest -> newest)
        tokens = lags.reshape(B, self.P, self.patch)
        tokens = torch.cat([tokens, meteo.unsqueeze(1).expand(-1, self.P, -1)], dim=-1)
        z = self.embed(tokens) + self.pos
        z = self.attn(z)
        return z[:, -1:, :]


class PointwiseConv1d(nn.Module):
    """1x1 convolution implemented as a per-position linear map (identical to nn.Conv1d with
    kernel_size=1; avoids a cuDNN failure observed for this shape on one site)."""
    def __init__(self, cin, cout):
        super().__init__()
        self.lin = nn.Linear(cin, cout)

    def forward(self, x):  # (B,C,T)
        return self.lin(x.transpose(1, 2)).transpose(1, 2)


class PathFusionNet(nn.Module):
    """Generalised AdaptiveMultiPathNet.  With paths=('lstm','gru','conv','attn') the
    parameter names are identical to the notebook model, so the published checkpoints
    load directly.  attn_patch=None -> original window-level attention path;
    attn_patch=p -> patch-level attention path over the 48 lags."""

    def __init__(self, input_dim, hidden_dim=256, output_dim=1,
                 paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=None, n_lags=N_LAGS,
                 conv_kernels=None, gate_mode='adaptive'):
        super().__init__()
        self.path_names = list(paths)
        self.num_paths = len(paths)
        self.hidden_dim = hidden_dim
        self.attn_patch = attn_patch
        self.gate_mode = gate_mode  # 'adaptive' | 'equal' | 'fixed' (learned input-independent) | 'fixed_temp' (adaptive, tau frozen at 1)
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        mods = []
        for p in paths:
            if p == 'lstm':
                mods.append(nn.LSTM(hidden_dim, hidden_dim, batch_first=True, dropout=0.1))
            elif p == 'gru':
                mods.append(nn.GRU(hidden_dim, hidden_dim, batch_first=True, dropout=0.1))
            elif p == 'conv':
                if conv_kernels is None:
                    mods.append(nn.Sequential(
                        nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2), nn.BatchNorm1d(hidden_dim), nn.GELU(),
                        nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1), nn.BatchNorm1d(hidden_dim), nn.GELU()))
                else:
                    layers = []
                    for k in conv_kernels:
                        conv = PointwiseConv1d(hidden_dim, hidden_dim) if k == 1 else nn.Conv1d(hidden_dim, hidden_dim, kernel_size=k, padding=k // 2)
                        layers += [conv, nn.BatchNorm1d(hidden_dim), nn.GELU()]
                    mods.append(nn.Sequential(*layers))
            elif p == 'attn':
                if attn_patch is None:
                    mods.append(MultiHeadAttention(hidden_dim, num_heads=8))
                else:
                    mods.append(PatchAttentionPath(input_dim, n_lags, attn_patch, hidden_dim, num_heads=8))
            else:
                raise ValueError(p)
        self.paths = nn.ModuleList(mods)
        self.path_gates = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, self.num_paths))
        self.path_projections = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(self.num_paths)])
        self.fusion_layer = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.1))
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(hidden_dim // 2, hidden_dim // 4), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim // 4, output_dim))
        self.temperature = nn.Parameter(torch.ones(1), requires_grad=(gate_mode != 'fixed_temp'))
        if gate_mode == 'fixed':
            self.fixed_logits = nn.Parameter(torch.zeros(self.num_paths))

    def path_outputs(self, x, h):
        outs = []
        for i, p in enumerate(self.path_names):
            if p in ('lstm', 'gru'):
                o, _ = self.paths[i](h)
            elif p == 'conv':
                o = self.paths[i](h.transpose(1, 2)).transpose(1, 2)
            elif p == 'attn':
                o = self.paths[i](x) if self.attn_patch is not None else self.paths[i](h)
            outs.append(self.path_projections[i](o))
        return outs

    def forward(self, x, force_gate=None, return_all=False):
        h = self.input_proj(x)
        outs = self.path_outputs(x, h)
        stacked = torch.stack(outs, dim=2)  # (B,T,P,h)
        if self.gate_mode == 'equal':
            gates = torch.full(h.shape[:2] + (self.num_paths,), 1.0 / self.num_paths, device=h.device)
        elif self.gate_mode == 'fixed':
            gates = F.softmax(self.fixed_logits, dim=-1).expand(h.shape[0], h.shape[1], self.num_paths)
        else:
            logits = self.path_gates(h)
            gates = F.softmax(logits / self.temperature, dim=-1)  # (B,T,P)
        if force_gate is not None:
            g = torch.zeros_like(gates)
            g[..., force_gate] = 1.0
            gates = g
        combined = (stacked * gates.unsqueeze(-1)).sum(dim=2)
        fused = self.fusion_layer(combined)
        feat = fused + h
        out = self.output_proj(feat[:, -1, :])
        if return_all:
            return out, gates[:, -1, :]
        return out, gates.mean(dim=(0, 1))


class SimpleLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, output_dim=1, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.fc(o[:, -1, :]), None


class TCNN(nn.Module):
    """As in tcnn.ipynb (features as channels; 4-conv stack + global pooling)."""

    def __init__(self, input_features):
        super().__init__()
        self.conv1, self.bn1, self.p1 = nn.Conv1d(input_features, 64, 3, padding=1), nn.BatchNorm1d(64), nn.PReLU()
        self.conv2, self.bn2, self.p2 = nn.Conv1d(64, 32, 3, padding=1), nn.BatchNorm1d(32), nn.PReLU()
        self.conv3, self.bn3, self.p3 = nn.Conv1d(32, 16, 3, padding=1), nn.BatchNorm1d(16), nn.PReLU()
        self.conv4 = nn.Conv1d(16, 1, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):  # x: (B,1,d)
        x = x.transpose(1, 2)
        x = self.p1(self.bn1(self.conv1(x)))
        x = self.p2(self.bn2(self.conv2(x)))
        x = self.p3(self.bn3(self.conv3(x)))
        x = self.conv4(x)
        return self.pool(x).squeeze(-1), None


class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=8, num_layers=2, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.positional_encoding = nn.Parameter(torch.zeros(1, 500, d_model))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=dropout)
        self.fc_out = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.input_embedding(x) + self.positional_encoding[:, :x.size(1), :]
        x = x.transpose(0, 1)
        x = self.encoder(x)
        x, _ = self.mha(x, x, x)
        x = x.transpose(0, 1)
        return self.fc_out(x[:, -1, :]), None


MODEL_SPECS = {
    'pfn_full':     dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=None),
    'pfn_nogru':    dict(kind='pfn', paths=('lstm', 'conv', 'attn'), attn_patch=None),
    'pfn_nolstm':   dict(kind='pfn', paths=('gru', 'conv', 'attn'), attn_patch=None),
    'pfn_norec':    dict(kind='pfn', paths=('conv', 'attn'), attn_patch=None),
    'pfn_noattn':   dict(kind='pfn', paths=('lstm', 'gru', 'conv'), attn_patch=None),
    'pfn_patch4':   dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=4),
    'pfn_patch8':   dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=8),
    'pfn_patch16':  dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=16),
    'pfn_step':     dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=1),
    'pfn_lite':     dict(kind='pfn', paths=('lstm', 'conv', 'attn'), attn_patch=8),
    'pfn_aug':      dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=None, augment=True),
    'pfn_gate_equal':  dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=None, gate_mode='equal'),
    'pfn_gate_fixed':  dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=None, gate_mode='fixed'),
    'pfn_temp_fixed':  dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=None, gate_mode='fixed_temp'),
    'pfn_k357':  dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=None, conv_kernels=(3, 5, 7)),
    'pfn_k333':  dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=None, conv_kernels=(3, 3, 3)),
    'pfn_k555':  dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=None, conv_kernels=(5, 5, 5)),
    'pfn_k135':  dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=None, conv_kernels=(1, 3, 5)),
    'pfn_k3711': dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=None, conv_kernels=(3, 7, 11)),
    'pfn_k359':  dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=None, conv_kernels=(3, 5, 9)),
    'pfn_k579':  dict(kind='pfn', paths=('lstm', 'gru', 'conv', 'attn'), attn_patch=None, conv_kernels=(5, 7, 9)),
    'lstm':         dict(kind='lstm'),
    'tcnn':         dict(kind='tcnn'),
    'transformer':  dict(kind='transformer'),
}


def build_model(name, input_dim):
    s = MODEL_SPECS[name]
    if s['kind'] == 'pfn':
        return PathFusionNet(input_dim, 256, 1, paths=s['paths'], attn_patch=s['attn_patch'],
                             conv_kernels=s.get('conv_kernels'), gate_mode=s.get('gate_mode', 'adaptive'))
    if s['kind'] == 'lstm':
        return SimpleLSTM(input_dim, 256, 1, 2)
    if s['kind'] == 'tcnn':
        return TCNN(input_dim)
    if s['kind'] == 'transformer':
        return TimeSeriesTransformer(input_dim, d_model=64)
    raise ValueError(name)


def load_published_pfn(site_number, input_dim, device):
    m = PathFusionNet(input_dim, 256, 1).to(device)
    sd = torch.load(os.path.join(CKPT_DIR, f'site_{site_number}_best_model.pth'), map_location=device)
    m.load_state_dict(sd)
    m.eval()
    return m


# ----------------------------------------------------------------------------
# Training (unified protocol = the notebook's PathFusionNet protocol)
# ----------------------------------------------------------------------------
def augment_batch(X, gen, noise_sd=0.02, mask_rate=0.1):
    """Input-noise + feature-dropout augmentation used for the 'pfn_aug' variant."""
    noise = torch.randn(X.shape, generator=gen, device=X.device) * noise_sd
    keep = (torch.rand(X.shape, generator=gen, device=X.device) > mask_rate).float()
    return ((X + noise) * keep).clamp(0.0, 1.0)


def train_model(name, X_train, y_train, X_val, y_val, device, num_epochs=300, patience=50, seed=SEED, verbose=False):
    set_seed(seed)
    model = build_model(name, X_train.shape[-1]).to(device)
    augment = MODEL_SPECS[name].get('augment', False)
    gen = torch.Generator(device=device).manual_seed(seed)
    criterion = nn.MSELoss()
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=25, factor=0.5)
    best, best_state, wait = float('inf'), None, 0
    hist = []
    for ep in range(num_epochs):
        model.train()
        opt.zero_grad()
        Xin = augment_batch(X_train, gen) if augment else X_train
        out, _ = model(Xin)
        loss = criterion(out, y_train.unsqueeze(1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.eval()
        with torch.no_grad():
            vo, _ = model(X_val)
            vl = criterion(vo, y_val.unsqueeze(1)).item()
        sched.step(vl)
        hist.append((loss.item(), vl))
        if vl < best:
            best, wait = vl, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
        if verbose and (ep + 1) % 50 == 0:
            print(f'  ep {ep+1} train {loss.item():.5f} val {vl:.5f}')
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


@torch.no_grad()
def predict(model, X, bs=8192):
    model.eval()
    outs = []
    for i in range(0, len(X), bs):
        o, _ = model(X[i:i + bs])
        outs.append(o.squeeze(-1).float().cpu())
    return torch.cat(outs).numpy()


def metrics(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return dict(rmse=float(np.sqrt(mean_squared_error(y, p))), mae=float(mean_absolute_error(y, p)),
                r2=float(r2_score(y, p)))


# ----------------------------------------------------------------------------
# Complexity accounting
# ----------------------------------------------------------------------------
def count_params(model):
    return sum(p.numel() for p in model.parameters())


def path_param_breakdown(model):
    if not isinstance(model, PathFusionNet):
        return {}
    d = {}
    for i, n in enumerate(model.path_names):
        d[n] = sum(p.numel() for p in model.paths[i].parameters()) + sum(p.numel() for p in model.path_projections[i].parameters())
    d['gate'] = sum(p.numel() for p in model.path_gates.parameters())
    d['fusion+head'] = sum(p.numel() for p in model.fusion_layer.parameters()) + sum(p.numel() for p in model.output_proj.parameters())
    d['input_proj'] = sum(p.numel() for p in model.input_proj.parameters())
    return d


def flops_per_sample(model, X1):
    """Forward FLOPs for a single sample using torch's flop counter (NaN on failure)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        model.eval()
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                model(X1)
        return float(fc.get_total_flops())
    except Exception:
        return float('nan')


@torch.no_grad()
def latency_ms(model, X, batch=1024, reps=50):
    model.eval()
    Xb = X[:batch]
    for _ in range(5):
        model(Xb)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        model(Xb)
    torch.cuda.synchronize()
    per_batch = (time.perf_counter() - t) / reps * 1000
    return per_batch, per_batch / batch


# ----------------------------------------------------------------------------
# Test-time perturbations in the raw sensor domain
# ----------------------------------------------------------------------------
def corrupt_missing(raw, rate, mode, rng, columns=None):
    df = raw.copy()
    cols = list(df.columns) if columns is None else columns
    n = len(df)
    if rate <= 0:
        return df
    if mode == 'mcar':
        for c in cols:
            m = rng.random(n) < rate
            df.loc[m, c] = np.nan
    elif mode == 'block':
        target = int(rate * n)
        masked = np.zeros(n, dtype=bool)
        while masked.sum() < target:
            L = int(rng.integers(4, 49))  # 1 h .. 12 h at 15-min resolution
            s = int(rng.integers(0, n - L))
            masked[s:s + L] = True
        df.loc[masked, cols] = np.nan
    else:
        raise ValueError(mode)
    return df


def corrupt_drift(raw, kind, level, site_number, rng):
    """Sensor faults on the meteorological channels (power telemetry untouched unless 'noise').
    kind: 'ramp'  -> additive bias growing linearly with time to `level` x range on all meteo channels
          'gain'  -> multiplicative gain (1+level) on the key sensor
          'stuck' -> key sensor frozen (stuck-at last value) in blocks covering `level` of the time
          'noise' -> zero-mean Gaussian noise with sd = level x range on all channels incl. power telemetry
    """
    df = raw.copy()
    n = len(df)
    met = meteo_columns(df)
    ks = key_sensor(df, site_number)
    tt = np.linspace(0, 1, n)
    if kind == 'ramp':
        for c in met:
            r = df[c].max() - df[c].min()
            df[c] = df[c].values + level * r * tt
    elif kind == 'gain':
        df[ks] = df[ks].values * (1.0 + level)
    elif kind == 'stuck':
        target = int(level * n)
        masked = np.zeros(n, dtype=bool)
        while masked.sum() < target:
            L = int(rng.integers(8, 97))  # 2 h .. 24 h
            s = int(rng.integers(0, n - L))
            masked[s:s + L] = True
        v = df[ks].values.astype(float).copy()
        v[masked] = np.nan
        df[ks] = pd.Series(v, index=df.index).ffill().bfill().values
    elif kind == 'noise':
        for c in df.columns:
            r = df[c].max() - df[c].min()
            df[c] = df[c].values + rng.normal(0, level * r, n)
    else:
        raise ValueError(kind)
    return df


def features_from_raw(raw_perturbed, site_data):
    Xp, _, _, _ = build_features(raw_perturbed, scalers=site_data['scalers'])
    return Xp


# ----------------------------------------------------------------------------
# Adversarial perturbations in the model-input (normalised) domain
# ----------------------------------------------------------------------------
def _grad_wrt_input(model, X, y):
    X = X.clone().detach().requires_grad_(True)
    with torch.backends.cudnn.flags(enabled=False):  # cuDNN RNN backward is unavailable in eval mode
        out, _ = model(X)
        loss = F.mse_loss(out.squeeze(-1), y)
        g, = torch.autograd.grad(loss, X)
    return g


def fgsm(model, X, y, eps):
    model.eval()
    g = _grad_wrt_input(model, X, y)
    return (X + eps * g.sign()).clamp(0, 1).detach()


def pgd(model, X, y, eps, steps=10, alpha=None):
    model.eval()
    alpha = eps / 4 if alpha is None else alpha
    Xa = X.clone().detach()
    for _ in range(steps):
        g = _grad_wrt_input(model, Xa, y)
        Xa = Xa + alpha * g.sign()
        Xa = torch.max(torch.min(Xa, X + eps), X - eps).clamp(0, 1).detach()
    return Xa


def save_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1)


def load_json(path):
    with open(path) as f:
        return json.load(f)

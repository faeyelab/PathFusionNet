"""Shared code for the R4 (fourth-round) revision of PathFusionNet.

Primary protocol of R4 = strict chronological evaluation:
  * per site, the first 60% of the samples (in time) train, the next 16% validate (early stopping,
    gate fitting), the last 24% test;
  * both min-max scalers are fitted on the training period only (no statistic of the validation or
    test period enters preprocessing);
  * predictions are converted back to MW with the power scaler, so errors can be reported in MW and
    as a percentage of the nominal (installed) capacity.
Everything else (48 lags, forward-fill, input blocks) is identical to the R3 pipeline in
common.py, whose model classes are reused unchanged.
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.preprocessing import MinMaxScaler

R3 = os.path.dirname(os.path.abspath(__file__))  # src/ (the R3 modules live next to this file)
sys.path.insert(0, R3)
from common import SITES, N_LAGS, load_raw, is_solar, key_sensor, meteo_columns, set_seed, metrics, count_params  # noqa: E402

R4 = os.path.dirname(R3)
OUT = os.environ.get('PFN_OUT', os.path.join(R4, 'outputs'))
RUNS = os.path.join(OUT, 'runs')
TAB = os.path.join(OUT, 'tables')
for _d in (RUNS, TAB, os.path.join(OUT, 'logs'), os.path.join(OUT, 'robust'), os.path.join(OUT, 'figs')):
    os.makedirs(_d, exist_ok=True)
SPLIT_FRAC = (0.60, 0.16, 0.24)
SUFFIX = '_cs'  # chronological, strict (train-period scalers)


def capacity(site):
    return float(SITES[site - 1][2])


def chrono_indices(n, frac=SPLIT_FRAC):
    a = int(frac[0] * n); b = int((frac[0] + frac[1]) * n)
    return np.arange(0, a), np.arange(a, b), np.arange(b, n)


def exante_raw(raw):
    """Ex-ante information set: every meteorological covariate is lagged by one step, so the value used for
    target step t is the last measured value (t-1); the power series is unchanged."""
    df = raw.copy()
    met = [c for c in df.columns if c != 'Power(MW)']
    df[met] = df[met].shift(1)
    return df


def build_inputs(raw, scalers, n_lags=N_LAGS):
    """Lag block (48 scaled power lags + covariates at t, scaled again by sc2), multivariate window
    (all raw channels at t-48..t-1) and covariates at t, all with the given (already fitted) scalers."""
    sc1, sc2 = scalers
    df = raw.copy().ffill().bfill()
    vals = sc1.transform(df.values).astype(np.float32)
    cols = list(df.columns); pcol = cols.index('Power(MW)')
    ds = pd.DataFrame(vals, columns=cols, index=df.index)
    lag = pd.concat([ds['Power(MW)'].shift(k).rename(f'lag_{k}') for k in range(1, n_lags + 1)], axis=1)
    ds = pd.concat([ds, lag], axis=1).iloc[n_lags:]
    X = ds.drop(columns=['Power(MW)'])
    y = ds['Power(MW)'].values.astype(np.float32)
    Xs = sc2.transform(X.values).astype(np.float32)
    N = len(vals)
    idx = np.arange(n_lags, N)[:, None] + np.arange(-n_lags, 0)[None, :]
    X_seq = vals[idx]
    X_cov = np.delete(vals[n_lags:], pcol, axis=1)
    return Xs, y, X_seq, X_cov, pcol, list(X.columns), ds.index


def fit_scalers(raw, n_train, n_lags=N_LAGS):
    """Fit sc1 on the raw rows up to the end of the training period and sc2 on the training lag block."""
    df = raw.copy().ffill().bfill()
    sc1 = MinMaxScaler().fit(df.values[: n_lags + n_train])
    vals = sc1.transform(df.values)
    cols = list(df.columns)
    ds = pd.DataFrame(vals, columns=cols, index=df.index)
    lag = pd.concat([ds['Power(MW)'].shift(k).rename(f'lag_{k}') for k in range(1, n_lags + 1)], axis=1)
    X = pd.concat([ds, lag], axis=1).iloc[n_lags:].drop(columns=['Power(MW)'])
    sc2 = MinMaxScaler().fit(X.values[:n_train])
    return sc1, sc2


_CACHE = {}


def get_site(site, exante=False):
    """All inputs of a site under the strict chronological protocol (exante=True: covariates lagged by one step)."""
    key = (site, exante)
    if key in _CACHE:
        return dict(_CACHE[key])
    raw = load_raw(site)
    if exante:
        raw = exante_raw(raw)
    n = len(raw) - N_LAGS
    tr, va, te = chrono_indices(n)
    scalers = fit_scalers(raw, len(tr))
    X, y, X_seq, X_cov, pcol, cols, index = build_inputs(raw, scalers)
    sc1 = scalers[0]
    d = dict(site=site, raw=raw, X=X, y=y, X_seq=X_seq, X_cov=X_cov, power_channel=pcol, cols=cols, index=index,
             scalers=scalers, idx_train=tr, idx_val=va, idx_test=te, n_meteo=len(cols) - N_LAGS,
             pmin=float(sc1.data_min_[pcol]), prange=float(sc1.data_range_[pcol]), cap=capacity(site), split='cs', exante=exante)
    _CACHE[key] = d
    return dict(d)


def to_mw(y_norm, d):
    return np.asarray(y_norm, dtype=np.float64) * d['prange'] + d['pmin']


def metrics_mw(y_norm, p_norm, d):
    """RMSE/MAE in MW and in % of nominal capacity, plus R^2 (unit-free)."""
    y, p = to_mw(y_norm, d), to_mw(p_norm, d)
    e = p - y
    rmse = float(np.sqrt(np.mean(e ** 2))); mae = float(np.mean(np.abs(e)))
    r2 = float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))
    return dict(rmse_mw=rmse, mae_mw=mae, rmse_pc=100 * rmse / d['cap'], mae_pc=100 * mae / d['cap'], r2=r2)


def run_path(tag):
    return os.path.join(RUNS, tag)


def parse_range(s):
    out = []
    for part in str(s).split(','):
        if '-' in part:
            a, b = part.split('-'); out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out

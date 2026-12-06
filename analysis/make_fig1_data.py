"""Data for Fig. 1: one real test-period window of a wind site and the internal states of the trained
PathFusionNet (seed 42) on it, so that the architecture figure shows the model's actual inputs, attention
maps, gate weights and forecast. The window is chosen mechanically (see SELECTION below).
Writes outputs/tables/fig1_sample.npz. Usage: python make_fig1_data.py [SITE]"""
import os, sys, math
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from r4common import *  # noqa
from r4_train import build_core, tag_of

SITE = int(sys.argv[1]) if len(sys.argv) > 1 else 10
SELECTION = ('test-period interval with the largest 12-h rise of measured power among the intervals whose '
             'absolute forecast error is below the median absolute error of the site')
torch.set_grad_enabled(False)
d = get_site(SITE)
model = build_core('seq', d)
model.load_state_dict(torch.load(run_path(tag_of('core_seq', SITE, 42) + '.pth'), map_location='cpu')); model.eval()
te = np.asarray(d['idx_test'])


def run(idx):
    xs, xc = torch.tensor(d['X_seq'][idx]), torch.tensor(d['X_cov'][idx])
    return xs, xc, model(None, xs, xc, return_all=True)


# forecasts over the whole test period (MW) -> mechanical choice of the shown interval
preds = np.concatenate([run(te[i:i + 4096])[2][0].squeeze(-1).numpy() for i in range(0, len(te), 4096)])
p_mw, y_mw = to_mw(preds, d), to_mw(d['y'][te], d)
err = np.abs(p_mw - y_mw)
pc = d['power_channel']; win_mw = to_mw(d['X_seq'][te][:, :, pc], d)
rise = y_mw - win_mw.min(1)                                    # rise from the window minimum to the target
ok = err < np.median(err)
k = int(np.argmax(np.where(ok, rise, -np.inf))); i0 = te[k]
print(f'site {SITE}: chosen test interval {d["index"][i0]}, rise {rise[k]:.1f} MW, error {err[k]:.2f} MW (median {np.median(err):.2f})')

# internal states on the chosen interval
xs, xc, _ = run([i0])
h, hv = model.shared(xs, xc)                                   # (1,49,256), (1,1,256)
outs = model.base.path_outputs(None, h) + [model.direct(hv).expand(-1, h.shape[1], -1)]
gates = F.softmax(model.gate(h.mean(1)) / model.base.temperature, dim=-1)[0].numpy()
att = model.base.paths[model.base.path_names.index('attn')]
B, T, _ = h.shape; xn = att.norm(h)
Q = att.q_proj(xn).view(B, T, att.num_heads, att.head_dim).transpose(1, 2)
K = att.k_proj(xn).view(B, T, att.num_heads, att.head_dim).transpose(1, 2)
S = Q @ K.transpose(-2, -1) / math.sqrt(att.head_dim)
S = S.masked_fill(torch.triu(torch.ones(T, T), 1).bool(), float('-inf'))
A_time = F.softmax(S, -1).mean(1)[0].numpy()                   # (49,49), mean over heads
iv = model.ivar
tok = torch.cat([iv.embed(xs.transpose(1, 2)), iv.cov_embed(xc).unsqueeze(1)], 1)
A_var = iv.encoder.layers[0].self_attn(tok, tok, tok, need_weights=True, average_attn_weights=True)[1][0].numpy()
yhat = float(to_mw(model(None, xs, xc)[0].item(), d)); ytrue = float(to_mw(d['y'][i0], d))
path_fc = [float(to_mw(model.forward_feat(None, xs, xc, force_gate=j)[0].item(), d)) for j in range(model.num_paths)]
# one-step forecasts of the preceding 12 intervals (3 h), for the output panel
prev = np.arange(i0 - 12, i0 + 1)
prev_fc = to_mw(run(prev)[2][0].squeeze(-1).numpy(), d)

raw = d['raw'].ffill().bfill(); t_index = d['index']
rows = raw.index.get_indexer(t_index[[i0]])[0]                 # raw row of the target interval
win_raw = raw.iloc[rows - 48: rows + 1]                        # 48 look-back steps + the target interval
np.savez_compressed(os.path.join(TAB, 'fig1_sample.npz'),
                    site=SITE, cap=d['cap'], selection=SELECTION, time=np.array([str(t) for t in win_raw.index]),
                    channels=np.array(list(raw.columns)), raw=win_raw.values.astype(np.float32),
                    xseq=xs[0].numpy(), xcov=xc[0].numpy(), power_channel=pc,
                    H0=h[0].numpy(), path_out=torch.stack(outs, 0)[:, 0].numpy(), path_names=np.array(model.path_names),
                    gates=gates, tau=float(model.base.temperature.item()), A_time=A_time, A_var=A_var,
                    yhat=yhat, ytrue=ytrue, path_fc=np.array(path_fc), prev_fc=prev_fc,
                    prev_true=to_mw(d['y'][prev], d), median_err=float(np.median(err)))
print('gates', dict(zip(model.path_names, np.round(gates, 3))), 'tau', round(float(model.base.temperature.item()), 3))
print(f'forecast {yhat:.1f} MW, measured {ytrue:.1f} MW, path forecasts {np.round(path_fc, 1)}')

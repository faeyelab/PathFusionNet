<p align="center">
  <img src="assets/banner.png" alt="PathFusionNet: adaptive multi-path fusion network for 15-min renewable power forecasting" width="100%">
</p>

# PathFusionNet: code and results

Code for the paper *PathFusionNet: An Adaptive Multi-Path Fusion Network for Renewable Power
Forecasting* (IEEE Transactions on Engineering Management, manuscript TEM-26-0045, revision R4).

PathFusionNet forecasts the active power of a wind or solar site one 15-min interval ahead. It reads
the last 12 h of all measured channels as a sequence of 49 tokens (48 look-back steps and the
covariates of the target interval). Five architecturally different paths (LSTM, GRU, convolution,
causal attention and a variate-level inverted encoding) process this sequence, and a content-aware
gate with a learnable temperature fuses them. The repository trains PathFusionNet and all 13
baselines under one strictly chronological protocol and regenerates every table and figure of the
paper, including the reserve and imbalance-cost analysis.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | data pipeline, models and training code, as they ran for the paper |
| `scripts/` | job lists, launcher, robustness runner, five-minute smoke test |
| `analysis/` | scripts that turn the run files into the tables, numbers and figures |
| `results/` | the tables, numbers and per-run metrics reported in the paper |
| `data/` | instructions for downloading the public data set |

Main files in `src/`:

| File | Role |
|---|---|
| `r4_models.py` | PathFusionNet (`PathFusionNetSeq`, the sequence-input model of the paper) and the classical baselines added in R4 |
| `pfnv.py` | the variate-level inverted-attention path |
| `pfnit.py` | the model of the previous version (single-token core plus iTransformer expert), kept for the ablation |
| `sota_models.py` | iTransformer, PatchTST, TimeMixer and DiffTime re-implementations |
| `common.py` | data loading, lag features, the four temporal paths and the gate (`PathFusionNet` class, wrapped by `PathFusionNetSeq`), classical baselines (LSTM, TCNN, Transformer), corruption functions |
| `r4common.py` | chronological 60/16/24 split, training-period scalers, MW conversion |
| `r4_train.py` | training of every model (one `Job` per model, site and seed) |
| `r4_worker.py` | restart-safe job queue (lock files; finished runs are skipped) |
| `r4_robust.py`, `r4_attrib.py` | robustness study and expected-gradient attributions |

In the job lists and run files, PathFusionNet is `core_seq`; `core_seq_no*`, `core_seq_gate_*`,
`core_seq_temp_fixed` and `core_seqk3711` are its ablations, `core_seq_aug` the variant trained with
input noise and masking, and `core_main` / `fin_main` the single-token model of the previous version.
A name ending in `@x` is trained with the ex-ante information set (covariates lagged by one interval).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.9
pip install -r requirements.txt                         # versions used for the paper
```

Download the data as described in [`data/README.md`](data/README.md).

## Smoke test (about five minutes on one GPU)

```bash
GPU=0 bash scripts/smoke_test.sh
```

It trains PathFusionNet and iTransformer for site 3 with two epochs, writes to `outputs_smoke/`, and
prints `SMOKE TEST PASSED`.

## Reproducing the paper

1. **Train all models** (2,562 runs: 14 sites, three seeds, the model variants in the job lists):

   ```bash
   GPUS="0 1 2" WORKERS=5 bash scripts/launch.sh
   ```

   Each run writes `outputs/runs/<tag>.npz` (test predictions, metrics, training history) and the
   checkpoint `<tag>.pth`. Rerunning the launcher resumes where it stopped.

2. **Robustness study and attributions** (needs the seed-42 runs):

   ```bash
   GPU=0 bash scripts/robustness.sh            # outputs/robust/site*.csv
   python src/r4_attrib.py 0                    # outputs/tables/attribution_*.csv
   ```

3. **Tables, numbers and figures:**

   ```bash
   python analysis/r4_analysis.py     # outputs/tables/numbers.json and tab_*.tex
   python analysis/r4_macros.py       # outputs/tables/r4_macros.tex (one LaTeX macro per number)
   python analysis/make_figs_r4.py    # Figs. 2-4 and Fig. S1
   python analysis/make_fig1_data.py  # real window and model internals for Fig. 1 (needs the seed-42 run of site 10)
   python analysis/make_fig1_r4.py    # Fig. 1 (falls back to results/tables/fig1_sample.npz)
   ```

To rerun step 3 without training, download `pathfusionnet_r4_runs.tar.gz` from the release page of
this repository and unpack it in the repository root. It holds the run files (predictions and
metrics, no checkpoints) and the robustness outputs used in the paper.

## Where each result comes from

| Paper item | File in `results/tables/` | Script |
|---|---|---|
| Table I (frontier, classical, equal-size controls) | `tab_sota.tex` | `r4_analysis.py` |
| Tables II-III (per-site errors) | `tab_solar.tex`, `tab_wind.tex` | `r4_analysis.py` |
| Table IV (ablation) | `tab_ablation.tex` | `r4_analysis.py` |
| Table V (reserve and imbalance cost) | `tab_value.tex` | `r4_analysis.py` |
| Tables S3-S9, S13, S14 | `tab_dm.tex`, `tab_longtail.tex`, `tab_missing.tex`, `tab_drift.tex`, `tab_adversarial.tex`, `tab_conflict.tex`, `tab_bidding.tex`, `tab_exante.tex`, `tab_classical.tex` | `r4_analysis.py` |
| Every number in the text | `numbers.json`, `r4_macros.tex` | `r4_analysis.py`, `r4_macros.py` |
| Table S2 (random split of the previous version) | `tab_random.tex` | not included; computed from the run files of the previous revision |

`results/run_metrics.csv` lists the test metrics of every run (RMSE and MAE in MW and in % of
capacity, R², parameters, epochs, training time).

## Headline results

Strict chronological protocol, 14 sites, mean of three seeds; nRMSE in % of nominal capacity.
p-values: Wilcoxon signed-rank test across the 14 sites (Holm-adjusted over the 13 baselines where noted).

| Comparison | Result |
|---|---|
| PathFusionNet | 3.28% nRMSE |
| vs. iTransformer | 3.7% lower nRMSE (Holm-adjusted p = 0.02), better at 11/14 sites, Diebold-Mariano 8 better / 0 worse |
| Two PathFusionNets vs. two iTransformers | 3.7% lower (p = 0.005) |
| vs. best classical model per site, chosen on validation | 4.7% lower (p = 0.02) |
| Single-token input (previous version) instead of the sequence | 4.1% higher error |
| Ex-ante information set, vs. iTransformer | +0.0% (p = 0.81): no difference detected |
| Level-conditioned bidding vs. accuracy gain over iTransformer | USD 2.14 M vs. 286 k per year (1,141-MW fleet) |

## Compute, seeds and determinism

All runs used NVIDIA A100 80 GB GPUs, with several jobs sharing a GPU. Training PathFusionNet takes
about 13 minutes per site and seed on a shared GPU; the 2,562 runs took about
157 hours of run time in total (summed over runs; up to 15 runs shared three GPUs at a time). Seeds 42, 43 and 44 are set
for NumPy and PyTorch (CPU and CUDA); cuDNN kernels are not forced to be deterministic, so a rerun
reproduces the reported metrics to within run-to-run noise (the across-seed standard deviation of a
site's nRMSE is 0.041 percentage points for PathFusionNet), not bit for bit. The tables in
`results/` are the ones in the paper.

## Data and license

The data are the public State Grid renewable-generation competition data (Chen and Xu, *Scientific
Data* 9, 577, 2022); see `data/README.md`. The code is released under the MIT License (`LICENSE`); the data keep the
license of their data record.

## Citation

```
@article{pathfusionnet,
  title   = {PathFusionNet: An Adaptive Multi-Path Fusion Network for Renewable Power Forecasting},
  journal = {IEEE Transactions on Engineering Management},
  note    = {Manuscript TEM-26-0045, under review}
}
```

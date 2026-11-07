# Fisher Vector encoding for hybrid CNN + ViT backbones in medical image classification

Code for the paper *Deep neural networks with Fisher vector encoding for medical image classification*
(Lyra, Fabris, Florindo; Applied Soft Computing, revised version). Every experiment reported in the
paper is produced by one of the drivers below, with its configuration given on the command line and
recorded in the result files.

## Setup

The experiments were run with Python 3.10.12, PyTorch 2.13.0 (CUDA 12.9), timm 1.0.30, medmnist 3.0.2 and
scikit-learn 1.7.2 on an NVIDIA L4; `requirements.txt` pins the complete environment. Create a virtual
environment and install it:

```
python3.10 -m venv venv && source venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu129
```

On a machine without a GPU use the CPU wheels instead (`--extra-index-url https://download.pytorch.org/whl/cpu`
and remove the `+cu129` suffixes); the code runs on CPU for small tests.

Data and models live under `~/data` by default (`--data-dir`, `--root-dir`, `--results-dir` override
this): MedMNIST is downloaded automatically by the `medmnist` package; ISIC 2018 Task 3 (official
training, validation and test sets) is fetched by `download_isic2018.sh`; the UCSD COVID-CT dataset
(`datasets/covid/images/CT_COVID`, `images/CT_NonCOVID`, `splits/*.txt`) must be placed by hand from the
authors' repository or a mirror; the external sets used for validation (ISIC 2019, COVID-CTset part 1)
are fetched by `download_external.sh`; the demographic metadata of the ISIC 2018 Task 3 images (age,
sex, site, exported from the ISIC archive API) and the official ISIC 2019 metadata file are fetched
into `datasets/isic_metadata/` by `download_isic_metadata.py`.

## Pipeline

`run_experiment.py` runs the whole pipeline for one dataset and one seed and is resumable: each step is
skipped when its artefact exists.

```
python run_experiment.py -d breastmnist --seed 0
```

1. fine-tune the backbone (`--net-epochs 20`, set `0` for the frozen backbone) and evaluate its native
   head (row `head=gap` in `results.jsonl`);
2. extract local features from the selected stages (`--stages 2`), split them to the common dimension,
   sub-sample `--max-samples 5000` training images (`--sampling entropy|random`) and fit the GMM
   (`-k 16`);
3. train the Fisher-vector classifier and evaluate it (row `head=fv`).

Common options (all drivers): `--image-size 224`, `--batch-size 16`, `--model efficientvit_b2`,
`--repeat-axis` (axis along which 2D weights are inflated for 3D datasets), `--num-workers`.
Dataset names are the MedMNIST keys (`breastmnist`, `organmnist3d`, ...), `isic2018` and `covidct`.

## Experiments of the paper

| Script | Paper section | What it does |
| --- | --- | --- |
| `run_experiment.py` | 6.2 (Tables 3, 4) | headline pipeline, native head and FV head, per seed |
| `run_bootstrap.py` | 6.2 (Table 4) | 95 % bootstrap confidence intervals of a run; writes `results_ci.jsonl` |
| `run_heads.py --regime A\|B` | 6.3 (Table 5) | eight pooling heads on cached frozen features, lr x weight-decay grid on validation, 3 classifier seeds; `results_heads.jsonl` |
| `run_e6a.py --regime A\|B` | 6.4 (Table 6) | transformer-component ablation: FV and GAP on convolution-only, attention-only and all-stage tokens; `results_e6.jsonl` |
| `run_heads.py --model <timm name> --experiment E6b` | 6.4 (Table 7) | the head comparison on other hybrid backbones (EfficientFormer-L1, MaxViT-T) |
| `run_sweeps.py --experiment E4\|E5\|E8` | 6.5, 6.6 (Figs 6, 7, Tables 8, 9) | GMM sample limit x K, sampling strategies, multi-stage fusion variants; `results_sweeps.jsonl` |
| `run_baseline.py --model <timm name>` | 6.7 (Table 10, part B) | identical-protocol baselines with validation-based checkpoint selection; `results_baselines.jsonl` |
| `run_cost.py` | 6.8 (Table 11) | timing, latency, memory, parameters and FLOPs; `results_cost.jsonl`, `cost_table.md` |
| `run_interp.py` | 6.9 (Figs 8, 9) | Grad-CAM, token-contribution maps, failure cases, confusion matrices |
| `run_robust.py` | 6.10 (Fig 10) | corruptions and input-resolution changes, FV vs native head; `results_robust.jsonl` |
| `run_e12b.py` | 6.10 (Fig 10) | multi-resolution GMM and multi-resolution classifier training |
| `run_external.py --external <set>` | 6.10 (Table 12) | zero-shot evaluation on ISIC 2019 and COVID-CTset; `results_external.jsonl` |
| `run_fairness.py -d isic2018` | 6.10 (Table 13) | both heads stratified by sex, age band and site on the ISIC 2018 test set and the ISIC 2019 external set, 3 seeds, bootstrap CIs; `results_fairness.jsonl`, per-image scores with ids in `fairness_preds/` |

`summarize_*.py` (standard library only) print the tables of the paper from the result files:

```
python summarize_e0.py results.jsonl
python summarize_heads.py results_heads.jsonl
python summarize_e6.py results_e6.jsonl results_baselines.jsonl
python summarize_sweeps.py results_sweeps.jsonl
python summarize_robust.py results_robust.jsonl
python summarize_external.py results_external.jsonl
python summarize_fairness.py results_fairness.jsonl [--metric auc|bacc|macro_f1] [--md]
```

Every result row carries the full configuration, the code version, library versions and timings, so
tables can be rebuilt from the `.jsonl` files alone.

## Unattended runs

`run_all.sh`, `run_heads.sh`, `run_sweeps.sh`, `run_e12b.sh`, `run_fairness.sh` and `run_campaign.sh` loop the drivers
over datasets and seeds, write a status file, sync the results directory to a cloud bucket after every
run and, when launched through `vm_startup.sh` on a cloud VM, power the machine off on completion or
timeout. They are plain bash and document their environment variables in their headers.

## Modules

`config.py` (command-line configuration and seeding), `datasets.py` (loaders, preprocessing, official
splits), `models.py` (backbone with the differentiable Fisher layer; 3D conversion in `converter.py`),
`features.py` (feature caches), `heads.py` (the compared pooling heads), `backbones.py` (token sets of
other backbones), `sweeps.py` (GMM and fusion variants), `external.py` (external datasets),
`engine.py` (training and evaluation).

## Legacy

`legacy/` keeps the scripts of the submitted version (`train_model.py`, `train_gmm.py`,
`train_classifier.py`, `test_*.py`, `variables.py`) for reference. They are superseded by the drivers
above and contain the issues corrected in the revision (test-set checkpoint selection of the baselines,
non-official ISIC 2018 split, double weighting of the GMM posteriors).

## Figures of the paper

`figures/` holds the scripts that draw the result figures from the files in `results/`
(the result files of the revision are included, except the per-image fairness scores):

```bash
cd figures && ./make_all.sh          # writes figures/out/*.pdf; PYTHON=... selects the interpreter
```

| script | figure | inputs |
|---|---|---|
| `fig_heads.py` | Fig. 4, eight pooling heads | `results_heads.jsonl` |
| `fig_e6.py` | Fig. 5, transformer-component ablation | `results_e6.jsonl` |
| `fig_sweep.py` | Fig. 6, GMM sample limit | `results_sweeps.jsonl` |
| `fig_kgrid.py` | Fig. 7, number of GMM components | `results_sweeps.jsonl` |
| `fig_failures.py` | Fig. 8 (failure cases) and Fig. 9 (confusion matrices) | `interp_<dataset>.json`, `figures/<dataset>/` from `run_interp.py` |
| `fig_robust.py` | Fig. 10, corruptions and resolution | `results_robust.jsonl` |

Figures 1 and 2 are TikZ diagrams in the manuscript source and Figure 3 is reproduced from the
MedMNIST paper. `FV_RESULTS` and `FV_FIGDIR` override the input and output directories.

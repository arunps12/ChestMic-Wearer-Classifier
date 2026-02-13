# ChestMic-Wearer-Classifier

Binary classification system that detects whether a diarized speech segment belongs to the **target child wearing a chest mic** (*wearer / on-body*) versus **any other speaker** in the environment (*non\_wearer / off-body*).

> **Key constraint:** the model must **not** learn male / female / child voice differences.  
> The task is purely **channel condition** (clarity, SNR, spectral tilt) — not speaker identity.

---

## Quick start

```bash
# 1. Clone
git clone https://github.com/arunps12/ChestMic-Wearer-Classifier.git
cd ChestMic-Wearer-Classifier

# 2. Install (requires uv — https://docs.astral.sh/uv/)
bash scripts/sh/00_env_uv.sh   # or: uv sync

# 3. Set your directory (see "Configuring scratch storage" below) change as needed according to your local setup; ensure it has sufficient space and is accessible
#    Edit configs/v1.yaml → scratch_root
#    Edit dvc.yaml         → replace every /scratch/users/arunps/… path

# 4. Verify
uv run wnw --help
```

## Pipeline

### Run everything end-to-end

```bash
bash scripts/sh/pipeline_v1.sh
```

### Run individual stages

| Script | Phase | What it does |
|---|---|---|
| `00_env_uv.sh` | Setup | `uv sync` — install dependencies |
| `01_download_export.sh` | 1 | Download Vaani + AudioSet → scratch |
| `02_build_master_manifest.sh` | 2 | Build `master_manifest_v1.jsonl` |
| `03_simulate.sh` | 3 | Simulate wearer / non\_wearer (speaker-invariant) |
| `04_extract_features.sh` | 4 | Log-mel 80 bins + CMVN + pooling → 160D |
| `05_train_xgb.sh` | 5 | Train XGBoost (`binary:logistic`) |
| `06_eval.sh` | 5 | Evaluate: ROC-AUC, PR-AUC, F1, confusion matrix |
| `07_infer.sh` | 6 | Diarization segments → wearer speaker selection |

### Inference on diarization output

```bash
bash scripts/sh/07_infer.sh /path/to/diarization.jsonl
```

### DVC pipeline (alternative)

The full pipeline is also defined in `dvc.yaml`. To reproduce:

```bash
uv run dvc repro          # runs all stages with dependency tracking
uv run dvc dag             # visualize the pipeline DAG
```

---

## CLI reference

All commands accept `--config configs/v1.yaml`:

```
wnw download-export        Phase 1 — download / export datasets to scratch
wnw build-master-manifest  Phase 2 — build master manifest JSONL
wnw simulate               Phase 3 — simulate wearer vs non_wearer
wnw extract-features       Phase 4 — extract 160D feature vectors
wnw train-xgb              Phase 5 — train XGBoost binary classifier
wnw eval                   Phase 5 — evaluate (--split test|val)
wnw infer                  Phase 6 — diarization → wearer selection (--diarization <path>)
```

---

## Project structure

```
├── configs/v1.yaml              # All parameters (datasets, simulation, features, training)
├── dvc.yaml                     # DVC pipeline definition
├── pyproject.toml               # PEP 621 packaging, wnw entry point
├── uv.lock                      # Reproducible dependency lock
├── scripts/sh/                  # Shell runners (per-stage + full pipeline)
├── src/wearer_nonwearer/
│   ├── cli.py                   # Click CLI — wnw command
│   ├── config/loader.py         # YAML config + scratch path resolution
│   ├── data/download.py         # Phase 1: Vaani streaming + AudioSet WDS export
│   ├── data/manifest.py         # Phase 2: master manifest builder / loader
│   ├── sim/transforms.py        # Audio transforms (LPF, SNR mixing, reverb)
│   ├── sim/simulate.py          # Phase 3: speaker-invariant simulation + splits
│   ├── features/extract.py      # Phase 4: log-mel + CMVN + mean/std pooling
│   ├── train/xgboost_train.py   # Phase 5: XGBoost training
│   ├── train/evaluate.py        # Phase 5: metrics + report
│   ├── infer/predict.py         # Phase 6: diarization → wearer selection
│   ├── eda.py                   # Phase 7: EDA + paired listening samples
│   └── utils/                   # audio IO, logging, scratch management
├── tests/                       # Unit tests (pytest)
└── docs/                        # Spec & planning documents
```

## Storage policy

| What | Where |
|---|---|
| Code, configs, manifests, docs | Git repo |
| Audio, features, models, reports | `scratch_root` directory (never committed) |
| HuggingFace cache | `scratch_root` via `HF_HOME` (never `$HOME`) |

All heavy artifacts (WAVs, `.npy` features, trained models, evaluation reports)
live under `scratch_root` defined in `configs/v1.yaml`.  
The `.gitignore` blocks `*.wav`, `*.npy`, `*.pt`, model files, etc.

---

## Configuring scratch storage

> **⚠️ Important for reproducibility**  
> The default `scratch_root` is set to `/scratch/users/arunps/wearer-nonwearer-v1`,
> which is specific to the UiO ML node where this project was developed.  
> **If you are running on a different machine you MUST change this path** to a
> location with enough free disk space (~50 GB recommended).

You need to update the scratch path in **two places**:

### 1. `configs/v1.yaml`

Open `configs/v1.yaml` and change `scratch_root`:

```yaml
# Before (UiO ML node default)
scratch_root: /scratch/users/arunps/wearer-nonwearer-v1

# After (your machine — pick any directory with enough space)
scratch_root: /data/myuser/wearer-nonwearer-v1      # Linux example
scratch_root: /tmp/wearer-nonwearer-v1               # quick local test
scratch_root: D:/ml-scratch/wearer-nonwearer-v1      # Windows example
```

The CLI reads `scratch_root` from this config and builds all sub-paths
automatically (`data_hf/`, `manifests/`, `features/`, `models/`, `reports/`).

You can also override it at runtime without editing the file:

```bash
SCRATCH_ROOT=/my/path uv run wnw download-export
```

### 2. `dvc.yaml`

The DVC pipeline file contains **absolute scratch paths** in its `outs:` and
`deps:` fields. Find-and-replace the base path:

```bash
# One-liner to update all occurrences (Linux / macOS)
sed -i 's|/scratch/users/arunps/wearer-nonwearer-v1|/data/myuser/wearer-nonwearer-v1|g' dvc.yaml
```

Or open `dvc.yaml` and replace every occurrence of
`/scratch/users/arunps/wearer-nonwearer-v1` with your chosen path.

> **Tip:** After changing the path, verify with `uv run dvc dag` — the DAG
> should render the same 6-stage pipeline regardless of the scratch location.

---

## Configuration

All parameters are in `configs/v1.yaml`:

- **scratch\_root** — base path for all heavy artifacts (**change this first — see above**)
- **datasets** — HuggingFace repo IDs, sample counts, streaming config
- **audio** — sample rate (16 kHz), mono, clip duration
- **simulation** — SNR ranges, LPF cutoffs, reverb params (wearer vs non\_wearer)
- **features** — n\_mels=80, n\_fft, hop\_length, fmin/fmax
- **training** — split ratios, XGBoost hyperparams
- **inference** — threshold, min speech duration

---

## Data sources

| Source | Classes | Method |
|---|---|---|
| [ARTPARK-IISc/Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani) | `adult_male`, `adult_female` | HF streaming, filter by gender |
| [confit/audioset-16khz-wds](https://huggingface.co/datasets/confit/audioset-16khz-wds) | `child`, `background` | WebDataset shards, label filter |

## Simulation strategy

The **same speech pool** (all adults + children) is used for **both** classes:

- **Wearer** (on-body): RMS normalize → mild/no LPF → high SNR (20–35 dB) → tiny reverb
- **Non\_wearer** (off-body): RMS normalize → stronger LPF → lower SNR (0–20 dB) → mild reverb

This ensures the model learns **channel condition**, not speaker identity.

---

## Development

```bash
uv sync --all-extras        # install dev dependencies
uv run pytest               # run tests
uv run ruff check src/      # lint
```

## License

MIT

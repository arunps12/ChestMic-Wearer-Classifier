# Wearer vs Non‑Wearer (Chest Mic) — End‑to‑End Plan (v1)

Generated on: 2026-02-13 (Europe/Oslo)

This document is a **reference plan** for building a **binary classifier** that detects whether a diarized speech segment belongs to the **target child wearing a chest mic** (**wearer/on‑body**) versus **any other speaker** in the environment (**non‑wearer/off‑body**).

> Critical constraint: the model **must not** learn *male vs female vs child* voice differences. The task is **ONLY** `wearer` vs `non_wearer`.

This plan follows a staged, production-friendly structure inspired by your existing spec style. fileciteturn0file0

---

## Objective

Build a system that:

1. Downloads source datasets from the Hugging Face Hub and stores them **only on UiO scratch** (no audio saved inside the git repo).
2. Creates a **master manifest** that references **real audio files on scratch**.
3. Generates a **simulated training dataset** for `wearer` vs `non_wearer` that is **speaker-invariant** (prevents cheating on pitch/age).
4. Trains a model using **XGBoost** over **log-mel (80 bins) + per-utterance CMVN + pooling** features.
5. Uses the trained model during inference to identify the wearer speaker within diarization output.

---

## Definitions

### Labels (binary)
- `wearer` (1): segments that sound like the child wearing the chest mic.
- `non_wearer` (0): segments from adults/other children not wearing the mic (near/mid/far all collapse into this class in v1).

### What “wearer vs non-wearer” means acoustically (single chest mic)
Wearer segments tend to have:
- higher direct energy at mic (but avoid relying on loudness alone)
- less room coloration
- different spectral tilt / high-frequency characteristics
- higher SNR relative to environmental noise
- fewer “room reverb” cues compared to a table mic scenario

Non-wearer segments tend to have:
- lower SNR
- stronger room coloration and/or high-frequency loss (off-axis, distance)
- more diffuse noise and less clarity

---

## Storage policy (non-negotiable)

- **No audio files** inside the project repository.
- Everything goes under scratch:

Suggested root:
`/scratch/users/arunps/wearer-nonwearer-v1/`

Suggested subfolders:
```
/scratch/users/arunps/wearer-nonwearer-v1/
  hf_cache/                 # HF caches (optional; can set HF_HOME)
  raw_downloads/            # temporary downloads (e.g., tar shards)
  exports/
    source_audio/           # optional: if you export/standardize speech clips
    synthetic_audio/        # optional: if you pre-generate synthetic clips
  manifests/
    master_manifest_v1.jsonl
    wearer_manifest_v1.jsonl
    splits/
      train.jsonl
      val.jsonl
      test.jsonl
  features/
    xgb_features_v1/
      X_train.npy
      y_train.npy
      X_val.npy
      y_val.npy
  models/
    xgb_wearer_v1.json
  reports/
    eda/
    eval/
```

---

## Phase 0 — Environment + HF cache on scratch

### (A) Put HF cache on scratch (recommended on UiO nodes)
In your shell (not notebook):
```bash
export HF_HOME=/scratch/users/arunps/wearer-nonwearer-v1/hf_cache
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HF_HUB_CACHE=$HF_HOME/hub
```

### (B) HF token handling
- Store `HF_TOKEN` in your `.env` (repo), but **do not commit it**.
- In notebooks, load via `python-dotenv` and pass token to HF where needed.

---

## Phase 1 — Download datasets to scratch (source audio)

### Goal
Download only what you need, and keep everything under scratch. All data MUST live under:

`/scratch/users/arunps/wearer-nonwearer-v1/`

The Git repository must NEVER contain: - Raw audio - Exported WAV
files - HuggingFace cache - Temporary shards

It may only contain: - Code - Config - Documentation - Manifests

------------------------------------------------------------------------

# 3. Scratch Folder Structure

    /scratch/users/arunps/wearer-nonwearer-v1/
      data_hf/
        raw/
          v1/
            audioset_wds_tmp/
        export/
          v1/
            adult_male/
            adult_female/
            child/
            background/
            master_manifest_v1.jsonl
        manifest/
          v1/
        reports/
          v1/

All dataset versions must be versioned (v1, v2, ...).

------------------------------------------------------------------------

# 4. HuggingFace Cache Configuration (Required)

HF cache must be redirected to scratch:

    HF_HOME=/scratch/users/arunps/.cache/huggingface
    HF_DATASETS_CACHE=/scratch/users/arunps/.cache/huggingface/datasets
    TRANSFORMERS_CACHE=/scratch/users/arunps/.cache/huggingface/transformers

Never allow HF cache in `$HOME`.

------------------------------------------------------------------------

# 5. Authentication

Set environment variable:

    HF_TOKEN=hf_xxxxx

Never store token inside: - Git repository - Python files - Committed
config

Use shell export or scratch-stored .env.

------------------------------------------------------------------------

# 6. Data Sources (Minimal Download Strategy)

The dataset will be rebuilt from scratch using minimal downloads only.

## 6.1 Adults (Male / Female)

Dataset: `ARTPARK-IISc/Vaani`

Policy: - Use streaming mode - Select only one district/config - Filter
by gender - Export only required sample count - Save as mono 16kHz WAV

Exports:

    export/v1/adult_male/
    export/v1/adult_female/

------------------------------------------------------------------------

## 6.2 Child Speech

Dataset: `confit/audioset-16khz-wds`

Use shards from:

    2m/train/*.tar

Include clips containing: - Child speech - Baby cry - Babbling - Baby
laughter

Stop downloading shards once target sample count is reached.

------------------------------------------------------------------------

## 6.3 Background (Non-Speech)

Dataset: `confit/audioset-16khz-wds`

Use minimal shards from:

    20k/train/*.tar

Exclude clips containing: - Speech - Talking - Singing - Voice -
Baby/child labels - Crying - Vocalization

Keep only environmental sounds.

------------------------------------------------------------------------

# 7. Export Rules

All exported audio must:

-   Be mono
-   Be resampled to 16kHz
-   Have deterministic filenames
-   Be logged in master manifest
-   Not exceed required class size

Exports must live in:

    export/v1/{class_name}/

------------------------------------------------------------------------

# 8. Master Manifest (Single Source of Truth)

File:

    export/v1/master_manifest_v1.jsonl

Each line:

{ "audio_path": "...", "label": "adult_male", "source": "vaani",
"speaker_id": "...", "meta": {...} }

Training must ONLY read from this manifest. Never scan directories
directly.

------------------------------------------------------------------------

# 9. Binary Mapping Strategy

Final training labels:

wearer → Target child chest mic recordings

non_wearer → adult_male + adult_female + child + background

------------------------------------------------------------------------

# 10. Reproducibility & Versioning

-   All exports under v1
-   Deterministic selection logic
-   Log counts in reports/v1
-   Stop downloading shards once target count reached
-   If dataset logic changes → bump to v2

------------------------------------------------------------------------

# 11. Strict Prohibitions

-   No audio in Git repo
-   No dataset in \$HOME
-   No hardcoded paths in code
-   No blind full-dataset downloads
-   No directory-based label inference
-   No duplicate exports


### Recommended approach (v1)
**Keep your current approach**:
1) Export target classes (adult_male, adult_female, child, background) as WAVs to scratch.
2) Write a master manifest `master_manifest_v1.jsonl` with absolute audio paths and metadata.

This gives you deterministic local files and avoids streaming fragility during training.

---

## Phase 2 — Build master manifest (already done)

You have:
- `master_manifest_v1.jsonl` with counts:
  - adult_male: 20000
  - adult_female: 20000
  - child: 13384
  - background: 14201

This is your **source pool** for simulation.

**Required schema per row** (example):
```json
{
  "audio_path": "/scratch/.../adult_male/vaani_....wav",
  "label": "adult_male",
  "source": "vaani",
  "speaker_id": "12345",
  "meta": {...}
}
```

---

## Phase 3 — Simulate `wearer` vs `non_wearer` (speaker-invariant)

### Key principle: prevent the model from learning speaker type
If you label:
- wearer = “child”
- non_wearer = “adult”
then the model will learn pitch/age. Don’t do that.

Instead:

### Strategy
Use **speech content** from *all speech sources* (adult_male + adult_female + child) and generate two channel conditions:

- **Wearer condition** (on-body chest mic)
- **Non-wearer condition** (off-body speakers in the room)

So the **same underlying speaker pool** appears in both classes.

### Inputs needed
- Speech pool: rows with label in `{adult_male, adult_female, child}`
- Noise pool: rows with label = `background` (for mixing)

### Transform recipe (v1 defaults)
Apply these to a clean speech clip (after trimming/padding to a fixed length, e.g., 3–5 seconds):

#### Wearer (on-body)
- RMS normalize to target (e.g., -20 dBFS) to avoid loudness cheating
- Mild low-pass: cutoff randomly 8–12 kHz (or no LPF)
- Add background noise at high SNR: 20–35 dB
- Very mild room effect (optional): tiny reverb / small “wet” mix

#### Non-wearer (off-body)
- RMS normalize to same target
- Stronger LPF: cutoff randomly 3–8 kHz (simulate off-axis + distance HF loss)
- Add background noise at lower SNR: 0–20 dB
- Optional mild reverb / coloration (do not overdo for chest mic)
- Optional random bandpass or spectral tilt

> Note: For chest mic, **RIR is optional**; HF roll-off + SNR are usually more important.

### Should you save synthetic audio?
You have two choices:

#### Option A — On-the-fly simulation (recommended)
- Do **not** write synthetic WAVs.
- At training time, load a speech clip + noise clip, apply transforms in memory, extract features, discard waveform.
- Pros: minimal disk, infinite variation, faster iteration.
- Cons: more CPU during training.

#### Option B — Pre-generate and save synthetic WAVs (easier debugging)
- Export synthetic files to:
  `/scratch/users/arunps/wearer-nonwearer-v1/exports/synthetic_audio/`
- Write `wearer_manifest_v1.jsonl` referencing those files.
- Pros: deterministic dataset, easy EDA, faster training.
- Cons: disk usage, less variation unless you generate many.

**Recommendation for v1:** Start with **Option B** for debugging and EDA (small/medium size),
then move to **Option A** for scaling.

---

## Phase 4 — Feature extraction for XGBoost

### Target features
- Log-mel spectrogram, 80 bins
- Per-utterance CMVN
- Pooling to fixed length:
  - mean over time (80)
  - std over time (80)
  - => 160-dim vector per clip

Optional add-ons (small scalar features):
- spectral tilt ratios (low/high band energy)
- spectral flatness mean
- zero-crossing rate mean

### Why this is speaker-robust
- CMVN reduces speaker coloration and amplitude differences
- pooling reduces dependence on pitch contours
- distance/occlusion/noise cues remain in spectral envelope

---

## Phase 5 — Train XGBoost (binary)

### Train/val/test splitting
To avoid leakage:

- Split by **source speaker_id** when available (Vaani has speakerID).
- For sources without speaker IDs, do a random split but ensure variety.

Recommended split:
- Train 80%
- Val 10%
- Test 10%
Stratify by label (`wearer` vs `non_wearer`).

### Training objective
- `binary:logistic`
- evaluation metrics:
  - ROC-AUC
  - PR-AUC
  - F1 at chosen threshold
  - confusion matrix

---

## Phase 6 — Inference: identify wearer speaker from diarization

Given diarization output segments with speaker labels (e.g., SPEAKER_00, SPEAKER_01):

1. For each segment:
   - load waveform
   - compute features
   - predict `p(wearer)`
2. Aggregate per diarized speaker:
   - `mean_p = mean(p(wearer) over segments)`
   - `n_secs = total speech seconds`
3. Choose wearer speaker as:
   - highest `mean_p`, with minimum speech duration constraint (e.g., > 30s total)

Output:
- wearer speaker id
- list of wearer segments
- list of non-wearer segments

---

## Phase 7 — EDA + sanity checks

Create an EDA notebook to:
- listen to random samples from each class
- inspect duration distributions
- confirm sampling rate consistency
- check that synthetic `wearer` and `non_wearer` sound different by channel, not by speaker identity

Critical sanity check:
- Sample the **same source clip** and generate:
  - one wearer version
  - one non_wearer version
Listen back: difference should be **clarity / noise / HF loss**, not voice identity.

---

## Phase 8 — Iteration roadmap (v2+)

Once binary works:

### Add “near-other” as a third class
- `wearer`
- `near_other`
- `far_other`

But only do this if you have:
- real wearable recordings with close interlocutors OR
- stronger simulation of close-off-body speech

### Add adversarial speaker-invariance (if you switch to neural model)
If you later move beyond XGBoost:
- add a speaker-type adversarial head (male/female/child) to force invariance

---

## Checklist (v1 deliverables)

- [ ] Scratch folder created and documented
- [ ] master_manifest_v1.jsonl finalized (done)
- [ ] synthetic dataset plan decided (Option B first)
- [ ] wearer_manifest_v1.jsonl created
- [ ] EDA notebook for manifests + durations + listening
- [ ] Feature extraction script/notebook (log-mel+CMVN+pooling)
- [ ] XGBoost training + evaluation report
- [ ] Inference script: diarization segments → wearer speaker selection

---

## Notes on dataset downloading (summary)

- Keep HF cache on scratch using `HF_HOME`.
- Download/export only needed subsets.
- Avoid saving any audio under the git repo.
- Track only manifests + code in git; track large artifacts on scratch (optionally DVC later).

End of plan.

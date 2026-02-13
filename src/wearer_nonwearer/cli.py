"""wnw — Wearer vs Non-Wearer CLI.

Single top-level CLI with subcommands mirroring the pipeline phases.
"""

from __future__ import annotations

import sys
from pathlib import Path

import click

from wearer_nonwearer.config.loader import load_config, resolve_scratch_paths, get_device
from wearer_nonwearer.utils.logging import setup_logging, get_logger


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
def main(verbose: bool) -> None:
    """Wearer vs Non-Wearer chest-mic binary classifier pipeline."""
    level = "DEBUG" if verbose else "INFO"
    setup_logging(level)


# ── helpers ──────────────────────────────────────────────────
def _load(config: str) -> dict:
    cfg = load_config(config)
    cfg = resolve_scratch_paths(cfg)
    return cfg


# ── audit ────────────────────────────────────────────────────
@main.command()
@click.option("--config", required=True, type=click.Path(exists=True), help="Config YAML path.")
def audit(config: str) -> None:
    """Phase 0 — Audit repository structure and scratch layout."""
    log = get_logger("audit")
    cfg = _load(config)

    log.info("=== Repository audit ===")
    repo_root = Path(__file__).resolve().parent.parent.parent
    log.info(f"Repo root: {repo_root}")

    # Print tree (ignoring .git)
    for p in sorted(repo_root.rglob("*")):
        if ".git" in p.parts:
            continue
        rel = p.relative_to(repo_root)
        log.info(f"  {rel}")

    # Check for audio files in repo
    audio_exts = {".wav", ".flac", ".mp3", ".ogg", ".tar", ".npy", ".npz", ".pt", ".ckpt"}
    bad = [p for p in repo_root.rglob("*") if p.suffix in audio_exts and ".git" not in p.parts]
    if bad:
        log.error(f"Found {len(bad)} prohibited files in repo!")
        for b in bad:
            log.error(f"  {b}")
    else:
        log.info("[green]No prohibited files in repo.[/green]")

    # Check scratch
    from wearer_nonwearer.utils.scratch import verify_scratch
    if verify_scratch(cfg):
        log.info("[green]Scratch directories OK.[/green]")
    else:
        log.warning("Some scratch directories missing — run setup-scratch")

    log.info(f"Device: {get_device(cfg)}")
    log.info("Audit complete.")


# ── setup-scratch ────────────────────────────────────────────
@main.command("setup-scratch")
@click.option("--config", required=True, type=click.Path(exists=True))
def setup_scratch(config: str) -> None:
    """Phase 0 — Create scratch directory structure."""
    cfg = _load(config)
    from wearer_nonwearer.utils.scratch import setup_scratch as _setup
    _setup(cfg)


# ── download-export ──────────────────────────────────────────
@main.command("download-export")
@click.option("--config", required=True, type=click.Path(exists=True))
def download_export(config: str) -> None:
    """Phase 1 — Download / export minimal dataset subsets to scratch."""
    cfg = _load(config)
    from wearer_nonwearer.data.download import download_and_export
    download_and_export(cfg)


# ── build-master-manifest ────────────────────────────────────
@main.command("build-master-manifest")
@click.option("--config", required=True, type=click.Path(exists=True))
def build_master_manifest(config: str) -> None:
    """Phase 2 — Build master manifest from exported audio."""
    cfg = _load(config)
    from wearer_nonwearer.data.manifest import build_master_manifest as _build
    _build(cfg)


# ── simulate ─────────────────────────────────────────────────
@main.command()
@click.option("--config", required=True, type=click.Path(exists=True))
def simulate(config: str) -> None:
    """Phase 3 — Simulate wearer vs non_wearer (speaker-invariant)."""
    cfg = _load(config)
    from wearer_nonwearer.sim.simulate import simulate_dataset, build_splits
    simulate_dataset(cfg)
    build_splits(cfg)


# ── extract-features ─────────────────────────────────────────
@main.command("extract-features")
@click.option("--config", required=True, type=click.Path(exists=True))
def extract_features(config: str) -> None:
    """Phase 4 — Extract log-mel + CMVN + pooling features."""
    cfg = _load(config)
    from wearer_nonwearer.features.extract import extract_features_from_manifest
    extract_features_from_manifest(cfg)


# ── train-xgb ────────────────────────────────────────────────
@main.command("train-xgb")
@click.option("--config", required=True, type=click.Path(exists=True))
def train_xgb(config: str) -> None:
    """Phase 5 — Train XGBoost binary classifier."""
    cfg = _load(config)
    from wearer_nonwearer.train.xgboost_train import train_xgboost
    train_xgboost(cfg)


# ── eval ─────────────────────────────────────────────────────
@main.command()
@click.option("--config", required=True, type=click.Path(exists=True))
@click.option("--split", default="test", help="Split to evaluate (test/val).")
def eval(config: str, split: str) -> None:
    """Phase 5 — Evaluate trained model."""
    cfg = _load(config)
    from wearer_nonwearer.train.evaluate import evaluate_model
    evaluate_model(cfg, split=split)


# ── infer ────────────────────────────────────────────────────
@main.command()
@click.option("--config", required=True, type=click.Path(exists=True))
@click.option("--diarization", required=True, type=click.Path(exists=True),
              help="Path to diarization JSONL or CSV.")
@click.option("--device", default=None, type=click.Choice(["cpu", "cuda", "auto"]),
              help="Override device selection.")
def infer(config: str, diarization: str, device: str | None) -> None:
    """Phase 6 — Identify wearer speaker from diarization output."""
    cfg = _load(config)
    from wearer_nonwearer.infer.predict import infer_wearer
    result = infer_wearer(cfg, diarization)

    log = get_logger("infer")
    log.info(f"Wearer speaker: {result['wearer_speaker']}")


if __name__ == "__main__":
    main()

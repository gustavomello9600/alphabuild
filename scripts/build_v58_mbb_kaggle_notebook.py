#!/usr/bin/env python3
"""
Build the Kaggle 2xT4 notebook and kernel-metadata.json for AlphaBuild Stage 6 v5.8-MBB (Gen 17-MBB).

Outputs:
  - notebooks/alphabuilder-v5-8-mbb-gen17.ipynb
  - data/kaggle_stage/kernel_stage6_v58_mbb/alphabuilder-v5-8-mbb-gen17.ipynb
  - data/kaggle_stage/kernel_stage6_v58_mbb/kernel-metadata.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKED_NB = REPO_ROOT / "notebooks" / "alphabuilder-v5-8-mbb-gen17.ipynb"
STAGE_DIR = REPO_ROOT / "data" / "kaggle_stage" / "kernel_stage6_v58_mbb"


def _code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.splitlines()],
    }


def _md_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in src.splitlines()],
    }


def build(
    input_dataset_slug: str = "gustavomello9600/alphabuilder-v58-mbb-inputs",
    warmup_dataset_slug: str = "gustavomello9600/alphabuilder-v3-3-warmup-4k",
    kernel_slug: str = "gustavomello9600/alphabuilder-v5-8-mbb-gen17",
) -> Tuple[Path, Path, Path]:
    TRACKED_NB.parent.mkdir(parents=True, exist_ok=True)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    c0_md = (
        "# AlphaBuild Stage 6 `v5.8-MBB` (Gen 17-MBB) — Kaggle 2×T4 Final Surgical Run\n\n"
        "- **Objetivo único:** vencer diretamente o **BESO 3D Pareto em `G2_bridge_mbb` (`> 0,819189`)** "
        "partindo do campeão `v57_gen16_best.pt` (`Combo = 0,6510`, `10/10` conectados), preservando 10/10 e domínio em `S1–S6 / G1–G4`.\n"
        "- **Invariantes:** 100% BESO-free em coleta/treino; inferência `v4.5` pura inalterada (`160` sims, nunca `--forbid-p1-remove`); "
        "Suíte Cega `T1–T6` preservada intacta.\n"
        "- **Tempo estimado em Kaggle 2×T4:** `~2,5–3,5h` relógio total (Step 1 coleta `2×6 = 12` eps `~1,2h` + Step 2 DDP 4 épocas `~22 min` + "
        "Step 3 screening `G2` `~20 min` + Step 4 eval completo `S1–S6 || G1–G4` `~50 min`)."
    )

    c1_env = r"""import os, subprocess, sys, time
from pathlib import Path
import torch

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("AB_FEM_BACKEND", "fast_amg")

n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f"PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()} | GPUs={n_gpus}")
assert n_gpus >= 1, "Ative GPU T4 x2 + Internet no Kaggle!"
for i in range(n_gpus):
    props = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({props.total_memory / 1024**3:.1f} GB)")
"""

    c2_repo = r"""BRANCH = "feat/stage6-v44-gate-a"
REPO_URL = "https://github.com/gustavomello9600/alphabuild.git"
REPO_DIR = Path("/tmp/alphabuild_v58")

if REPO_DIR.exists():
    subprocess.run(["rm", "-rf", str(REPO_DIR)], check=True)
subprocess.run(["git", "clone", "--branch", BRANCH, "--single-branch", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)
os.chdir(REPO_DIR)
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

for pkg in ("pyamg", "pytest"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
print(f"Checked out {BRANCH} @ {sha}")

# Fail-fast unit tests (<10s)
subprocess.run([
    sys.executable, "-m", "pytest",
    "tests/unit/test_v58_mbb.py",
    "tests/unit/test_stage6_v57_upgrades.py",
    "tests/unit/test_stage6_v56_upgrades.py",
    "-v",
], check=True)
"""

    c3_run = r"""# Executa o pipeline completo v5.8-MBB (Auditoria -> Coleta 2x6 -> DDP 4 ep -> Screening G2 -> Full S1-S6/G1-G4)
cmd = [
    sys.executable, "scripts/run_v58_mbb_kaggle.py",
    "--work-dir", "/kaggle/working/v58_mbb_work",
    "--search-roots", "/kaggle/input,/kaggle/working",
    "--episodes", "12",
    "--epochs", "4",
    "--lr", "8e-6",
    "--batch-size", "24",
    "--min-epoch-samples", "14000",
    "--mbb-policy-weight", "3.0",
    "--multisup-p1-weight", "2.5",
    "--max-full-eval-cands", "2",
    "--seed", "5817",
]
print("Running:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
"""

    c4_summary = r"""import json
from pathlib import Path

work = Path("/kaggle/working/v58_mbb_work")
verdict_p = work / "v58_mbb_eval" / "v58_mbb_final_verdict.json"
if verdict_p.exists():
    print(verdict_p.read_text(encoding="utf-8"))
else:
    print("Verdict JSON not found yet.")
for p in sorted(work.rglob("*.json")):
    print(f"  {p.relative_to(work)} ({p.stat().st_size/1024:.1f} KB)")
"""

    nb = {
        "cells": [
            _md_cell(c0_md),
            _code_cell(c1_env),
            _code_cell(c2_repo),
            _code_cell(c3_run),
            _code_cell(c4_summary),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    nb_str = json.dumps(nb, indent=2, ensure_ascii=False)
    TRACKED_NB.write_text(nb_str, encoding="utf-8")
    stage_nb = STAGE_DIR / TRACKED_NB.name
    stage_nb.write_text(nb_str, encoding="utf-8")

    meta = {
        "id": kernel_slug,
        "title": kernel_slug.split("/", 1)[-1],
        "code_file": TRACKED_NB.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [
            warmup_dataset_slug,
            input_dataset_slug,
        ],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    meta_path = STAGE_DIR / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built:\n  {TRACKED_NB}\n  {stage_nb}\n  {meta_path}")
    return TRACKED_NB, stage_nb, meta_path


if __name__ == "__main__":
    build()

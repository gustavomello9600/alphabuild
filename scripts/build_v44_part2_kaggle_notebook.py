#!/usr/bin/env python3
"""Build dual-use AlphaBuilder Stage 6 v4.4 Part 2 (Gen 3-5) Kaggle notebook & metadata.

Generates both:
1. Tracked repository notebook (`notebooks/alphabuilder-v4-4-stage-6-part2.ipynb`)
   usable directly in interactive Kaggle browser sessions or CLI push.
2. Gitignored Kaggle CLI staging bundle (`data/kaggle_stage/kernel_stage6_v44_part2/`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKED_NB_PATH = REPO_ROOT / "notebooks" / "alphabuilder-v4-4-stage-6-part2.ipynb"
STAGE_DIR = REPO_ROOT / "data" / "kaggle_stage" / "kernel_stage6_v44_part2"


def build() -> Tuple[Path, Path, Path]:
    """Generate `v4.4` Part 2 Kaggle notebook into both tracked repo path and staging folder."""
    TRACKED_NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    cell1 = """import os
import subprocess
import sys
import time
from pathlib import Path

SESSION_T0 = time.time()
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("AB_FEM_BACKEND", "fast_amg")

import torch

print("=" * 72)
print("AlphaBuilder v4.4 Part 2 (Gen 3->5) - Pure ADD/REM Unlocked + Resume")
print("=" * 72)
n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPUs: {n_gpus}")
assert n_gpus > 0, (
    "Nenhuma GPU CUDA detectada! No painel direito do Kaggle (Settings -> Accelerator), "
    "selecione 'GPU T4 x2' e ligue 'Internet' antes de executar."
)
for idx in range(n_gpus):
    props = torch.cuda.get_device_properties(idx)
    print(f"  GPU {idx}: {torch.cuda.get_device_name(idx)} ({props.total_memory / 1024**3:.1f} GB)")
"""

    cell2 = """BRANCH = "feat/stage6-v44-gate-a"
REPO_URL = "https://github.com/gustavomello9600/alphabuild.git"
REPO_DIR = Path("/tmp/alphabuild_v44_part2")

if REPO_DIR.exists():
    subprocess.run(["rm", "-rf", str(REPO_DIR)], check=True)
subprocess.run(
    ["git", "clone", "--branch", BRANCH, "--single-branch", "--depth", "1", REPO_URL, str(REPO_DIR)],
    check=True,
)

os.chdir(REPO_DIR)
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

for pkg in ("pyamg", "pytest"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

from alphabuilder.src.logic.selfplay.evaluator import HAS_FAST_FEM, resolve_fem_backend

commit_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
print(f"Active branch: {BRANCH} @ {commit_sha}")
print(f"HAS_FAST_FEM={HAS_FAST_FEM} | backend={resolve_fem_backend('fast_amg')}")

print("=" * 72)
print("Running Fail-Fast E2E Unit Tests (v4.1 + v4.2 + v4.3 + v4.4)")
print("=" * 72)
subprocess.run(
    [
        sys.executable,
        "-m",
        "pytest",
        "tests/unit/test_stage6_v41_upgrades.py",
        "tests/unit/test_stage6_v42_upgrades.py",
        "tests/unit/test_stage6_v43_upgrades.py",
        "tests/unit/test_stage6_v44_gate_a.py",
        "-v",
    ],
    check=True,
)
"""

    cell3 = """import json
import shutil

search_roots = [Path("/kaggle/input"), Path("/kaggle/working")]
WORK_DIR = Path("/kaggle/working/stage6_v44_part2_work")
(WORK_DIR / "checkpoints").mkdir(parents=True, exist_ok=True)
(WORK_DIR / "eval").mkdir(parents=True, exist_ok=True)

def _find_all(patterns):
    out = []
    seen = set()
    for pat in patterns:
        for root in search_roots:
            if root.exists():
                for p in sorted(root.rglob(pat)):
                    rp = str(p.resolve())
                    if rp not in seen:
                        seen.add(rp)
                        out.append(p)
    return out

def _copy_if_needed(src_path, dst_path):
    if not dst_path.exists() or dst_path.stat().st_size != src_path.stat().st_size:
        t0 = time.perf_counter()
        print(f"Copying {src_path} -> {dst_path} ({src_path.stat().st_size / 1e9:.2f} GB)...")
        shutil.copyfile(src_path, dst_path)
        print(f"Copied in {time.perf_counter() - t0:.1f}s")

dbs = _find_all(["warmup_v3_3_kaggle.db"])
splits = _find_all(["split_v3_3.json"])
assert dbs, (
    "warmup_v3_3_kaggle.db nao encontrado em /kaggle/input ou /kaggle/working! "
    "Anexe 'alphabuilder-v3-3-warmup-4k' (+ Add Input -> Datasets)."
)
src_db = dbs[0]
split_path = splits[0] if splits else None

LOCAL_DB_PATH = Path("/tmp/warmup_v3_3_kaggle.db")
_copy_if_needed(src_db, LOCAL_DB_PATH)

init_cands = _find_all([
    "v44_full_phys_uvit_selfplay_gen2.pt",
    "phys_uvit_selfplay_gen2.pt",
])
assert init_cands, (
    "v44_full_phys_uvit_selfplay_gen2.pt nao encontrado! "
    "Anexe 'gustavomello9600/alphabuilder-v4-4-part1-resume' (+ Add Input -> Datasets)."
)
init_ckpt = init_cands[0]

sp_db_specs = [
    ("selfplay_gen1.db", Path("/tmp/selfplay_gen1.db")),
    ("selfplay_gen2.db", Path("/tmp/selfplay_gen2.db")),
]
prior_sp_dbs = []
for pat, dst in sp_db_specs:
    found = _find_all([pat])
    assert found, f"{pat} nao encontrado em /kaggle/input ou /kaggle/working!"
    _copy_if_needed(found[0], dst)
    prior_sp_dbs.append(str(dst))

hist_cands = _find_all(["v44_full_selfplay_evolution_history.json"])
assert hist_cands, "v44_full_selfplay_evolution_history.json nao encontrado!"
prior_hist_path = hist_cands[0]

from alphabuilder.src.neural.inference import AlphaBuilderInference
_m = AlphaBuilderInference(init_ckpt, device="cpu")
print(f"Checked Init Checkpoint: {init_ckpt} | arch={_m.architecture} | ep={_m.epoch}")
assert _m.architecture == "phys_uvit"
del _m

print(f"Warmup DB    : {LOCAL_DB_PATH}")
print(f"Split JSON   : {split_path}")
print(f"Init Ckpt    : {init_ckpt}")
print(f"Prior SP DBs : {prior_sp_dbs}")
print(f"Prior History: {prior_hist_path}")
"""

    cell4 = """elapsed_h = (time.time() - SESSION_T0) / 3600.0
rem_wall_h = max(0.50, min(10.6, round(10.9 - elapsed_h, 2)))
print(f"Remaining wall-clock budget for v4.4 Part 2 (Gen 3-5): {rem_wall_h:.2f}h (elapsed={elapsed_h:.2f}h)")

cmd = [
    sys.executable,
    "scripts/run_selfplay_pipeline.py",
    "--mode", "full",
    "--init-checkpoint", str(init_ckpt),
    "--warmup-db", str(LOCAL_DB_PATH),
    "--prior-selfplay-dbs", ",".join(prior_sp_dbs),
    "--prior-history", str(prior_hist_path),
    "--work-dir", str(WORK_DIR),
    "--start-gen", "3",
    "--end-gen", "5",
    "--episodes-per-gen", "32",
    "--train-epochs", "5",
    "--batch-size", "32",
    "--lr", "5e-5",
    "--selfplay-fraction", "0.60",
    "--lambda-op", "0.20",
    "--sed-input-prob", "0.50",
    "--probe-prob", "0.45",
    "--num-simulations", "160",
    "--max-phase1-steps", "100",
    "--max-phase2-steps", "72",
    "--eval-p2-steps", "96",
    "--fem-backend", "fast_amg",
    "--v44-mcts",
    "--reuse-existing-gen-db",
    "--export-dir", "/kaggle/working",
    "--export-prefix", "v44_full_",
    "--max-wall-hours", str(rem_wall_h),
]
if split_path is not None:
    cmd.extend(["--split-json", str(split_path)])

print("Running Stage 6 v4.4 Part 2 Pipeline:", " ".join(cmd))
subprocess.run(cmd, check=True)
"""

    cell5 = """OUT_ROOT = Path("/kaggle/working")
hist_file = WORK_DIR / "selfplay_evolution_history.json"

print("=" * 72)
print("FINAL STAGE 6 v4.4 CONTINUOUS SUMMARY (Gen 1->5 vs Gate A.2 +0.4961 | SIMP +0.5092 | BESO 3D +0.6235)")
print("=" * 72)

if hist_file.exists():
    history = json.loads(hist_file.read_text(encoding="utf-8"))
    for entry in history:
        g = entry["generation"]
        c30 = entry.get("eval_canonical_30x8") or {}
        ext = entry.get("eval_canonical_extended") or {}
        ood = entry.get("eval_ood_g1_g4") or {}
        gs = entry.get("generation_stats") or {}
        prom = entry.get("promoted", True)
        rb = entry.get("rollback_reason")
        print(
            f"v4.4 Gen {g} ({float(entry.get('cumulative_gpu_hours') or 0.0):.2f} GPU-h, prom={prom}{'' if not rb else f' rb={rb}'}) | "
            f"30x8={float(c30.get('mean_score') or 0.0):+.3f} Ext={float(ext.get('mean_score') or 0.0):+.3f} OOD={float(ood.get('mean_score') or 0.0):+.3f} | "
            f"C_ext={float(ext.get('mean_compliance') or 0.0):.1f}J V_ext={float(ext.get('mean_volume') or 0.0)*100:.2f}% "
            f"Iy_ext={float(ext.get('mean_inertia_y') or 0.0):.4f} hol_ext={float(ext.get('mean_hollow_xy') or 0.0)*100:.1f}% | "
            f"conn={float(gs.get('conn_rate') or 0.0)*100:.1f}% REM%={float(gs.get('p2_rem_fraction') or 0.0)*100:.1f}% "
            f"probes={gs.get('probes_adopted', 0)}/{gs.get('probes_run', 0)}"
        )
    shutil.copy2(hist_file, OUT_ROOT / "selfplay_v44_full_evolution_history.json")

for pt in sorted(OUT_ROOT.glob("v44_full_*.pt")):
    print(f"Exported ckpt: {pt} ({pt.stat().st_size / 1e6:.2f} MB)")
for dbp in sorted(OUT_ROOT.glob("selfplay_gen*.db")):
    print(f"Exported DB  : {dbp} ({dbp.stat().st_size / 1e6:.2f} MB)")
print("Stage 6 v4.4 Part 2 pipeline finished cleanly.")
"""

    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": (
                    "# AlphaBuilder v4.4 Part 2 (Gen 3 → Gen 5) — Stage 6 Pure ADD/REM Unlocked (`2 x Tesla T4`)\n\n"
                    "Continuação da campanha **`v4.4 Full`** na branch **`feat/stage6-v44-gate-a`**, partindo do checkpoint promovido `v4.4 Gen 2` (`Ext = +0.5277`, `C = 351.8 J`, `OOD = 4/4 +0.3808`):\n"
                    "1. **Estado contínuo de retomada:** monta o dataset privado `alphabuilder-v4-4-part1-resume` (`gen2.pt`, `selfplay_gen1.db`, `selfplay_gen2.db`, `v44_full_selfplay_evolution_history.json`) e inicializa o incumbente de rollback (`ood_conn=4`, `combo=+0.4543`).\n"
                    "2. **Cadência calibrada (3 gerações em 1 sessão):** `32 eps/gen`, `probe_prob=0.45`, `max_phase2_steps=72`, mantendo avaliação estendida/OOD em `P2=96` para caber `Gen 3 → Gen 5` dentro de ~10h.\n"
                    "3. **Entrada do Tier 3 + T2 reforçado:** currículo `T0/T1/T2/T3` com `(0.25, 0.25, 0.25, 0.25)` na Gen 3 e reforço de escavação SED em sobrepeso (`V > 16.5% -> 88/12 carve`)."
                ),
            },
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell1},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell2},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell3},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell4},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell5},
        ],
        "metadata": {
            "accelerator": "GPU",
            "kaggle": {
                "accelerator": "nvidiaTeslaT4",
                "dataSources": [],
                "dockerImageVersionId": 31193,
                "isGpuEnabled": True,
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
            },
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    nb_text = json.dumps(nb, indent=1) + "\n"
    TRACKED_NB_PATH.write_text(nb_text, encoding="utf-8")
    stage_nb_path = STAGE_DIR / "alphabuilder-v4-4-stage-6-part2.ipynb"
    stage_nb_path.write_text(nb_text, encoding="utf-8")

    meta_path = STAGE_DIR / "kernel-metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "id": "gustavomello9600/alphabuilder-v4-4-stage-6-part2",
                "title": "alphabuilder-v4-4-stage-6-part2",
                "code_file": "alphabuilder-v4-4-stage-6-part2.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "dataset_sources": [
                    "gustavomello9600/alphabuilder-v3-3-warmup-4k",
                    "gustavomello9600/alphabuilder-v4-4-part1-resume",
                ],
                "competition_sources": [],
                "kernel_sources": [],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("Built:", TRACKED_NB_PATH, stage_nb_path, meta_path)
    return TRACKED_NB_PATH, stage_nb_path, meta_path


if __name__ == "__main__":
    build()

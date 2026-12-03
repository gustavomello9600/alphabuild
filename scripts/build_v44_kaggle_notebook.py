#!/usr/bin/env python3
"""Build dual-use AlphaBuilder Stage 6 v4.4 Kaggle training notebook & metadata.

Generates both:
1. Tracked repository notebook (`notebooks/alphabuilder-v4-4-stage-6-full.ipynb`)
   usable directly in interactive Kaggle browser sessions (e.g., secondary account).
2. Gitignored Kaggle CLI staging bundle (`data/kaggle_stage/kernel_stage6_v44_full/`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKED_NB_PATH = REPO_ROOT / "notebooks" / "alphabuilder-v4-4-stage-6-full.ipynb"
STAGE_DIR = REPO_ROOT / "data" / "kaggle_stage" / "kernel_stage6_v44_full"


def build() -> Tuple[Path, Path, Path]:
    """Generate `v4.4` Kaggle notebook into both tracked repo path and staging folder."""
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
print("AlphaBuilder v4.4 Full - Stage 6 Pure ADD/REM Unlocked + SED Probes")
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
REPO_DIR = Path("/tmp/alphabuild_v44_full")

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
import re
import shutil

search_roots = [Path("/kaggle/input"), Path("/kaggle/working")]
WORK_DIR = Path("/kaggle/working/stage6_v44_full_work")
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

dbs = _find_all(["warmup_v3_3_kaggle.db"])
splits = _find_all(["split_v3_3.json"])
assert dbs, (
    "warmup_v3_3_kaggle.db nao encontrado em /kaggle/input ou /kaggle/working! "
    "Anexe o dataset 'alphabuilder-v3-3-warmup-4k' (+ Add Input -> Datasets)."
)
src_db = dbs[0]
split_path = splits[0] if splits else None

LOCAL_DB_PATH = Path("/tmp/warmup_v3_3_kaggle.db")
if not LOCAL_DB_PATH.exists() or LOCAL_DB_PATH.stat().st_size != src_db.stat().st_size:
    t0 = time.perf_counter()
    print(f"Copying {src_db} -> {LOCAL_DB_PATH} ({src_db.stat().st_size / 1e9:.2f} GB)...")
    shutil.copyfile(src_db, LOCAL_DB_PATH)
    print(f"Copied in {time.perf_counter() - t0:.1f}s")

init_cands = _find_all([
    "v43_full_phys_uvit_selfplay_gen8.pt",
    "phys_uvit_selfplay_gen8.pt",
    "v43_full_phys_uvit_selfplay_gen7.pt",
    "v42_full_phys_uvit_selfplay_gen6.pt",
])
assert init_cands, (
    "Checkpoint inicial (v43_full_phys_uvit_selfplay_gen8.pt) nao encontrado em /kaggle/input ou /kaggle/working! "
    "Anexe o output/dataset com o .pt ou envie o arquivo de 19.7 MB diretamente para /kaggle/working/."
)
init_ckpt = init_cands[0]

from alphabuilder.src.neural.inference import AlphaBuilderInference
_m = AlphaBuilderInference(init_ckpt, device="cpu")
print(f"Checked Init Checkpoint: {init_ckpt} | arch={_m.architecture} | ep={_m.epoch}")
assert _m.architecture == "phys_uvit"
del _m

print(f"Warmup DB : {LOCAL_DB_PATH}")
print(f"Split JSON: {split_path}")
print(f"Init Ckpt : {init_ckpt}")
"""

    cell4 = """elapsed_h = (time.time() - SESSION_T0) / 3600.0
rem_wall_h = max(0.50, min(10.8, round(11.1 - elapsed_h, 2)))
print(f"Remaining wall-clock budget for v4.4 Full Gens 1-4: {rem_wall_h:.2f}h (elapsed={elapsed_h:.2f}h)")

cmd = [
    sys.executable,
    "scripts/run_selfplay_pipeline.py",
    "--mode", "full",
    "--init-checkpoint", str(init_ckpt),
    "--warmup-db", str(LOCAL_DB_PATH),
    "--work-dir", str(WORK_DIR),
    "--start-gen", "1",
    "--end-gen", "4",
    "--episodes-per-gen", "40",
    "--train-epochs", "5",
    "--batch-size", "32",
    "--lr", "5e-5",
    "--selfplay-fraction", "0.60",
    "--lambda-op", "0.20",
    "--sed-input-prob", "0.50",
    "--probe-prob", "0.65",
    "--num-simulations", "160",
    "--max-phase1-steps", "100",
    "--max-phase2-steps", "80",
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

print("Running Stage 6 v4.4 Full Pipeline:", " ".join(cmd))
subprocess.run(cmd, check=True)
"""

    cell5 = """OUT_ROOT = Path("/kaggle/working")
hist_file = WORK_DIR / "selfplay_evolution_history.json"

print("=" * 72)
print("FINAL STAGE 6 v4.4 FULL SUMMARY (vs Gate A.2 +0.4961 | SIMP_cont +0.5092 | BESO 3D +0.6235)")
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
print("Stage 6 v4.4 Full pipeline finished cleanly.")
"""

    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": (
                    "# AlphaBuilder v4.4 Full — Stage 6 Pure ADD/REM Unlocked + SED Probes (`2 x Tesla T4`)\n\n"
                    "Execução limpa da campanha **`v4.4 Full`** na branch **`feat/stage6-v44-gate-a`**, partindo do checkpoint `v4.3 Gen 8` (`+0.4961` no Gate A.2):\n"
                    "1. **Regras fixas de produção preservadas:** Fase 1 estritamente **apoios -> cargas** (`bidirectional_p1=False`) com espectro completo (`forbid_remove_in_growth=False`); Fase 2 **sem SWAP** (`allow_swap_macro=False`), interior desbloqueado (`surface_only_remove=False`) e reuso real da árvore MCTS.\n"
                    "2. **Trust Region ancorada no melhor pico FEM** com *rollback* de excursão e restauração final garantida (`rollbacks_to_best`).\n"
                    "3. **Sondas contrafactuais SED puras (`0.65`)** para ensinar escavação da alma neutra (`sed_core_carve_pure`) e reforço dos banzos (`sed_flange_add_pure`) com supervisão de `value_head`, `logC` e `policy_remove` em geometrias ocas.\n"
                    "4. **Exportação incremental em `/kaggle/working/`** ao final de cada geração (seguro para sessão interativa via navegador)."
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
    stage_nb_path = STAGE_DIR / "alphabuilder-v4-4-stage-6-full.ipynb"
    stage_nb_path.write_text(nb_text, encoding="utf-8")

    meta_path = STAGE_DIR / "kernel-metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "id": "gustavomello9600/alphabuilder-v4-4-stage-6-full",
                "title": "alphabuilder-v4-4-stage-6-full",
                "code_file": "alphabuilder-v4-4-stage-6-full.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "dataset_sources": [
                    "gustavomello9600/alphabuilder-v3-3-warmup-4k",
                ],
                "competition_sources": [],
                "kernel_sources": [
                    "gustavomello9600/alphabuilder-v4-3-stage-6-full",
                ],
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

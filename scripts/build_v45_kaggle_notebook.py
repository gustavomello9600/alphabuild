#!/usr/bin/env python3
"""Build dual-use AlphaBuilder Stage 6 v4.5 (Gen 5 Zero-Shot Gate + Gen 6-7) Kaggle notebook & metadata.

Generates both:
1. Tracked repository notebook (`notebooks/alphabuilder-v4-5-stage-6-gen6-7.ipynb`)
   usable directly in interactive Kaggle browser sessions or CLI push.
2. Gitignored Kaggle CLI staging bundle (`data/kaggle_stage/kernel_stage6_v45_gen6_7/`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKED_NB_PATH = REPO_ROOT / "notebooks" / "alphabuilder-v4-5-stage-6-gen6-7.ipynb"
STAGE_DIR = REPO_ROOT / "data" / "kaggle_stage" / "kernel_stage6_v45_gen6_7"


def build() -> Tuple[Path, Path, Path]:
    """Generate `v4.5` Kaggle notebook into both tracked repo path and staging folder."""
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
print("AlphaBuilder v4.5 (Gen 5 Zero-Shot Gate + Gen 6->7) - Fair STOP + Pure SED")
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
REPO_DIR = Path("/tmp/alphabuild_v45")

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
print("Running Fail-Fast E2E Unit Tests (v4.1 + v4.2 + v4.3 + v4.4 + v4.5)")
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
        "tests/unit/test_stage6_v45_upgrades.py",
        "-v",
    ],
    check=True,
)
"""

    cell3 = """import json
import shutil

search_roots = [Path("/kaggle/input"), Path("/kaggle/working")]
WORK_DIR = Path("/kaggle/working/stage6_v45_work")
(WORK_DIR / "checkpoints").mkdir(parents=True, exist_ok=True)
(WORK_DIR / "eval").mkdir(parents=True, exist_ok=True)
ZS_DIR = Path("/kaggle/working/eval_reports_v45_zeroshot")
ZS_DIR.mkdir(parents=True, exist_ok=True)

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
assert dbs, "warmup_v3_3_kaggle.db nao encontrado! Anexe 'gustavomello9600/alphabuilder-v3-3-warmup-4k'."
LOCAL_DB_PATH = Path("/tmp/warmup_v3_3_kaggle.db")
_copy_if_needed(dbs[0], LOCAL_DB_PATH)
split_path = splits[0] if splits else None

init_cands = _find_all(["v44_full_phys_uvit_selfplay_gen5.pt", "phys_uvit_selfplay_gen5.pt"])
assert init_cands, "v44_full_phys_uvit_selfplay_gen5.pt nao encontrado! Anexe 'gustavomello9600/alphabuilder-v4-4-part2-resume'."
init_ckpt = init_cands[0]

prior_sp_dbs = []
for g in (1, 2, 3, 4, 5):
    pat = f"selfplay_gen{g}.db"
    found = _find_all([pat])
    assert found, f"{pat} nao encontrado em /kaggle/input!"
    dst = Path(f"/tmp/{pat}")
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
print(f"Prior SP DBs : {len(prior_sp_dbs)} ({prior_sp_dbs})")
print(f"Prior History: {prior_hist_path}")
"""

    cell4 = """print("=" * 72)
print("STAGE A: ZERO-SHOT GATE (Gen 5 frozen weights + --v45-mcts on S1-S6 Ext & OOD G1-G4)")
print("=" * 72)
zs_t0 = time.time()

zs_ext_json = ZS_DIR / "eval_gen5_v45_zeroshot_extended.json"
zs_ood_json = ZS_DIR / "eval_gen5_v45_zeroshot_ood.json"
zs_ext_db = ZS_DIR / "eval_gen5_v45_zeroshot_ext.db"
zs_ood_db = ZS_DIR / "eval_gen5_v45_zeroshot_ood.db"

cmd_ext = [
    sys.executable, "scripts/evaluate_inference_scenarios.py",
    "--checkpoint", str(init_ckpt),
    "--prefix", "v45_zs_ext",
    "--checkpoint-version", "v44-gen5-v45-zeroshot-ext",
    "--db-path", str(zs_ext_db),
    "--json-out", str(zs_ext_json),
    "--device", "cuda",
    "--num-simulations", "160",
    "--max-phase1-steps", "80",
    "--max-phase2-steps", "96",
    "--suite", "canonical",
    "--fem-backend", "fast_amg",
    "--p2-stepped-batch",
    "--v45-mcts",
]
cmd_ood = [
    sys.executable, "scripts/evaluate_inference_scenarios.py",
    "--checkpoint", str(init_ckpt),
    "--prefix", "v45_zs_ood",
    "--checkpoint-version", "v44-gen5-v45-zeroshot-ood",
    "--db-path", str(zs_ood_db),
    "--json-out", str(zs_ood_json),
    "--device", "cuda",
    "--num-simulations", "160",
    "--max-phase1-steps", "80",
    "--max-phase2-steps", "96",
    "--suite", "ood",
    "--fem-backend", "fast_amg",
    "--p2-stepped-batch",
    "--v45-mcts",
]

if n_gpus >= 2:
    env0 = os.environ.copy(); env0["CUDA_VISIBLE_DEVICES"] = "0"
    env1 = os.environ.copy(); env1["CUDA_VISIBLE_DEVICES"] = "1"
    p0 = subprocess.Popen(cmd_ext, env=env0)
    p1 = subprocess.Popen(cmd_ood, env=env1)
    rc0, rc1 = p0.wait(), p1.wait()
    assert rc0 == 0 and rc1 == 0, f"Zero-shot gate failed: rc_ext={rc0}, rc_ood={rc1}"
else:
    subprocess.run(cmd_ext, check=True)
    subprocess.run(cmd_ood, check=True)

def _zs_line(tag, path):
    d = json.loads(path.read_text(encoding="utf-8"))
    eps = d["episodes"]
    sc = sum(e["final_score"] for e in eps) / len(eps)
    comp = sum(e["final_compliance"] for e in eps if e.get("final_compliance") is not None) / max(1, sum(1 for e in eps if e.get("final_compliance") is not None))
    vol = sum(e["final_volume"] for e in eps) / len(eps) * 100.0
    hol = sum(e["geometry"]["hollow_ratio_xy"] for e in eps) / len(eps) * 100.0
    iy = sum(e["geometry"]["inertia_y_norm"] for e in eps) / len(eps)
    stops = sum(1 for e in eps if e.get("end_reason") == "MCTS_STOP")
    conn = sum(1 for e in eps if e.get("connected_final"))
    p2 = sum(e["phase2_steps_run"] for e in eps) / len(eps)
    print(f"[ZERO-SHOT {tag}] Score={sc:+.4f} | C={comp:.1f}J | V={vol:.2f}% | Hollow={hol:.1f}% | Iy={iy:.4f} | Conn={conn}/{len(eps)} | STOP={stops}/{len(eps)} | P2_avg={p2:.1f}")

print(f"Zero-Shot Gate finished in {(time.time() - zs_t0)/60:.1f} min")
_zs_line("S1-S6 Ext", zs_ext_json)
_zs_line("OOD G1-G4", zs_ood_json)
"""

    cell5 = """elapsed_h = (time.time() - SESSION_T0) / 3600.0
# Weekly free quota remaining at launch is ~9.63h -> cap total wall-clock safely at 8.5h
rem_wall_h = max(0.50, min(8.2, round(8.5 - elapsed_h, 2)))
print("=" * 72)
print(f"STAGE B: v4.5 SELF-PLAY Gen 6 -> Gen 7 | wall budget={rem_wall_h:.2f}h (elapsed={elapsed_h:.2f}h)")
print("=" * 72)

cmd = [
    sys.executable,
    "scripts/run_selfplay_pipeline.py",
    "--mode", "full",
    "--init-checkpoint", str(init_ckpt),
    "--warmup-db", str(LOCAL_DB_PATH),
    "--prior-selfplay-dbs", ",".join(prior_sp_dbs),
    "--prior-history", str(prior_hist_path),
    "--work-dir", str(WORK_DIR),
    "--start-gen", "6",
    "--end-gen", "7",
    "--episodes-per-gen", "32",
    "--train-epochs", "5",
    "--batch-size", "32",
    "--lr", "5e-5",
    "--selfplay-fraction", "0.60",
    "--lambda-op", "0.20",
    "--sed-input-prob", "0.50",
    "--probe-prob", "0.50",
    "--num-simulations", "160",
    "--max-phase1-steps", "100",
    "--max-phase2-steps", "84",
    "--eval-p2-steps", "96",
    "--fem-backend", "fast_amg",
    "--v45-mcts",
    "--reuse-existing-gen-db",
    "--export-dir", "/kaggle/working",
    "--export-prefix", "v45_full_",
    "--max-wall-hours", str(rem_wall_h),
]
if split_path is not None:
    cmd.extend(["--split-json", str(split_path)])

print("Running Stage 6 v4.5 Pipeline:", " ".join(cmd))
subprocess.run(cmd, check=True)
"""

    cell6 = """OUT_ROOT = Path("/kaggle/working")
hist_file = WORK_DIR / "selfplay_evolution_history.json"

print("=" * 72)
print("FINAL STAGE 6 v4.5 SUMMARY (Gen 1->7 vs SIMP +0.5092 | BESO 3D +0.6235)")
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
            f"Gen {g} ({float(entry.get('cumulative_gpu_hours') or 0.0):.2f} GPU-h, prom={prom}{'' if not rb else f' rb={rb}'}) | "
            f"30x8={float(c30.get('mean_score') or 0.0):+.3f} Ext={float(ext.get('mean_score') or 0.0):+.3f} OOD={float(ood.get('mean_score') or 0.0):+.3f} | "
            f"C_ext={float(ext.get('mean_compliance') or 0.0):.1f}J V_ext={float(ext.get('mean_volume') or 0.0)*100:.2f}% "
            f"Iy_ext={float(ext.get('mean_inertia_y') or 0.0):.4f} hol_ext={float(ext.get('mean_hollow_xy') or 0.0)*100:.1f}% | "
            f"conn={float(gs.get('conn_rate') or 0.0)*100:.1f}% REM%={float(gs.get('p2_rem_fraction') or 0.0)*100:.1f}% "
            f"stop%={float(gs.get('stop_fraction') or 0.0)*100:.1f}%"
        )
    shutil.copy2(hist_file, OUT_ROOT / "selfplay_v45_full_evolution_history.json")

for pt in sorted(OUT_ROOT.glob("v45_full_*.pt")):
    print(f"Exported ckpt: {pt} ({pt.stat().st_size / 1e6:.2f} MB)")
for dbp in sorted(OUT_ROOT.glob("selfplay_gen*.db")):
    print(f"Exported DB  : {dbp} ({dbp.stat().st_size / 1e6:.2f} MB)")
print("Stage 6 v4.5 pipeline finished cleanly.")
"""

    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": (
                    "# AlphaBuilder v4.5 (Gen 5 Zero-Shot Gate + Gen 6 → Gen 7) — Fair STOP + Pure SED Hollowing (`2 x Tesla T4`)\n\n"
                    "Continuação cirúrgica da campanha **`v4.4`** (Gen 5 promovida: `OOD = +0.4293`, `G1 = +0.5326 > BESO`, `Combo = +0.4647`), preservando 100% das regras fixas de produção (apoios → cargas, `ADD+REM` sempre livres, remoção interna desbloqueada, zero `SWAP`, zero warm-start):\n"
                    "1. **Estágio A — Portão Zero-Shot (`gen5.pt` congelado + `--v45-mcts`):** mede o ganho isolado de `stop_prior_cap=0.12`, portão físico unificado de `MCTS_STOP`, candidato simétrico `inner_bias` para `REM`, `sed_guided_candidates=True` (puro `ADD`/`REM`) e reforço de `REM` em sobrepeso.\n"
                    "2. **Estágio B — Retreinamento contínuo `Gen 6 → Gen 7`:** `32 eps/gen`, `max_phase2_steps=84`, `probe_prob=0.50`, sondas `select_v45_pure_probe_mode` e guarda de parede `8.5h` dentro da cota semanal livre (`9.63h`)."
                ),
            },
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell1},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell2},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell3},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell4},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell5},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell6},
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
    stage_nb_path = STAGE_DIR / "alphabuilder-v4-5-stage-6-gen6-7.ipynb"
    stage_nb_path.write_text(nb_text, encoding="utf-8")

    meta_path = STAGE_DIR / "kernel-metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "id": "gustavomello9600/alphabuilder-v4-5-stage-6-gen6-7",
                "title": "alphabuilder-v4-5-stage-6-gen6-7",
                "code_file": "alphabuilder-v4-5-stage-6-gen6-7.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "dataset_sources": [
                    "gustavomello9600/alphabuilder-v3-3-warmup-4k",
                    "gustavomello9600/alphabuilder-v4-4-part2-resume",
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

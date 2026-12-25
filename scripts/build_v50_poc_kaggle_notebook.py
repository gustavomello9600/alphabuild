#!/usr/bin/env python3
"""Build AlphaBuilder Stage 6 v5.0 Option A (Training-Only) Proof-of-Concept Kaggle notebook.

Validates strictly training-side upgrades (BESO-filtered counterfactual root tournament,
85/15 clean posterior replacement, high-resolution Huber beta=0.02, and counterfactual
pairwise delta-value loss) while keeping inference 100% identical to v4.5 (`--v45-mcts`,
1 FEM/step, zero inference changes).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKED_NB_PATH = REPO_ROOT / "notebooks" / "alphabuilder-v5-0-trainonly-poc.ipynb"
STAGE_DIR = REPO_ROOT / "data" / "kaggle_stage" / "kernel_stage6_v50_poc"


def build() -> Tuple[Path, Path, Path]:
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
print("AlphaBuilder v5.0 Option A (Training-Only) Proof of Concept")
print("Inference remains 100% unchanged v4.5 (1 FEM/step, zero MCTS changes)")
print("=" * 72)
n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPUs: {n_gpus}")
assert n_gpus > 0, "Nenhuma GPU CUDA detectada! Selecione GPU T4 x2 + Internet."
for idx in range(n_gpus):
    props = torch.cuda.get_device_properties(idx)
    print(f"  GPU {idx}: {torch.cuda.get_device_name(idx)} ({props.total_memory / 1024**3:.1f} GB)")
"""

    cell2 = """BRANCH = "feat/stage6-v44-gate-a"
REPO_URL = "https://github.com/gustavomello9600/alphabuild.git"
REPO_DIR = Path("/tmp/alphabuild_v50_poc")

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
print("Running Fail-Fast E2E Unit Tests (v4.1..v4.5 + v5.0 Train-Only PyTorch E2E)")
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
        "tests/unit/test_stage6_v50_trainonly.py",
        "-v",
    ],
    check=True,
)
"""

    cell3 = """import json
import shutil

search_roots = [Path("/kaggle/input"), Path("/kaggle/working")]
OUT_DIR = Path("/kaggle/working")
WORK_DIR = OUT_DIR / "stage6_v50_poc_work"
SHARD_DIR = WORK_DIR / "shards"
TRAIN_DIR = WORK_DIR / "train_poc"
SHARD_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_DIR.mkdir(parents=True, exist_ok=True)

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

init_cands = _find_all(["v45_full_phys_uvit_selfplay_gen6.pt", "phys_uvit_selfplay_gen6.pt"])
assert init_cands, "v45_full_phys_uvit_selfplay_gen6.pt nao encontrado! Anexe kernel source 'gustavomello9600/alphabuilder-v4-5-stage-6-gen6-7'."
init_ckpt = init_cands[0]

from alphabuilder.src.neural.inference import AlphaBuilderInference
_m = AlphaBuilderInference(init_ckpt, device="cpu")
print(f"Init Checkpoint: {init_ckpt} | arch={_m.architecture} | ep={_m.epoch}")
assert _m.architecture == "phys_uvit"
del _m

print(f"Warmup DB : {LOCAL_DB_PATH}")
print(f"Split JSON: {split_path}")
"""

    cell4 = """import sqlite3
import numpy as np
from alphabuilder.src.logic.selfplay import merge_selfplay_dbs
from alphabuilder.src.logic.storage import deserialize_array, deserialize_sparse
from alphabuilder.src.neural.selfplay_dataset import CounterfactualPairDataset

print("=" * 72)
print("GATE 1: Training-Only BESO-Filtered Counterfactual Tournament Collection")
print("  24 stratified episodes (T0:35% T1:25% T2:25% T3:15%), P2<=96, 96 sims")
print("=" * 72)
g1_t0 = time.time()

TOTAL_EPS = 24
N_WORKERS = max(1, n_gpus)
TIER_WEIGHTS = "0.3500,0.2500,0.2500,0.1500"
shard_dbs = []
shard_stats = []
procs = []
per_w = TOTAL_EPS // N_WORKERS
rem = TOTAL_EPS % N_WORKERS

for r in range(N_WORKERS):
    cnt = per_w + (1 if r < rem else 0)
    if cnt == 0:
        continue
    sdb = SHARD_DIR / f"shard_{r}.db"
    sst = SHARD_DIR / f"stats_{r}.json"
    shard_dbs.append(sdb)
    shard_stats.append(sst)
    env = os.environ.copy()
    if n_gpus > 0:
        env["CUDA_VISIBLE_DEVICES"] = str(r)
    cmd = [
        sys.executable,
        "scripts/run_selfplay_pipeline.py",
        "--_worker-shard",
        "--shard-db", str(sdb),
        "--shard-stats", str(sst),
        "--checkpoint", str(init_ckpt),
        "--generation", "8",
        "--episodes", str(cnt),
        "--tier-weights", TIER_WEIGHTS,
        "--num-simulations", "96",
        "--max-phase1-steps", "100",
        "--max-phase2-steps", "96",
        "--probe-prob", "1.0",
        "--fem-backend", "fast_amg",
        "--device", "cuda" if n_gpus > 0 else "cpu",
        "--v45-mcts",
        "--v50-train-tournament",
        "--seed", str(5000 + r),
    ]
    procs.append(subprocess.Popen(cmd, env=env))

for p in procs:
    rc = p.wait()
    assert rc == 0, f"Worker shard failed with code {rc}"

POC_SP_DB = OUT_DIR / "selfplay_v50_poc.db"
if POC_SP_DB.exists():
    POC_SP_DB.unlink()
n_g, n_s, n_p = merge_selfplay_dbs(shard_dbs, POC_SP_DB)
ep_stats = []
for sst in shard_stats:
    if sst.exists():
        ep_stats.extend(json.loads(sst.read_text(encoding="utf-8")))

# Forensic audit of Gate 1 collection
conn = sqlite3.connect(f"file:{POC_SP_DB}?mode=ro", uri=True)
probe_breakdown = {}
for ptype, n_tot, n_bet, avg_dr, avg_vc, avg_vp in conn.execute('''
    SELECT p.probe_type, COUNT(*),
           SUM(CASE WHEN p.fem_reward > s.fem_reward THEN 1 ELSE 0 END),
           AVG(p.fem_reward - s.fem_reward),
           AVG(s.volume_fraction), AVG(p.volume_fraction)
    FROM fem_probes p
    JOIN game_steps s ON p.game_id = s.game_id AND p.step = s.step
    WHERE p.is_connected = 1 AND s.is_connected = 1 AND p.fem_reward > -0.99 AND s.fem_reward > -0.99
    GROUP BY p.probe_type
''').fetchall():
    probe_breakdown[str(ptype)] = {
        "n": int(n_tot),
        "n_better_than_cur": int(n_bet or 0),
        "win_rate_pct": round(100.0 * float(n_bet or 0) / max(1, int(n_tot)), 1),
        "avg_dR": round(float(avg_dr or 0.0), 5),
        "avg_V_cur_pct": round(100.0 * float(avg_vc or 0.0), 2),
        "avg_V_probe_pct": round(100.0 * float(avg_vp or 0.0), 2),
    }

# Measure visit REM share on overweight states (V >= 13%) to confirm 85/15 clean posterior replacement
rem_shares_hiV = []
for va_b, vr_b in conn.execute('''
    SELECT mcts_visit_add_blob, mcts_visit_remove_blob
    FROM game_steps
    WHERE phase = 'REFINEMENT' AND is_connected = 1 AND volume_fraction >= 0.13
''').fetchall():
    sa = float(deserialize_sparse(va_b)[1].sum()) if va_b else 0.0
    sr = float(deserialize_sparse(vr_b)[1].sum()) if vr_b else 0.0
    if sa + sr > 0.0:
        rem_shares_hiV.append(sr / (sa + sr))

# Measure final hollow ratio of connected training episodes
hollows_tr = []
for (d_b,) in conn.execute('''
    SELECT s.density_blob
    FROM game_steps s
    JOIN (SELECT game_id, MAX(step) AS ms FROM game_steps GROUP BY game_id) m
      ON s.game_id = m.game_id AND s.step = m.ms
    WHERE s.is_connected = 1
''').fetchall():
    d = deserialize_array(d_b) > 0.5
    xy = d.any(axis=2)
    hx = []
    for ix in range(xy.shape[0]):
        ys = np.where(xy[ix])[0]
        if len(ys) >= 3:
            span = int(ys[-1] - ys[0] + 1)
            hx.append((span - int(xy[ix, ys[0]:ys[-1]+1].sum())) / span)
    if hx:
        hollows_tr.append(float(np.mean(hx)))
conn.close()

pair_ds_all = CounterfactualPairDataset([POC_SP_DB], augment=False)
n_pairs_all = len(pair_ds_all)
n_sib_all = int(pair_ds_all._is_sibling_pair.sum()) if n_pairs_all > 0 else 0
del pair_ds_all

conn_eps = [s for s in ep_stats if s.get("connected_final")]
g1_summary = {
    "elapsed_min": round((time.time() - g1_t0) / 60.0, 2),
    "games": int(n_g),
    "steps": int(n_s),
    "fem_probes": int(n_p),
    "connected_rate": round(len(conn_eps) / max(1, len(ep_stats)), 4),
    "mean_score_connected": round(float(np.mean([s["final_score"] for s in conn_eps])), 4) if conn_eps else None,
    "mean_volume_connected_pct": round(100.0 * float(np.mean([s["final_volume"] for s in conn_eps])), 2) if conn_eps else None,
    "mean_hollow_connected_pct": round(100.0 * float(np.mean(hollows_tr)), 2) if hollows_tr else None,
    "p2_rem_action_share_pct": round(
        100.0 * sum(s.get("p2_rem_actions", 0) for s in ep_stats)
        / max(1, sum(s.get("p2_add_actions", 0) + s.get("p2_rem_actions", 0) for s in ep_stats)),
        2,
    ),
    "visit_rem_share_Vge13_pct": round(100.0 * float(np.mean(rem_shares_hiV)), 2) if rem_shares_hiV else None,
    "probes_adopted": int(sum(s.get("probes_adopted", 0) for s in ep_stats)),
    "probes_run": int(sum(s.get("probes_run", 0) for s in ep_stats)),
    "counterfactual_pairs_total": int(n_pairs_all),
    "counterfactual_pairs_siblings": int(n_sib_all),
    "probe_breakdown": probe_breakdown,
}
(OUT_DIR / "gate1_collection_audit.json").write_text(json.dumps(g1_summary, indent=2), encoding="utf-8")
print(json.dumps(g1_summary, indent=2))
"""

    cell5 = """print("=" * 72)
print("GATE 2: Training-Only Fine-Tuning (High-Res Huber beta=0.02 + Pairwise Loss)")
print("  6 epochs DDP | init=gen6.pt | selfplay=selfplay_v50_poc.db | warmup=35%")
print("=" * 72)
g2_t0 = time.time()

if n_gpus > 1:
    train_cmd = ["torchrun", "--standalone", f"--nproc_per_node={n_gpus}", "scripts/train_selfplay_step.py"]
else:
    train_cmd = [sys.executable, "scripts/train_selfplay_step.py"]

train_cmd.extend([
    "--init-checkpoint", str(init_ckpt),
    "--selfplay-dbs", str(POC_SP_DB),
    "--warmup-db", str(LOCAL_DB_PATH),
    "--out-dir", str(TRAIN_DIR),
    "--epochs", "6",
    "--batch-size", "32",
    "--lr", "4e-5",
    "--selfplay-fraction", "0.65",
    "--min-epoch-samples", "10000",
    "--lambda-policy", "1.0",
    "--lambda-value", "4.0",
    "--lambda-log-c", "0.80",
    "--lambda-op", "0.40",
    "--huber-beta", "0.02",
    "--lambda-pair", "3.0",
    "--pair-batch-size", "16",
    "--sed-input-prob", "0.50",
    "--allow-p1-remove",
    "--seed", "5042",
])
if split_path is not None:
    train_cmd.extend(["--split-json", str(split_path)])

print("Running:", " ".join(train_cmd))
subprocess.run(train_cmd, check=True)

POC_BEST_CKPT = OUT_DIR / "v50_poc_best.pt"
POC_LAST_CKPT = OUT_DIR / "v50_poc_last.pt"
shutil.copy2(TRAIN_DIR / "best_model.pt", POC_BEST_CKPT)
shutil.copy2(TRAIN_DIR / "last_model.pt", POC_LAST_CKPT)
shutil.copy2(TRAIN_DIR / "train_metrics.json", OUT_DIR / "v50_poc_train_metrics.json")

train_hist = json.loads((TRAIN_DIR / "train_metrics.json").read_text(encoding="utf-8"))
print(f"Gate 2 finished in {(time.time() - g2_t0)/60:.1f} min")
if train_hist and train_hist[0].get("baseline_val_pair"):
    bp = train_hist[0]["baseline_val_pair"]
    print(f"  Baseline Ep 0 ValPair: Acc={bp['pair_rank_acc']*100:.1f}% | Sib={bp['pair_sibling_rank_acc']*100:.1f}% | dMAE={bp['pair_delta_mae']:.4f}")
for rec in train_hist:
    vp = rec.get("val_pair") or {}
    vsp = rec.get("val_selfplay") or {}
    vwu = rec.get("val_warmup") or {}
    print(
        f"  Ep {rec['epoch']}: Comb={rec['combined_val_loss']:.4f} | "
        f"ValSP_MAE={vsp.get('value_mae', 0.0):.4f} | Dice={vwu.get('blueprint_dice', 0.0):.4f} | "
        f"ValPair_Acc={vp.get('pair_rank_acc', 0.0)*100:.1f}% (Sib={vp.get('pair_sibling_rank_acc', 0.0)*100:.1f}%, dMAE={vp.get('pair_delta_mae', 0.0):.4f})"
    )
"""

    cell6 = """print("=" * 72)
print("GATE 3: 100% UNCHANGED v4.5 PURE INFERENCE EVALUATION (S1-S6 Ext + OOD G1-G4)")
print("  Exact same evaluate_inference_scenarios.py --v45-mcts (1 FEM/step, zero changes)")
print("=" * 72)
g3_t0 = time.time()

eval_ext_json = OUT_DIR / "eval_v50_poc_extended.json"
eval_ood_json = OUT_DIR / "eval_v50_poc_ood.json"
eval_ext_db = OUT_DIR / "eval_v50_poc_ext.db"
eval_ood_db = OUT_DIR / "eval_v50_poc_ood.db"

cmd_ext = [
    sys.executable, "scripts/evaluate_inference_scenarios.py",
    "--checkpoint", str(POC_BEST_CKPT),
    "--prefix", "v50_poc_ext",
    "--checkpoint-version", "v50-poc-trainonly-ext",
    "--db-path", str(eval_ext_db),
    "--json-out", str(eval_ext_json),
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
    "--checkpoint", str(POC_BEST_CKPT),
    "--prefix", "v50_poc_ood",
    "--checkpoint-version", "v50-poc-trainonly-ood",
    "--db-path", str(eval_ood_db),
    "--json-out", str(eval_ood_json),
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
    assert rc0 == 0 and rc1 == 0, f"Gate 3 eval failed: rc_ext={rc0}, rc_ood={rc1}"
else:
    subprocess.run(cmd_ext, check=True)
    subprocess.run(cmd_ood, check=True)

def _summ(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    eps = d["episodes"]
    n = len(eps)
    adds = sum(int(e["mcts_diagnostics"]["p2_add_actions_total"]) for e in eps)
    rems = sum(int(e["mcts_diagnostics"]["p2_rem_actions_total"]) for e in eps)
    maes = [float(e["value_calibration_p2"]["mae"]) for e in eps if e.get("value_calibration_p2", {}).get("mae") is not None]
    return {
        "n": n,
        "conn": sum(1 for e in eps if e.get("connected_final")),
        "stop": sum(1 for e in eps if e.get("end_reason") == "MCTS_STOP"),
        "score": round(sum(float(e["final_score"]) for e in eps) / n, 4),
        "compliance": round(sum(float(e["final_compliance"]) for e in eps if e.get("final_compliance") is not None) / max(1, sum(1 for e in eps if e.get("final_compliance") is not None)), 1),
        "volume_pct": round(100.0 * sum(float(e["final_volume"]) for e in eps) / n, 2),
        "hollow_pct": round(100.0 * sum(float(e["geometry"]["hollow_ratio_xy"]) for e in eps) / n, 2),
        "inertia_y": round(sum(float(e["geometry"]["inertia_y_norm"]) for e in eps) / n, 4),
        "rem_pct": round(100.0 * rems / max(1, adds + rems), 2),
        "value_mae": round(sum(maes) / max(1, len(maes)), 4) if maes else None,
        "per_scenario": {
            e["scenario_id"]: {
                "score": round(float(e["final_score"]), 4),
                "C": round(float(e["final_compliance"]), 1) if e.get("final_compliance") is not None else None,
                "V_pct": round(100.0 * float(e["final_volume"]), 2),
                "hollow_pct": round(100.0 * float(e["geometry"]["hollow_ratio_xy"]), 1),
                "end": e.get("end_reason"),
            }
            for e in eps
        },
    }

ext_s = _summ(eval_ext_json)
ood_s = _summ(eval_ood_json)
combo = round(0.5 * ext_s["score"] + 0.5 * ood_s["score"], 4)
poc_summary = {
    "total_wall_min": round((time.time() - SESSION_T0) / 60.0, 2),
    "gate3_eval_min": round((time.time() - g3_t0) / 60.0, 2),
    "baseline_v45_gen6": {"ext_score": 0.4950, "ext_C": 370.9, "ext_V_pct": 15.57, "ext_hollow_pct": 4.24, "ext_rem_pct": 12.8, "ood_score": 0.4496, "combo": 0.4723},
    "v50_poc_trainonly_pure_v45_inference": {"ext": ext_s, "ood": ood_s, "combo": combo},
}
(OUT_DIR / "v50_poc_summary.json").write_text(json.dumps(poc_summary, indent=2), encoding="utf-8")

print("=" * 72)
print(f"FINAL OPTION A PoC VERDICT ({poc_summary['total_wall_min']:.1f} min total)")
print("=" * 72)
print(f"Baseline v4.5 Gen 6  | S1-S6: +0.4950 (370.9J, V=15.57%, Hollow=4.2%, REM=12.8%) | OOD: +0.4496 | Combo: +0.4723")
print(
    f"v5.0-TrainOnly PoC   | S1-S6: {ext_s['score']:+.4f} ({ext_s['compliance']:.1f}J, V={ext_s['volume_pct']:.2f}%, "
    f"Hollow={ext_s['hollow_pct']:.1f}%, REM={ext_s['rem_pct']:.1f}%, MAE={ext_s['value_mae']}, Conn={ext_s['conn']}/6) | "
    f"OOD: {ood_s['score']:+.4f} ({ood_s['compliance']:.1f}J, Conn={ood_s['conn']}/4) | Combo: {combo:+.4f}"
)
print("Per-scenario S1-S6:", json.dumps(ext_s["per_scenario"], indent=2))
print("Per-scenario OOD  :", json.dumps(ood_s["per_scenario"], indent=2))
"""

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# AlphaBuilder v5.0 Option A — Proof of Concept (Training-Only Upgrades)\n",
                "\n",
                "**Regra absoluta desta PoC:** **zero alterações na inferência** (`evaluate_inference_scenarios.py --v45-mcts`, `1` FEM/passo, regras fixas intactas).\n",
                "\n",
                "- **Gate 1:** Coleta de `24` episódios estratificados (`T0–T3`) com **Torneio Contrafactual Filtrado por BESO 3D** (`--v50-train-tournament`, `K_rem <= 12..20` seguro contra cisalhamento de alma + substituição limpa `85/15` da política posterior).\n",
                "- **Gate 2:** Retreino `6` épocas em `2 x T4` DDP a partir de `gen6.pt` com **Huber alta resolução (`beta=0.02`) + Perda Pairwise Contrafactual (`lambda_pair=3.0`) + reforço `op_head`**, medindo acurácia de ranking `Ep 0 vs Ep 6` em pares irmãos *held-out*.\n",
                "- **Gate 3:** Avaliação **100% idêntica à `v4.5`** (`S1–S6 Ext` + `OOD G1–G4`, `P2=96`, `160` sims, zero torneio).\n",
            ],
        },
        *[{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in src.splitlines()]} for src in (cell1, cell2, cell3, cell4, cell5, cell6)],
    ]

    nb = {
        "cells": cells,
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

    TRACKED_NB_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    staged_nb = STAGE_DIR / "alphabuilder-v5-0-trainonly-poc.ipynb"
    staged_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    meta = {
        "id": "gustavomello9600/alphabuilder-v5-0-trainonly-poc",
        "title": "alphabuilder-v5-0-trainonly-poc",
        "code_file": "alphabuilder-v5-0-trainonly-poc.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": ["gustavomello9600/alphabuilder-v3-3-warmup-4k"],
        "competition_sources": [],
        "kernel_sources": ["gustavomello9600/alphabuilder-v4-5-stage-6-gen6-7"],
        "model_sources": [],
    }
    meta_path = STAGE_DIR / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return TRACKED_NB_PATH, staged_nb, meta_path


if __name__ == "__main__":
    p1, p2, p3 = build()
    print(f"Built PoC notebook:\n  tracked : {p1}\n  staged  : {p2}\n  metadata: {p3}")

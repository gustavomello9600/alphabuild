#!/usr/bin/env python3
"""Build AlphaBuilder Stage 6 v5.2 Option 2 PoC notebook:
100% BESO-Free Cured Neural Blueprint Self-Bootstrap (Option A — ZERO inference changes).

Lineage: 100% BESO-free from Warmup -> Gen 1-7 -> v5.0 PoC -> v5.2 Option 2.
- Gate 0: Cure `blueprint_head` on `FULL_DOMAIN` warmup (excluding solid BEZIER tubes) +
          elite connected `X*` from BESO-free self-play DBs (`gen4..7` + `v50_poc`) with
          DDP-lockstep step-0 empty-domain auxiliary supervision (`bp_empty_aux`).
          Verify before vs. after step-0 neural blueprint quality (`bp_valid`, `V%`, `Hol%`, `Iy`).
- Gate 1: Collect 20 stratified `T0-T3` episodes using ONLY the cured neural `blueprint_head`
          (`--v51-bp-p1-guide --v51-bp-source neural`, 20 ms/ep, ZERO BESO, ZERO FEM in P1)
          + `--v50-train-tournament` in P2.
- Gate 2: Closed-loop bootstrap retraining (6 epochs DDP) updating Policy, Value, AND
          `blueprint_head` on the new elite trajectories + `FULL_DOMAIN` warmup anchor.
- Gate 3: 100% unchanged Option A pure inference evaluation (`evaluate_inference_scenarios.py --v45-mcts`)
          on `S1-S6 Extended` and `G1-G4 OOD` (ZERO blueprint at inference).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKED_NB_PATH = REPO_ROOT / "notebooks" / "alphabuilder-v5-2-neural-bp-bootstrap.ipynb"
STAGE_DIR = REPO_ROOT / "data" / "kaggle_stage" / "kernel_stage6_v52_neural_bp_poc"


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
print("AlphaBuilder v5.2 Option 2 PoC: 100% BESO-Free Neural Blueprint Bootstrap")
print("Inference remains 100% unchanged v4.5 (1 FEM/step, ZERO inference changes)")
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
REPO_DIR = Path("/tmp/alphabuild_v52_poc")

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
print("Running Fail-Fast E2E Unit Tests (v4.1..v5.2, including PyTorch tests)")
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
        "tests/unit/test_stage6_v51_bp_growth.py",
        "tests/unit/test_stage6_v52_neural_bp_bootstrap.py",
        "-v",
    ],
    check=True,
)
"""

    cell3 = """import json
import shutil
import numpy as np

search_roots = [Path("/kaggle/input"), Path("/kaggle/working")]
OUT_DIR = Path("/kaggle/working")
WORK_DIR = OUT_DIR / "stage6_v52_neural_bp_work"
CURE_DIR = WORK_DIR / "gate0_cure"
SHARD_DIR = WORK_DIR / "gate1_shards"
BOOT_DIR = WORK_DIR / "gate2_boot"
for d in (CURE_DIR, SHARD_DIR, BOOT_DIR):
    d.mkdir(parents=True, exist_ok=True)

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
assert dbs, "warmup_v3_3_kaggle.db nao encontrado!"
LOCAL_DB_PATH = Path("/tmp/warmup_v3_3_kaggle.db")
_copy_if_needed(dbs[0], LOCAL_DB_PATH)
split_path = splits[0] if splits else None

# Strictly 100% BESO-free init checkpoint (v50_poc_best.pt)
init_cands = _find_all(["v50_poc_best.pt"])
assert init_cands, "v50_poc_best.pt nao encontrado! Anexe 'gustavomello9600/alphabuilder-v5-0-trainonly-poc'."
init_ckpt = init_cands[0]
print(f"BESO-Free Init Checkpoint: {init_ckpt}")

# Gather ALL 100% BESO-free historical self-play DBs for Gate 0 blueprint curation
sp_hist_patterns = [
    "selfplay_v50_poc.db",
    "selfplay_gen7.db",
    "selfplay_gen6.db",
    "selfplay_gen5.db",
    "selfplay_gen4.db",
]
hist_sp_dbs = []
seen_names = set()
for pat in sp_hist_patterns:
    found = _find_all([pat])
    if found and pat not in seen_names:
        seen_names.add(pat)
        dst = Path("/tmp") / pat
        _copy_if_needed(found[0], dst)
        hist_sp_dbs.append(dst)
assert hist_sp_dbs, "Nenhum DB de self-play historico encontrado para Gate 0!"
print(f"BESO-Free Self-Play DBs for Gate 0 Curation ({len(hist_sp_dbs)}): {[p.name for p in hist_sp_dbs]}")

# Diagnostic helper: inspect step-0 neural blueprint quality (ZERO FEM, pure BFS) on S1-S6 + G1-G4
from alphabuilder.src.logic.mcts.engine import build_state_tensor
from alphabuilder.src.logic.selfplay.p2_control import compute_blueprint_growth_fields
from alphabuilder.src.logic.selfplay.runner import create_empty_state
from alphabuilder.src.logic.selfplay.scenarios_stage6 import build_ood_benchmark_scenarios
from alphabuilder.src.neural.inference import AlphaBuilderInference
from scripts.evaluate_inference_scenarios import RESOLUTION, SCENARIOS

def _geom_metrics(d_bool):
    xy = d_bool.any(axis=2)
    hx = []
    for ix in range(xy.shape[0]):
        ys = np.where(xy[ix])[0]
        if len(ys) >= 3:
            span = int(ys[-1] - ys[0] + 1)
            hx.append((span - int(xy[ix, ys[0]:ys[-1]+1].sum())) / span)
    hollow = float(np.mean(hx)) if hx else 0.0
    coords = np.argwhere(d_bool)
    if coords.size > 0:
        ny = d_bool.shape[1]
        y_norm = (coords[:, 1] - (ny - 1) * 0.5) / max(1.0, (ny - 1) * 0.5)
        iy = float(np.mean(y_norm ** 2))
    else:
        iy = 0.0
    return hollow, iy

def _diagnose_neural_bp_step0(ckpt_path, label):
    wrapper = AlphaBuilderInference(str(ckpt_path), device="cuda")
    rows = []
    for suite_name, sc_list in (("S1-S6", list(SCENARIOS)), ("OOD", build_ood_benchmark_scenarios())):
        for sc in sc_list:
            res = tuple(sc.get("resolution", RESOLUTION))
            st = create_empty_state(
                res,
                sc["load_config"],
                bc_type=sc["bc_type"],
                bc_masks=sc.get("bc_masks"),
                forces=sc.get("forces"),
                domain_mask=sc.get("domain_mask"),
            )
            st0 = build_state_tensor(
                st.density,
                (st.bc_masks[0], st.bc_masks[1], st.bc_masks[2]),
                (st.forces[0], st.forces[1], st.forces[2]),
            )
            _, _, _, bp_prob = wrapper.predict_with_blueprint(st0, domain_mask=st.domain_mask)
            bc_t = (st.bc_masks[0], st.bc_masks[1], st.bc_masks[2])
            f_t = (st.forces[0], st.forces[1], st.forces[2])
            valid, tgt, core, stats = compute_blueprint_growth_fields(
                bp_prob, bc_t, f_t, sc["load_config"], domain_mask=st.domain_mask,
                adaptive_lean=True, target_max_vol=0.22,
            )
            if valid and tgt is not None:
                m_bin = tgt > 0.0
            else:
                m_bin = bp_prob >= 0.40
            hol, iy = _geom_metrics(m_bin)
            rows.append({
                "suite": suite_name,
                "scenario_id": sc["id"],
                "bp_valid": bool(valid),
                "bp_thresh": round(float(stats.get("bp_thresh", 0.30)), 2),
                "bp_vol_pct": round(100.0 * float(m_bin.mean()), 2),
                "bp_hollow_pct": round(100.0 * hol, 1),
                "bp_iy": round(iy, 3),
                "bp_core_voxels": int(stats.get("bp_core_voxels", 0)),
            })
    del wrapper
    torch.cuda.empty_cache()
    n_val = sum(1 for r in rows if r["bp_valid"])
    s_rows = [r for r in rows if r["suite"] == "S1-S6"]
    o_rows = [r for r in rows if r["suite"] == "OOD"]
    summary = {
        "label": label,
        "valid_total": f"{n_val}/{len(rows)}",
        "valid_s1_s6": f"{sum(1 for r in s_rows if r['bp_valid'])}/{len(s_rows)}",
        "valid_ood": f"{sum(1 for r in o_rows if r['bp_valid'])}/{len(o_rows)}",
        "mean_vol_pct": round(float(np.mean([r["bp_vol_pct"] for r in rows])), 2),
        "mean_hollow_pct": round(float(np.mean([r["bp_hollow_pct"] for r in rows])), 1),
        "mean_iy": round(float(np.mean([r["bp_iy"] for r in rows])), 3),
        "mean_core_voxels": int(round(float(np.mean([r["bp_core_voxels"] for r in rows])))),
        "scenarios": rows,
    }
    print(f"--- [{label}] Step-0 Neural BP: valid={summary['valid_total']} (S1-S6={summary['valid_s1_s6']}, OOD={summary['valid_ood']}) | V={summary['mean_vol_pct']:.2f}% Hol={summary['mean_hollow_pct']:.1f}% Iy={summary['mean_iy']:.3f} core={summary['mean_core_voxels']} ---")
    for r in rows:
        print(f"  {r['scenario_id']:26s} valid={str(r['bp_valid']):5s} thr={r['bp_thresh']:.2f} V={r['bp_vol_pct']:5.2f}% Hol={r['bp_hollow_pct']:5.1f}% Iy={r['bp_iy']:.3f} core={r['bp_core_voxels']:4d}")
    return summary

print("=" * 72)
print("GATE 0 (PRE-CURATION): Baseline v50_poc_best.pt Step-0 Neural Blueprint")
print("=" * 72)
g0_t0 = time.time()
bp_diag_before = _diagnose_neural_bp_step0(init_ckpt, "BEFORE_v50_poc_best")

print("=" * 72)
print("GATE 0 (CURATION): 5 epochs DDP — FULL_DOMAIN warmup + elite BESO-free SP")
print("  wu_bp=FULL_DOMAIN (0% BEZIER) | sp_bp=top45% | bp0_aux=50% | bp_lr_mult=5x")
print("=" * 72)
if n_gpus > 1:
    cure_cmd = ["torchrun", "--standalone", f"--nproc_per_node={n_gpus}", "scripts/train_selfplay_step.py"]
else:
    cure_cmd = [sys.executable, "scripts/train_selfplay_step.py"]

cure_cmd.extend([
    "--init-checkpoint", str(init_ckpt),
    "--selfplay-dbs", ",".join(str(p) for p in hist_sp_dbs),
    "--warmup-db", str(LOCAL_DB_PATH),
    "--out-dir", str(CURE_DIR),
    "--epochs", "5",
    "--batch-size", "24",
    "--lr", "2.0e-5",
    "--selfplay-fraction", "0.60",
    "--min-epoch-samples", "12000",
    "--lambda-policy", "1.0",
    "--lambda-value", "2.2",
    "--lambda-bp", "0.55",
    "--lambda-log-c", "0.45",
    "--lambda-op", "0.25",
    "--huber-beta", "0.05",
    "--lambda-pair", "1.5",
    "--pair-batch-size", "16",
    "--sed-input-prob", "0.35",
    "--allow-p1-remove",
    "--wu-bp-strategies", "FULL_DOMAIN",
    "--enable-sp-blueprint",
    "--sp-bp-top-quantile", "0.45",
    "--sp-bp-min-reward", "0.30",
    "--sp-bp-max-volume", "0.20",
    "--bp-empty-aux-prob", "0.50",
    "--lambda-bp-empty", "0.65",
    "--bp-head-lr-mult", "5.0",
    "--eval-bp-empty",
    "--seed", "5201",
])
if split_path is not None:
    cure_cmd.extend(["--split-json", str(split_path)])

print("Running Gate 0 curation:", " ".join(cure_cmd))
subprocess.run(cure_cmd, check=True)

CURED_BEST_CKPT = OUT_DIR / "v52_cured_best.pt"
CURED_LAST_CKPT = OUT_DIR / "v52_cured_last.pt"
shutil.copy2(CURE_DIR / "best_model.pt", CURED_BEST_CKPT)
shutil.copy2(CURE_DIR / "last_model.pt", CURED_LAST_CKPT)
shutil.copy2(CURE_DIR / "train_metrics.json", OUT_DIR / "gate0_cure_train_metrics.json")

bp_diag_cured_best = _diagnose_neural_bp_step0(CURED_BEST_CKPT, "AFTER_v52_cured_best")
bp_diag_cured_last = _diagnose_neural_bp_step0(CURED_LAST_CKPT, "AFTER_v52_cured_last")

# Select the stronger cured neural blueprint checkpoint for Gate 1 self-play
def _bp_rank_key(d):
    v_tot = int(d["valid_total"].split("/")[0])
    return (v_tot, d["mean_hollow_pct"] + 100.0 * d["mean_iy"], -abs(d["mean_vol_pct"] - 14.0))

if _bp_rank_key(bp_diag_cured_last) > _bp_rank_key(bp_diag_cured_best):
    CURED_CKPT = CURED_LAST_CKPT
    cured_tag = "v52_cured_last"
else:
    CURED_CKPT = CURED_BEST_CKPT
    cured_tag = "v52_cured_best"

g0_report = {
    "elapsed_min": round((time.time() - g0_t0) / 60.0, 2),
    "selected_cured_ckpt": cured_tag,
    "hist_sp_dbs": [p.name for p in hist_sp_dbs],
    "before": bp_diag_before,
    "after_best": bp_diag_cured_best,
    "after_last": bp_diag_cured_last,
}
(OUT_DIR / "gate0_bp_curation_comparison.json").write_text(json.dumps(g0_report, indent=2), encoding="utf-8")
print(f"Gate 0 COMPLETE in {g0_report['elapsed_min']:.1f} min | Selected for Gate 1: {cured_tag}")
"""

    cell4 = """import sqlite3
from alphabuilder.src.logic.selfplay import merge_selfplay_dbs
from alphabuilder.src.logic.storage import deserialize_array
from alphabuilder.src.neural.selfplay_dataset import CounterfactualPairDataset

print("=" * 72)
print("GATE 1: 100% BESO-Free Cured Neural-BP Phase-1 + Tournament Phase-2 Collection")
print(f"  20 stratified episodes (T0:40% T1:20% T2:25% T3:15%) | ckpt={CURED_CKPT.name} | source=neural")
print("=" * 72)
g1_t0 = time.time()

TOTAL_EPS = 20
N_WORKERS = max(1, n_gpus)
TIER_WEIGHTS = "0.4000,0.2000,0.2500,0.1500"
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
        "--checkpoint", str(CURED_CKPT),
        "--generation", "8",
        "--episodes", str(cnt),
        "--tier-weights", TIER_WEIGHTS,
        "--num-simulations", "96",
        "--max-phase1-steps", "100",
        "--max-phase2-steps", "96",
        "--probe-prob", "0.50",
        "--fem-backend", "fast_amg",
        "--device", "cuda" if n_gpus > 0 else "cpu",
        "--v45-mcts",
        "--v50-train-tournament",
        "--v51-bp-p1-guide",
        "--v51-bp-source", "neural",
        "--seed", str(5200 + r),
    ]
    procs.append(subprocess.Popen(cmd, env=env))

for p in procs:
    rc = p.wait()
    assert rc == 0, f"Worker shard failed with code {rc}"

BOOT_SP_DB = OUT_DIR / "selfplay_v52_neural_bp.db"
if BOOT_SP_DB.exists():
    BOOT_SP_DB.unlink()
n_g, n_s, n_p = merge_selfplay_dbs(shard_dbs, BOOT_SP_DB)
ep_stats = []
for sst in shard_stats:
    if sst.exists():
        ep_stats.extend(json.loads(sst.read_text(encoding="utf-8")))

conn = sqlite3.connect(f"file:{BOOT_SP_DB}?mode=ro", uri=True)
p1_hols, p1_iys, p1_vols = [], [], []
for (d_b, v_f) in conn.execute('''
    SELECT s.density_blob, s.volume_fraction
    FROM game_steps s
    JOIN (SELECT game_id, MIN(step) AS fs FROM game_steps WHERE phase='REFINEMENT' GROUP BY game_id) m
      ON s.game_id = m.game_id AND s.step = m.fs
    WHERE s.is_connected = 1
''').fetchall():
    hol, iy = _geom_metrics(deserialize_array(d_b) > 0.5)
    p1_hols.append(hol); p1_iys.append(iy); p1_vols.append(float(v_f))

fin_hols, fin_iys = [], []
for (d_b,) in conn.execute('''
    SELECT s.density_blob
    FROM game_steps s
    JOIN (SELECT game_id, MAX(step) AS ms FROM game_steps GROUP BY game_id) m
      ON s.game_id = m.game_id AND s.step = m.ms
    WHERE s.is_connected = 1
''').fetchall():
    hol, iy = _geom_metrics(deserialize_array(d_b) > 0.5)
    fin_hols.append(hol); fin_iys.append(iy)
conn.close()

pair_ds_all = CounterfactualPairDataset([BOOT_SP_DB], augment=False)
n_pairs_all = len(pair_ds_all)
n_sib_all = int(pair_ds_all._is_sibling_pair.sum()) if n_pairs_all > 0 else 0
del pair_ds_all

conn_eps = [s for s in ep_stats if s.get("connected_final")]
bp_eps = [s for s in ep_stats if s.get("bp_p1_valid")]
g1_summary = {
    "elapsed_min": round((time.time() - g1_t0) / 60.0, 2),
    "bp_source": "neural",
    "games": int(n_g),
    "steps": int(n_s),
    "fem_probes": int(n_p),
    "bp_p1_valid_games": f"{len(bp_eps)}/{len(ep_stats)}",
    "connected_rate": round(len(conn_eps) / max(1, len(ep_stats)), 4),
    "p1_connect_mean_volume_pct": round(100.0 * float(np.mean(p1_vols)), 2) if p1_vols else None,
    "p1_connect_mean_hollow_pct": round(100.0 * float(np.mean(p1_hols)), 2) if p1_hols else None,
    "p1_connect_mean_iy": round(float(np.mean(p1_iys)), 4) if p1_iys else None,
    "final_mean_score_connected": round(float(np.mean([s["final_score"] for s in conn_eps])), 4) if conn_eps else None,
    "final_mean_volume_connected_pct": round(100.0 * float(np.mean([s["final_volume"] for s in conn_eps])), 2) if conn_eps else None,
    "final_mean_hollow_connected_pct": round(100.0 * float(np.mean(fin_hols)), 2) if fin_hols else None,
    "final_mean_iy_connected": round(float(np.mean(fin_iys)), 4) if fin_iys else None,
    "counterfactual_pairs_total": int(n_pairs_all),
    "counterfactual_pairs_siblings": int(n_sib_all),
    "episodes": [
        {
            "tier": s["tier"], "family": s["family"], "bp_valid": s.get("bp_p1_valid"),
            "conn": s["connected_final"], "p1": s["phase1_steps"], "p2": s["phase2_steps"],
            "V_pct": round(100.0 * s["final_volume"], 2), "C": round(s["final_compliance"], 1) if s.get("final_compliance") else None,
            "score": round(s["final_score"], 4), "sec": s["elapsed_sec"],
        }
        for s in ep_stats
    ],
}
(OUT_DIR / "gate1_v52_neural_bp_audit.json").write_text(json.dumps(g1_summary, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in g1_summary.items() if k != "episodes"}, indent=2))
"""

    cell5 = """print("=" * 72)
print("GATE 2: Closed-Loop Self-Bootstrap Retraining (Policy + Value + Cured BP)")
print("  6 epochs DDP | init=cured | selfplay=selfplay_v52_neural_bp.db (70%) + FULL_DOMAIN warmup (30%)")
print("=" * 72)
g2_t0 = time.time()

if n_gpus > 1:
    train_cmd = ["torchrun", "--standalone", f"--nproc_per_node={n_gpus}", "scripts/train_selfplay_step.py"]
else:
    train_cmd = [sys.executable, "scripts/train_selfplay_step.py"]

train_cmd.extend([
    "--init-checkpoint", str(CURED_CKPT),
    "--selfplay-dbs", str(BOOT_SP_DB),
    "--warmup-db", str(LOCAL_DB_PATH),
    "--out-dir", str(BOOT_DIR),
    "--epochs", "6",
    "--batch-size", "24",
    "--lr", "2.5e-5",
    "--selfplay-fraction", "0.70",
    "--min-epoch-samples", "10000",
    "--lambda-policy", "1.0",
    "--lambda-value", "2.5",
    "--lambda-bp", "0.35",
    "--lambda-log-c", "0.50",
    "--lambda-op", "0.35",
    "--huber-beta", "0.05",
    "--lambda-pair", "2.0",
    "--pair-batch-size", "16",
    "--sed-input-prob", "0.50",
    "--allow-p1-remove",
    "--wu-bp-strategies", "FULL_DOMAIN",
    "--enable-sp-blueprint",
    "--sp-bp-top-quantile", "0.50",
    "--sp-bp-min-reward", "0.25",
    "--sp-bp-max-volume", "0.22",
    "--bp-empty-aux-prob", "0.35",
    "--lambda-bp-empty", "0.50",
    "--eval-bp-empty",
    "--seed", "5242",
])
if split_path is not None:
    train_cmd.extend(["--split-json", str(split_path)])

print("Running Gate 2 bootstrap:", " ".join(train_cmd))
subprocess.run(train_cmd, check=True)

BOOT_BEST_CKPT = OUT_DIR / "v52_boot_best.pt"
BOOT_LAST_CKPT = OUT_DIR / "v52_boot_last.pt"
shutil.copy2(BOOT_DIR / "best_model.pt", BOOT_BEST_CKPT)
shutil.copy2(BOOT_DIR / "last_model.pt", BOOT_LAST_CKPT)
shutil.copy2(BOOT_DIR / "train_metrics.json", OUT_DIR / "v52_boot_train_metrics.json")

bp_diag_boot_best = _diagnose_neural_bp_step0(BOOT_BEST_CKPT, "POST_BOOT_v52_best")
(OUT_DIR / "gate2_post_boot_bp_diagnostic.json").write_text(json.dumps(bp_diag_boot_best, indent=2), encoding="utf-8")

train_hist = json.loads((BOOT_DIR / "train_metrics.json").read_text(encoding="utf-8"))
best_ep = min(train_hist, key=lambda r: r["combined_val_loss"])["epoch"] if train_hist else 1
print(f"Gate 2 finished in {(time.time() - g2_t0)/60:.1f} min | best_ep={best_ep}")
for rec in train_hist:
    vp = rec.get("val_pair") or {}
    vsp = rec.get("val_selfplay") or {}
    vwu = rec.get("val_warmup") or {}
    print(
        f"  Ep {rec['epoch']}: Comb={rec['combined_val_loss']:.4f} | "
        f"ValSP_pol={vsp.get('policy_loss',0):.4f} MAE={vsp.get('value_mae',0):.4f} "
        f"SP_BP0={vsp.get('bp0_dice',0):.3f} | WU_BP0={vwu.get('bp0_dice',0):.3f} | "
        f"ValPair_Acc={vp.get('pair_rank_acc',0)*100:.1f}% (Sib={vp.get('pair_sibling_rank_acc',0)*100:.1f}%)"
    )
"""

    cell6 = """print("=" * 72)
print("GATE 3: 100% UNCHANGED v4.5 PURE INFERENCE EVALUATION (ZERO BP guidance!)")
print("=" * 72)
g3_t0 = time.time()

def _run_eval_pair(ckpt_path, tag):
    ext_j = OUT_DIR / f"eval_{tag}_extended.json"
    ood_j = OUT_DIR / f"eval_{tag}_ood.json"
    ext_db = OUT_DIR / f"eval_{tag}_ext.db"
    ood_db = OUT_DIR / f"eval_{tag}_ood.db"
    cmd_ext = [
        sys.executable, "scripts/evaluate_inference_scenarios.py",
        "--checkpoint", str(ckpt_path),
        "--prefix", f"{tag}_ext",
        "--checkpoint-version", f"{tag}-ext",
        "--db-path", str(ext_db),
        "--json-out", str(ext_j),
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
        "--checkpoint", str(ckpt_path),
        "--prefix", f"{tag}_ood",
        "--checkpoint-version", f"{tag}-ood",
        "--db-path", str(ood_db),
        "--json-out", str(ood_j),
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
        assert rc0 == 0 and rc1 == 0, f"Eval {tag} failed: rc_ext={rc0}, rc_ood={rc1}"
    else:
        subprocess.run(cmd_ext, check=True)
        subprocess.run(cmd_ood, check=True)
    return ext_j, ood_j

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
                "Iy": round(float(e["geometry"]["inertia_y_norm"]), 3),
                "end": e.get("end_reason"),
            }
            for e in eps
        },
    }

ext_j_b, ood_j_b = _run_eval_pair(BOOT_BEST_CKPT, "v52_boot_best")
best_ext_s = _summ(ext_j_b)
best_ood_s = _summ(ood_j_b)
best_combo = round(0.5 * best_ext_s["score"] + 0.5 * best_ood_s["score"], 4)

last_block = None
if best_ep < 6:
    print(f"best_ep={best_ep} < 6 -> also evaluating v52_boot_last.pt (Ep 6) under unchanged v4.5 inference...")
    ext_j_l, ood_j_l = _run_eval_pair(BOOT_LAST_CKPT, "v52_boot_last")
    last_ext_s = _summ(ext_j_l)
    last_ood_s = _summ(ood_j_l)
    last_combo = round(0.5 * last_ext_s["score"] + 0.5 * last_ood_s["score"], 4)
    last_block = {"ext": last_ext_s, "ood": last_ood_s, "combo": last_combo}

poc_summary = {
    "method": "Option 2 (100% BESO-Free Cured Neural Blueprint Self-Bootstrap)",
    "total_wall_min": round((time.time() - SESSION_T0) / 60.0, 2),
    "gate3_eval_min": round((time.time() - g3_t0) / 60.0, 2),
    "best_epoch": int(best_ep),
    "baseline_v50_poc": {"ext_score": 0.5093, "ext_C": 306.1, "ext_V_pct": 16.27, "ext_hollow_pct": 2.60, "ext_Iy": 0.1954, "ood_score": 0.4442, "combo": 0.4768},
    "v52_boot_best": {"ext": best_ext_s, "ood": best_ood_s, "combo": best_combo},
    "v52_boot_last": last_block,
}
(OUT_DIR / "v52_neural_bp_poc_summary.json").write_text(json.dumps(poc_summary, indent=2), encoding="utf-8")

print("=" * 72)
print(f"FINAL v5.2 OPTION 2 (100% BESO-FREE) VERDICT ({poc_summary['total_wall_min']:.1f} min total)")
print("=" * 72)
print("Baseline v5.0 PoC     | S1-S6: +0.5093 (306.1J, V=16.27%, Hol=2.6%, Iy=0.195) | OOD: +0.4442 | Combo: +0.4768")
print(
    f"v5.2 Opt2 Best (Ep {best_ep}) | S1-S6: {best_ext_s['score']:+.4f} ({best_ext_s['compliance']:.1f}J, V={best_ext_s['volume_pct']:.2f}%, "
    f"Hol={best_ext_s['hollow_pct']:.1f}%, Iy={best_ext_s['inertia_y']:.3f}, REM={best_ext_s['rem_pct']:.1f}%, MAE={best_ext_s['value_mae']}, Conn={best_ext_s['conn']}/6) | "
    f"OOD: {best_ood_s['score']:+.4f} ({best_ood_s['compliance']:.1f}J, Conn={best_ood_s['conn']}/4) | Combo: {best_combo:+.4f}"
)
if last_block:
    le, lo = last_block["ext"], last_block["ood"]
    print(
        f"v5.2 Opt2 Last (Ep 6) | S1-S6: {le['score']:+.4f} ({le['compliance']:.1f}J, V={le['volume_pct']:.2f}%, "
        f"Hol={le['hollow_pct']:.1f}%, Iy={le['inertia_y']:.3f}, REM={le['rem_pct']:.1f}%, MAE={le['value_mae']}, Conn={le['conn']}/6) | "
        f"OOD: {lo['score']:+.4f} ({lo['compliance']:.1f}J, Conn={lo['conn']}/4) | Combo: {last_block['combo']:+.4f}"
    )
"""

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# AlphaBuilder v5.2 Option 2 PoC — Self-Bootstrap com `Blueprint Head` Curada (100% livre de BESO 3D)\n",
                "\n",
                "**Regras absolutas:** **zero BESO 3D** (nem no treino, nem na inferência) e **zero alterações na inferência** (`evaluate_inference_scenarios.py --v45-mcts`).\n",
                "\n",
                "- **Gate 0:** Cura a `blueprint_head` partindo de `v50_poc_best.pt` (`FULL_DOMAIN` do warm-up sem `BEZIER` + top 45% dos episódios conectados de self-play BESO-free `gen4..7` + `v50_poc`, com supervisão auxiliar `step=0` em domínio vazio) e audita `bp_valid`, `V%`, `Hollow%`, `I_y` antes e depois.\n",
                "- **Gate 1:** Coleta `20` episódios estratificados (`T0–T3`) guiados **apenas pela `blueprint_head` neural curada** (`--v51-bp-p1-guide --v51-bp-source neural`, ~20 ms/ep) + `--v50-train-tournament` na Fase 2.\n",
                "- **Gate 2:** Retreino em ciclo fechado (`6` épocas DDP) atualizando `Policy`, `Value` e `Blueprint Head` com os novos episódios.\n",
                "- **Gate 3:** Avaliação **100% idêntica à `v4.5`** (`best` + `last`) em `S1–S6 Ext` e `G1–G4 OOD`.\n",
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
    staged_nb = STAGE_DIR / "alphabuilder-v5-2-neural-bp-bootstrap.ipynb"
    staged_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    meta = {
        "id": "gustavomello9600/alphabuilder-v5-2-neural-bp-bootstrap",
        "title": "alphabuilder-v5-2-neural-bp-bootstrap",
        "code_file": "alphabuilder-v5-2-neural-bp-bootstrap.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": ["gustavomello9600/alphabuilder-v3-3-warmup-4k"],
        "competition_sources": [],
        "kernel_sources": [
            "gustavomello9600/alphabuilder-v5-0-trainonly-poc",
            "gustavomello9600/alphabuilder-v4-5-stage-6-gen6-7",
            "gustavomello9600/alphabuilder-v4-4-stage-6-part2",
        ],
        "model_sources": [],
    }
    meta_path = STAGE_DIR / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return TRACKED_NB_PATH, staged_nb, meta_path


if __name__ == "__main__":
    p1, p2, p3 = build()
    print(f"Built v5.2 Option 2 PoC notebook:\n  tracked : {p1}\n  staged  : {p2}\n  metadata: {p3}")

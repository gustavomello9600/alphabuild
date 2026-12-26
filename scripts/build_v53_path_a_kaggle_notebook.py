#!/usr/bin/env python3
"""Build AlphaBuilder Stage 6 v5.3 Path A PoC notebook:
100% BESO-Free Physics-Ignited Option 2 Self-Bootstrap (Option A — ZERO inference changes).

Lineage: 100% BESO-free from Warmup -> Gen 1-7 -> v5.0 PoC -> v5.2 Option 2 -> v5.3 Path A.
- Gate 0: Audit both current cured neural `blueprint_head` (`v52_boot_last.pt`) AND pure
          Euler-Bernoulli outer-fiber mechanics (`build_euler_bernoulli_blueprint`, ~100 ms,
          ZERO BESO, ZERO FEM) on all 10 held-out geometries (`S1-S6` + `G1-G4`, read-only).
- Gate 1: Collect 20 stratified `T0-T3` episodes using `--v51-bp-p1-guide --v51-bp-source neural_or_physics`
          (self-fading Option 2 handoff: uses neural `blueprint_head` where already hollow & wide-chord,
          ignites with Euler-Bernoulli mechanics where still trapped in a solid spine)
          + `--v50-train-tournament` in Phase 2 (`probe_prob=0.50`).
- Gate 2: Closed-loop Option 2 retraining (6 epochs DDP) updating `Policy`, `Value`, AND `blueprint_head`
          on the newly discovered elite hollow trajectories + `FULL_DOMAIN` warmup anchor (`0% BEZIER`),
          with `bp_empty_aux` step-0 supervision (`45%`) and `bp_head_lr_mult=4.0`.
          Then audit post-boot Step-0 neural `blueprint_head` to measure self-bootstrap absorption!
- Gate 3: 100% unchanged Option A pure inference (`evaluate_inference_scenarios.py --v45-mcts`,
          ZERO blueprint, ZERO physics guide at inference) on `S1-S6 Extended` and `G1-G4 OOD`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKED_NB_PATH = REPO_ROOT / "notebooks" / "alphabuilder-v5-3-path-a-phys-bootstrap.ipynb"
STAGE_DIR = REPO_ROOT / "data" / "kaggle_stage" / "kernel_stage6_v53_path_a_poc"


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
print("AlphaBuilder v5.3 Path A PoC: 100% BESO-Free Physics-Ignited Option 2")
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
REPO_DIR = Path("/tmp/alphabuild_v53_poc")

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
print("Running Fail-Fast E2E Unit Tests (v4.1..v5.3, including PyTorch tests)")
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
        "tests/unit/test_stage6_v53_phys_bp_bootstrap.py",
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
WORK_DIR = OUT_DIR / "stage6_v53_path_a_work"
SHARD_DIR = WORK_DIR / "gate1_shards"
BOOT_DIR = WORK_DIR / "gate2_boot"
for d in (SHARD_DIR, BOOT_DIR):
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

# Strictly 100% BESO-free init checkpoint from v5.2 Option 2!
init_cands = _find_all(["v52_boot_last.pt", "v52_cured_last.pt"])
assert init_cands, "v52_boot_last.pt nao encontrado! Anexe 'gustavomello9600/alphabuilder-v5-2-neural-bp-bootstrap'."
init_ckpt = init_cands[0]
print(f"100% BESO-Free Init Checkpoint: {init_ckpt}")

from alphabuilder.src.logic.mcts.engine import build_state_tensor
from alphabuilder.src.logic.selfplay.p2_control import (
    build_euler_bernoulli_blueprint,
    compute_blueprint_growth_fields,
    measure_blueprint_truss_quality,
)
from alphabuilder.src.logic.selfplay.runner import create_empty_state
from alphabuilder.src.logic.selfplay.scenarios_stage6 import build_ood_benchmark_scenarios
from alphabuilder.src.neural.inference import AlphaBuilderInference
from scripts.evaluate_inference_scenarios import RESOLUTION, SCENARIOS

def _diagnose_step0_bp(ckpt_path, label, mode="neural"):
    wrapper = AlphaBuilderInference(str(ckpt_path), device="cuda") if mode == "neural" else None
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
            bc_t = (st.bc_masks[0], st.bc_masks[1], st.bc_masks[2])
            f_t = (st.forces[0], st.forces[1], st.forces[2])
            if mode == "physics":
                bp_prob = build_euler_bernoulli_blueprint(bc_t, f_t, sc["load_config"], domain_mask=st.domain_mask)
            else:
                st0 = build_state_tensor(st.density, bc_t, f_t)
                _, _, _, bp_prob = wrapper.predict_with_blueprint(st0, domain_mask=st.domain_mask)
            valid, tgt, core, stats = compute_blueprint_growth_fields(
                bp_prob, bc_t, f_t, sc["load_config"], domain_mask=st.domain_mask,
                adaptive_lean=True, target_max_vol=0.22,
            )
            m_bin = (tgt > 0.0) if (valid and tgt is not None) else (bp_prob >= 0.40)
            hol, iy = measure_blueprint_truss_quality(m_bin)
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
    if wrapper is not None:
        del wrapper
        torch.cuda.empty_cache()
    n_val = sum(1 for r in rows if r["bp_valid"])
    summary = {
        "label": label,
        "mode": mode,
        "valid_total": f"{n_val}/{len(rows)}",
        "mean_vol_pct": round(float(np.mean([r["bp_vol_pct"] for r in rows])), 2),
        "mean_hollow_pct": round(float(np.mean([r["bp_hollow_pct"] for r in rows])), 1),
        "mean_iy": round(float(np.mean([r["bp_iy"] for r in rows])), 3),
        "mean_core_voxels": int(round(float(np.mean([r["bp_core_voxels"] for r in rows])))),
        "scenarios": rows,
    }
    print(f"--- [{label}] Step-0 BP ({mode}): valid={summary['valid_total']} | V={summary['mean_vol_pct']:.2f}% Hol={summary['mean_hollow_pct']:.1f}% Iy={summary['mean_iy']:.3f} core={summary['mean_core_voxels']} ---")
    for r in rows:
        print(f"  {r['scenario_id']:26s} valid={str(r['bp_valid']):5s} V={r['bp_vol_pct']:5.2f}% Hol={r['bp_hollow_pct']:5.1f}% Iy={r['bp_iy']:.3f} core={r['bp_core_voxels']:4d}")
    return summary

print("=" * 72)
print("GATE 0: Pre-Ignition Audit (Neural v52_boot_last vs Pure Euler-Bernoulli)")
print("=" * 72)
g0_nn = _diagnose_step0_bp(init_ckpt, "PRE_v52_neural_bp", mode="neural")
g0_ph = _diagnose_step0_bp(init_ckpt, "EULER_BERNOULLI_physics", mode="physics")
(OUT_DIR / "gate0_v53_pre_audit.json").write_text(json.dumps({"pre_neural": g0_nn, "physics": g0_ph}, indent=2), encoding="utf-8")
"""

    cell4 = """import sqlite3
from collections import Counter
from alphabuilder.src.logic.selfplay import merge_selfplay_dbs
from alphabuilder.src.logic.storage import deserialize_array
from alphabuilder.src.neural.selfplay_dataset import CounterfactualPairDataset

print("=" * 72)
print("GATE 1: 100% BESO-Free Physics-Ignited Option 2 Self-Play Collection")
print(f"  20 stratified episodes (T0:40% T1:20% T2:25% T3:15%) | ckpt={init_ckpt.name} | source=neural_or_physics")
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
        "--checkpoint", str(init_ckpt),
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
        "--v51-bp-source", "neural_or_physics",
        "--seed", str(5300 + r),
    ]
    procs.append(subprocess.Popen(cmd, env=env))

for p in procs:
    rc = p.wait()
    assert rc == 0, f"Worker shard failed with code {rc}"

BOOT_SP_DB = OUT_DIR / "selfplay_v53_phys_boot.db"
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
    hol, iy = measure_blueprint_truss_quality(deserialize_array(d_b) > 0.5)
    p1_hols.append(hol); p1_iys.append(iy); p1_vols.append(float(v_f))

fin_hols, fin_iys = [], []
for (d_b,) in conn.execute('''
    SELECT s.density_blob
    FROM game_steps s
    JOIN (SELECT game_id, MAX(step) AS ms FROM game_steps GROUP BY game_id) m
      ON s.game_id = m.game_id AND s.step = m.ms
    WHERE s.is_connected = 1
''').fetchall():
    hol, iy = measure_blueprint_truss_quality(deserialize_array(d_b) > 0.5)
    fin_hols.append(hol); fin_iys.append(iy)
conn.close()

pair_ds_all = CounterfactualPairDataset([BOOT_SP_DB], augment=False)
n_pairs_all = len(pair_ds_all)
n_sib_all = int(pair_ds_all._is_sibling_pair.sum()) if n_pairs_all > 0 else 0
del pair_ds_all

conn_eps = [s for s in ep_stats if s.get("connected_final")]
bp_eps = [s for s in ep_stats if s.get("bp_p1_valid")]
src_counts = dict(Counter(s.get("bp_p1_source_used", "none") for s in ep_stats))
g1_summary = {
    "elapsed_min": round((time.time() - g1_t0) / 60.0, 2),
    "bp_source": "neural_or_physics",
    "bp_source_used_counts": src_counts,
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
            "bp_src": s.get("bp_p1_source_used"),
            "conn": s["connected_final"], "p1": s["phase1_steps"], "p2": s["phase2_steps"],
            "V_pct": round(100.0 * s["final_volume"], 2), "C": round(s["final_compliance"], 1) if s.get("final_compliance") else None,
            "score": round(s["final_score"], 4), "sec": s["elapsed_sec"],
        }
        for s in ep_stats
    ],
}
(OUT_DIR / "gate1_v53_phys_boot_audit.json").write_text(json.dumps(g1_summary, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in g1_summary.items() if k != "episodes"}, indent=2))
"""

    cell5 = """print("=" * 72)
print("GATE 2: Closed-Loop Option 2 Retraining (Policy + Value + Blueprint Head)")
print("  6 epochs DDP | init=v52_boot_last.pt | selfplay=selfplay_v53_phys_boot.db (70%) + FULL_DOMAIN warmup (30%)")
print("  Teaches blueprint_head the newly discovered hollow wide-chord trusses for Gen 9+ pure neural handoff!")
print("=" * 72)
g2_t0 = time.time()

if n_gpus > 1:
    train_cmd = ["torchrun", "--standalone", f"--nproc_per_node={n_gpus}", "scripts/train_selfplay_step.py"]
else:
    train_cmd = [sys.executable, "scripts/train_selfplay_step.py"]

train_cmd.extend([
    "--init-checkpoint", str(init_ckpt),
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
    "--lambda-bp", "0.45",
    "--lambda-log-c", "0.50",
    "--lambda-op", "0.35",
    "--huber-beta", "0.05",
    "--lambda-pair", "2.0",
    "--pair-batch-size", "16",
    "--sed-input-prob", "0.50",
    "--allow-p1-remove",
    "--wu-bp-strategies", "FULL_DOMAIN",
    "--enable-sp-blueprint",
    "--sp-bp-top-quantile", "0.65",
    "--sp-bp-min-reward", "0.35",
    "--sp-bp-max-volume", "0.18",
    "--bp-empty-aux-prob", "0.45",
    "--lambda-bp-empty", "0.60",
    "--bp-head-lr-mult", "4.0",
    "--eval-bp-empty",
    "--seed", "5342",
])
if split_path is not None:
    train_cmd.extend(["--split-json", str(split_path)])

print("Running Gate 2 bootstrap:", " ".join(train_cmd))
subprocess.run(train_cmd, check=True)

BOOT_BEST_CKPT = OUT_DIR / "v53_path_a_best.pt"
BOOT_LAST_CKPT = OUT_DIR / "v53_path_a_last.pt"
shutil.copy2(BOOT_DIR / "best_model.pt", BOOT_BEST_CKPT)
shutil.copy2(BOOT_DIR / "last_model.pt", BOOT_LAST_CKPT)
shutil.copy2(BOOT_DIR / "train_metrics.json", OUT_DIR / "v53_path_a_train_metrics.json")

bp_diag_last = _diagnose_step0_bp(BOOT_LAST_CKPT, "POST_v53_last_neural_bp", mode="neural")
bp_diag_best = _diagnose_step0_bp(BOOT_BEST_CKPT, "POST_v53_best_neural_bp", mode="neural")
(OUT_DIR / "gate2_post_v53_neural_bp_diagnostic.json").write_text(
    json.dumps({"post_last": bp_diag_last, "post_best": bp_diag_best}, indent=2), encoding="utf-8"
)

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
print("GATE 3: 100% UNCHANGED v4.5 PURE INFERENCE EVALUATION (ZERO BP, ZERO PHYSICS!)")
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

# Evaluate Ep 6 (last) FIRST so wide-chord Phase-1 shift is seen immediately
ext_j_l, ood_j_l = _run_eval_pair(BOOT_LAST_CKPT, "v53_path_a_last")
last_ext_s = _summ(ext_j_l)
last_ood_s = _summ(ood_j_l)
last_combo = round(0.5 * last_ext_s["score"] + 0.5 * last_ood_s["score"], 4)

best_block = None
if best_ep < 6:
    print(f"best_ep={best_ep} < 6 -> also evaluating v53_path_a_best.pt (Ep {best_ep}) under unchanged v4.5 inference...")
    ext_j_b, ood_j_b = _run_eval_pair(BOOT_BEST_CKPT, "v53_path_a_best")
    best_ext_s = _summ(ext_j_b)
    best_ood_s = _summ(ood_j_b)
    best_combo = round(0.5 * best_ext_s["score"] + 0.5 * best_ood_s["score"], 4)
    best_block = {"ext": best_ext_s, "ood": best_ood_s, "combo": best_combo}
else:
    best_block = {"ext": last_ext_s, "ood": last_ood_s, "combo": last_combo}

poc_summary = {
    "method": "Path A (100% BESO-Free Euler-Bernoulli Physics-Ignited Option 2 Bootstrap)",
    "total_wall_min": round((time.time() - SESSION_T0) / 60.0, 2),
    "gate3_eval_min": round((time.time() - g3_t0) / 60.0, 2),
    "best_epoch": int(best_ep),
    "baseline_v52_opt2": {"ext_score": 0.5165, "ext_C": 338.0, "ext_V_pct": 15.21, "ext_hollow_pct": 3.04, "ext_Iy": 0.1898, "ood_score": 0.4511, "combo": 0.4838},
    "reference_v51_beso_teacher": {"ext_score": 0.5826, "ext_C": 278.4, "ext_V_pct": 12.99, "ext_hollow_pct": 35.04, "ext_Iy": 0.3015, "ood_score": 0.5256, "combo": 0.5541},
    "target_beso3d_pareto": {"ext_score": 0.6235, "ext_C": 299.0, "ext_V_pct": 11.03, "ext_hollow_pct": 60.8, "ood_score": 0.6128, "combo": 0.6182},
    "v53_path_a_last": {"ext": last_ext_s, "ood": last_ood_s, "combo": last_combo},
    "v53_path_a_best": best_block,
}
(OUT_DIR / "v53_path_a_poc_summary.json").write_text(json.dumps(poc_summary, indent=2), encoding="utf-8")

print("=" * 72)
print(f"FINAL v5.3 PATH A (100% BESO-FREE) VERDICT ({poc_summary['total_wall_min']:.1f} min total)")
print("=" * 72)
print("v5.2 Opt2 (prev BESO-free) | S1-S6: +0.5165 (338.0J, V=15.21%, Hol= 3.0%, Iy=0.190) | OOD: +0.4511 | Combo: +0.4838")
print("v5.1-BP (BESO teacher ref) | S1-S6: +0.5826 (278.4J, V=12.99%, Hol=35.0%, Iy=0.302) | OOD: +0.5256 | Combo: +0.5541")
print(
    f"v5.3 Path A Last (Ep 6)    | S1-S6: {last_ext_s['score']:+.4f} ({last_ext_s['compliance']:.1f}J, V={last_ext_s['volume_pct']:.2f}%, "
    f"Hol={last_ext_s['hollow_pct']:.1f}%, Iy={last_ext_s['inertia_y']:.3f}, REM={last_ext_s['rem_pct']:.1f}%, MAE={last_ext_s['value_mae']}, Conn={last_ext_s['conn']}/6) | "
    f"OOD: {last_ood_s['score']:+.4f} ({last_ood_s['compliance']:.1f}J, Hol={last_ood_s['hollow_pct']:.1f}%, Conn={last_ood_s['conn']}/4) | Combo: {last_combo:+.4f}"
)
if best_ep < 6:
    be, bo = best_block["ext"], best_block["ood"]
    print(
        f"v5.3 Path A Best (Ep {best_ep})    | S1-S6: {be['score']:+.4f} ({be['compliance']:.1f}J, V={be['volume_pct']:.2f}%, "
        f"Hol={be['hollow_pct']:.1f}%, Iy={be['inertia_y']:.3f}, REM={be['rem_pct']:.1f}%, MAE={be['value_mae']}, Conn={be['conn']}/6) | "
        f"OOD: {bo['score']:+.4f} ({bo['compliance']:.1f}J, Hol={bo['hollow_pct']:.1f}%, Conn={bo['conn']}/4) | Combo: {best_block['combo']:+.4f}"
    )
"""

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# AlphaBuilder v5.3 Caminho A — Opção 2 + Mecânica de Euler-Bernoulli na Fase 1 (100% livre de BESO 3D)\n",
                "\n",
                "**Regras absolutas:** **zero BESO 3D** em toda a linhagem (`Warmup → Gen 1–7 → v5.0 → v5.2 → v5.3`) e **zero alterações na inferência** (`evaluate_inference_scenarios.py --v45-mcts`).\n",
                "\n",
                "- **Gate 0:** Auditoria pré-ignição (`v52_boot_last.pt` neural BP vs. envoltória pura de Euler-Bernoulli / inércia $I_y$, ~100 ms, zero FEM).\n",
                "- **Gate 1:** Coleta de `20` episódios (`T0–T3`) com `--v51-bp-source neural_or_physics` (usa `blueprint_head` neural onde já é vazado; aplica Euler-Bernoulli onde ainda está preso em barra central sólida) + `--v50-train-tournament`.\n",
                "- **Gate 2:** Retreino em ciclo fechado (`6` épocas DDP) ensinando **tanto `Policy/Value` quanto a `blueprint_head`** com as novas treliças vazadas descobertas (para a Gen 9+ rodar em self-bootstrap neural puro).\n",
                "- **Gate 3:** Avaliação **100% idêntica à `v4.5`** (`last` + `best`) em `S1–S6 Ext` e `OOD G1–G4`.\n",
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
    staged_nb = STAGE_DIR / "alphabuilder-v5-3-path-a-phys-bootstrap.ipynb"
    staged_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    meta = {
        "id": "gustavomello9600/alphabuilder-v5-3-path-a-phys-bootstrap",
        "title": "alphabuilder-v5-3-path-a-phys-bootstrap",
        "code_file": "alphabuilder-v5-3-path-a-phys-bootstrap.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": ["gustavomello9600/alphabuilder-v3-3-warmup-4k"],
        "competition_sources": [],
        "kernel_sources": ["gustavomello9600/alphabuilder-v5-2-neural-bp-bootstrap"],
        "model_sources": [],
    }
    meta_path = STAGE_DIR / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return TRACKED_NB_PATH, staged_nb, meta_path


if __name__ == "__main__":
    p1, p2, p3 = build()
    print(f"Built v5.3 Path A PoC notebook:\n  tracked : {p1}\n  staged  : {p2}\n  metadata: {p3}")

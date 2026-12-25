#!/usr/bin/env python3
"""Build AlphaBuilder Stage 6 v5.1 Option A (Training-Only Blueprint Phase-1 Growth) PoC notebook.

Uses the network's own Step-0 Blueprint Head (`Dice ~ 0.906`, ZERO FEM) strictly as a
training-only Phase-1 growth reference (`--v51-bp-p1-guide`) so self-play learns to grow
wide 2-chord hollow trusses from supports to loads instead of collapsing into a narrow
central spine. Inference (`evaluate_inference_scenarios.py --v45-mcts`) remains 100%
unchanged (1 FEM/step, zero Blueprint guidance at inference, zero MCTS changes).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKED_NB_PATH = REPO_ROOT / "notebooks" / "alphabuilder-v5-1-bp-growth-poc.ipynb"
STAGE_DIR = REPO_ROOT / "data" / "kaggle_stage" / "kernel_stage6_v51_bp_poc"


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
print("AlphaBuilder v5.1 Option A PoC: Training-Only Blueprint Phase-1 Growth")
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
REPO_DIR = Path("/tmp/alphabuild_v51_poc")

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
print("Running Fail-Fast E2E Unit Tests (v4.1..v5.1)")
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
WORK_DIR = OUT_DIR / "stage6_v51_bp_work"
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
assert dbs, "warmup_v3_3_kaggle.db nao encontrado!"
LOCAL_DB_PATH = Path("/tmp/warmup_v3_3_kaggle.db")
_copy_if_needed(dbs[0], LOCAL_DB_PATH)
split_path = splits[0] if splits else None

init_cands = _find_all(["v50_poc_best.pt", "v45_full_phys_uvit_selfplay_gen6.pt"])
assert init_cands, "v50_poc_best.pt nao encontrado! Anexe kernel source 'gustavomello9600/alphabuilder-v5-0-trainonly-poc'."
init_ckpt = init_cands[0]
print(f"Init Checkpoint: {init_ckpt}")

# GATE 0: 10-second Step-0 Blueprint Physics Diagnostic across S1-S6 + OOD G1-G4
from alphabuilder.src.neural.inference import AlphaBuilderInference
from alphabuilder.src.logic.mcts.engine import build_state_tensor
from alphabuilder.src.logic.selfplay.p2_control import compute_blueprint_growth_fields
from alphabuilder.src.logic.selfplay.evaluator import evaluate_main_island
from alphabuilder.src.logic.selfplay.reward import analyze_structure_islands, calculate_reward
from scripts.evaluate_inference_scenarios import SCENARIOS
from alphabuilder.src.logic.selfplay.scenarios_stage6 import build_ood_benchmark_scenarios
from alphabuilder.src.logic.selfplay.runner import create_empty_state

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

print("=" * 72)
print("GATE 0: Step-0 Neural Blueprint Diagnostic (ZERO FEM during P1, 10s check)")
print("=" * 72)
_m = AlphaBuilderInference(init_ckpt, device="cuda")
bp_diag = {}
for sc in list(SCENARIOS) + list(build_ood_benchmark_scenarios()):
    sid = sc["id"]
    res = tuple(sc.get("resolution", (64, 32, 8)))
    bc_m = sc.get("bc_masks")
    f_m = sc.get("forces")
    dm = sc.get("domain_mask")
    lc = dict(sc.get("load_config", {}))
    bc_type = sc.get("bc_type", lc.get("bc_type", "FULL_CLAMP"))
    st0 = create_empty_state(res, lc, bc_type=bc_type, bc_masks=bc_m, forces=f_m, domain_mask=dm)
    bc_t = (st0.bc_masks[0], st0.bc_masks[1], st0.bc_masks[2])
    f_t = (st0.forces[0], st0.forces[1], st0.forces[2])
    t0_in = build_state_tensor(st0.density, bc_t, f_t)
    _, _, _, bp_prob = _m.predict_with_blueprint(t0_in, domain_mask=st0.domain_mask)
    valid, bp_tgt, bp_core, bp_st = compute_blueprint_growth_fields(bp_prob, bc_t, f_t, lc, domain_mask=st0.domain_mask)
    entry = dict(bp_st)
    if valid and bp_tgt is not None:
        m_bin = bp_tgt > 0.0
        hol, iy = _geom_metrics(m_bin)
        isl = analyze_structure_islands(m_bin.astype(np.float32), lc, bc_masks=bc_t, forces=f_t)
        fem = evaluate_main_island(m_bin.astype(np.float32), lc, isl["main_island_mask"], bc_type=bc_type, backend="fast_amg", bc_masks=st0.bc_masks, forces=st0.forces, compute_sed=False)
        comp = float(fem.compliance) if fem.valid else None
        rew = float(calculate_reward(comp, float(m_bin.mean()), True, float(fem.max_displacement))) if (fem.valid and comp is not None) else -1.0
        entry.update({"hollow_pct": round(100.0 * hol, 1), "inertia_y": round(iy, 3), "fem_C": round(comp, 1) if comp else None, "fem_score": round(rew, 4)})
    bp_diag[sid] = entry
    print(f"  {sid:26s} | valid={str(entry['bp_valid']):5s} | V={entry['bp_vol']*100:5.2f}% | core={entry['bp_core_voxels']:4d} | Hol={entry.get('hollow_pct','-'):>5} | Iy={entry.get('inertia_y','-'):>5} | C={entry.get('fem_C','-'):>6} | R={entry.get('fem_score','-')}")
del _m
torch.cuda.empty_cache()
(OUT_DIR / "gate0_blueprint_diagnostic.json").write_text(json.dumps(bp_diag, indent=2), encoding="utf-8")
"""

    cell4 = """import sqlite3
from alphabuilder.src.logic.selfplay import merge_selfplay_dbs
from alphabuilder.src.logic.storage import deserialize_array, deserialize_sparse
from alphabuilder.src.neural.selfplay_dataset import CounterfactualPairDataset

print("=" * 72)
print("GATE 1: Training-Only Blueprint-Guided P1 + BESO-Filtered P2 Collection")
print("  16 stratified episodes (T0:40% T1:20% T2:25% T3:15%), P2<=96, probe_prob=0.50")
print("=" * 72)
g1_t0 = time.time()

TOTAL_EPS = 16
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
        "--seed", str(5100 + r),
    ]
    procs.append(subprocess.Popen(cmd, env=env))

for p in procs:
    rc = p.wait()
    assert rc == 0, f"Worker shard failed with code {rc}"

POC_SP_DB = OUT_DIR / "selfplay_v51_bp_poc.db"
if POC_SP_DB.exists():
    POC_SP_DB.unlink()
n_g, n_s, n_p = merge_selfplay_dbs(shard_dbs, POC_SP_DB)
ep_stats = []
for sst in shard_stats:
    if sst.exists():
        ep_stats.extend(json.loads(sst.read_text(encoding="utf-8")))

# Forensic audit of Gate 1: check P1 connection geometry (first REFINEMENT step) AND final geometry!
conn = sqlite3.connect(f"file:{POC_SP_DB}?mode=ro", uri=True)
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

pair_ds_all = CounterfactualPairDataset([POC_SP_DB], augment=False)
n_pairs_all = len(pair_ds_all)
n_sib_all = int(pair_ds_all._is_sibling_pair.sum()) if n_pairs_all > 0 else 0
del pair_ds_all

conn_eps = [s for s in ep_stats if s.get("connected_final")]
bp_eps = [s for s in ep_stats if s.get("bp_p1_valid")]
g1_summary = {
    "elapsed_min": round((time.time() - g1_t0) / 60.0, 2),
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
(OUT_DIR / "gate1_v51_bp_audit.json").write_text(json.dumps(g1_summary, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in g1_summary.items() if k != "episodes"}, indent=2))
"""

    cell5 = """print("=" * 72)
print("GATE 2: Stabilized Training-Only Fine-Tuning (lr=2.5e-5, beta=0.05, pair=2.0)")
print("  6 epochs DDP | init=v50_poc_best.pt | selfplay=selfplay_v51_bp_poc.db (70%) + warmup (30%)")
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
    "--lr", "2.5e-5",
    "--selfplay-fraction", "0.70",
    "--min-epoch-samples", "10000",
    "--lambda-policy", "1.0",
    "--lambda-value", "2.5",
    "--lambda-log-c", "0.50",
    "--lambda-op", "0.35",
    "--huber-beta", "0.05",
    "--lambda-pair", "2.0",
    "--pair-batch-size", "16",
    "--sed-input-prob", "0.50",
    "--allow-p1-remove",
    "--seed", "5142",
])
if split_path is not None:
    train_cmd.extend(["--split-json", str(split_path)])

print("Running:", " ".join(train_cmd))
subprocess.run(train_cmd, check=True)

POC_BEST_CKPT = OUT_DIR / "v51_bp_poc_best.pt"
POC_LAST_CKPT = OUT_DIR / "v51_bp_poc_last.pt"
shutil.copy2(TRAIN_DIR / "best_model.pt", POC_BEST_CKPT)
shutil.copy2(TRAIN_DIR / "last_model.pt", POC_LAST_CKPT)
shutil.copy2(TRAIN_DIR / "train_metrics.json", OUT_DIR / "v51_bp_poc_train_metrics.json")

train_hist = json.loads((TRAIN_DIR / "train_metrics.json").read_text(encoding="utf-8"))
best_ep = min(train_hist, key=lambda r: r["combined_val_loss"])["epoch"] if train_hist else 1
print(f"Gate 2 finished in {(time.time() - g2_t0)/60:.1f} min | best_ep={best_ep}")
for rec in train_hist:
    vp = rec.get("val_pair") or {}
    vsp = rec.get("val_selfplay") or {}
    vwu = rec.get("val_warmup") or {}
    print(
        f"  Ep {rec['epoch']}: Comb={rec['combined_val_loss']:.4f} | "
        f"ValSP_pol={vsp.get('policy_loss',0):.4f} MAE={vsp.get('value_mae',0):.4f} | "
        f"Dice={vwu.get('blueprint_dice',0):.4f} | "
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

ext_j_b, ood_j_b = _run_eval_pair(POC_BEST_CKPT, "v51_bp_best")
best_ext_s = _summ(ext_j_b)
best_ood_s = _summ(ood_j_b)
best_combo = round(0.5 * best_ext_s["score"] + 0.5 * best_ood_s["score"], 4)

last_block = None
if best_ep < 6:
    print(f"best_ep={best_ep} < 6 -> also evaluating v51_bp_poc_last.pt (Ep 6) under unchanged v4.5 inference...")
    ext_j_l, ood_j_l = _run_eval_pair(POC_LAST_CKPT, "v51_bp_last")
    last_ext_s = _summ(ext_j_l)
    last_ood_s = _summ(ood_j_l)
    last_combo = round(0.5 * last_ext_s["score"] + 0.5 * last_ood_s["score"], 4)
    last_block = {"ext": last_ext_s, "ood": last_ood_s, "combo": last_combo}

poc_summary = {
    "total_wall_min": round((time.time() - SESSION_T0) / 60.0, 2),
    "gate3_eval_min": round((time.time() - g3_t0) / 60.0, 2),
    "best_epoch": int(best_ep),
    "baseline_v50_poc": {"ext_score": 0.5093, "ext_C": 306.1, "ext_V_pct": 16.27, "ext_hollow_pct": 2.60, "ext_Iy": 0.1954, "ood_score": 0.4442, "combo": 0.4768},
    "v51_bp_best": {"ext": best_ext_s, "ood": best_ood_s, "combo": best_combo},
    "v51_bp_last": last_block,
}
(OUT_DIR / "v51_bp_poc_summary.json").write_text(json.dumps(poc_summary, indent=2), encoding="utf-8")

print("=" * 72)
print(f"FINAL v5.1 BLUEPRINT-GROWTH OPTION A VERDICT ({poc_summary['total_wall_min']:.1f} min total)")
print("=" * 72)
print("Baseline v5.0 PoC    | S1-S6: +0.5093 (306.1J, V=16.27%, Hol=2.6%, Iy=0.195) | OOD: +0.4442 | Combo: +0.4768")
print(
    f"v5.1-BP Best (Ep {best_ep})  | S1-S6: {best_ext_s['score']:+.4f} ({best_ext_s['compliance']:.1f}J, V={best_ext_s['volume_pct']:.2f}%, "
    f"Hol={best_ext_s['hollow_pct']:.1f}%, Iy={best_ext_s['inertia_y']:.3f}, REM={best_ext_s['rem_pct']:.1f}%, MAE={best_ext_s['value_mae']}, Conn={best_ext_s['conn']}/6) | "
    f"OOD: {best_ood_s['score']:+.4f} ({best_ood_s['compliance']:.1f}J, Conn={best_ood_s['conn']}/4) | Combo: {best_combo:+.4f}"
)
if last_block:
    le, lo = last_block["ext"], last_block["ood"]
    print(
        f"v5.1-BP Last (Ep 6)  | S1-S6: {le['score']:+.4f} ({le['compliance']:.1f}J, V={le['volume_pct']:.2f}%, "
        f"Hol={le['hollow_pct']:.1f}%, Iy={le['inertia_y']:.3f}, REM={le['rem_pct']:.1f}%, MAE={le['value_mae']}, Conn={le['conn']}/6) | "
        f"OOD: {lo['score']:+.4f} ({lo['compliance']:.1f}J, Conn={lo['conn']}/4) | Combo: {last_block['combo']:+.4f}"
    )
"""

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# AlphaBuilder v5.1 Option A PoC — Blueprint como Referência de Crescimento (Apenas Treino)\n",
                "\n",
                "**Regra absoluta:** **zero alterações na inferência** (`evaluate_inference_scenarios.py --v45-mcts`, `1` FEM/passo, zero guia de blueprint na inferência).\n",
                "\n",
                "- **Gate 0:** Diagnóstico em 10s do `Blueprint Head` (`v50_poc_best.pt`, `step=0`, zero FEM) em `S1–S6` e `OOD G1–G4`.\n",
                "- **Gate 1:** Coleta de `16` episódios (`T0–T3`) com `--v51-bp-p1-guide` + `--v50-train-tournament` (`probe_prob=0.50`).\n",
                "- **Gate 2:** Fine-tuning estabilizado (`6` épocas DDP, `lr=2.5e-5`, `huber_beta=0.05`, `lambda_pair=2.0`, `70/30`).\n",
                "- **Gate 3:** Avaliação **100% idêntica à `v4.5`** (`best` + `last`) em `S1–S6 Ext` e `OOD G1–G4`.\n",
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
    staged_nb = STAGE_DIR / "alphabuilder-v5-1-bp-growth-poc.ipynb"
    staged_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    meta = {
        "id": "gustavomello9600/alphabuilder-v5-1-bp-growth-poc",
        "title": "alphabuilder-v5-1-bp-growth-poc",
        "code_file": "alphabuilder-v5-1-bp-growth-poc.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": ["gustavomello9600/alphabuilder-v3-3-warmup-4k"],
        "competition_sources": [],
        "kernel_sources": ["gustavomello9600/alphabuilder-v5-0-trainonly-poc"],
        "model_sources": [],
    }
    meta_path = STAGE_DIR / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return TRACKED_NB_PATH, staged_nb, meta_path


if __name__ == "__main__":
    p1, p2, p3 = build()
    print(f"Built v5.1-BP PoC notebook:\n  tracked : {p1}\n  staged  : {p2}\n  metadata: {p3}")

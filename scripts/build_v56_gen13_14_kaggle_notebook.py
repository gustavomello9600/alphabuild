#!/usr/bin/env python3
"""Build AlphaBuilder Stage 6 v5.6 Path A (Gen 13 -> Gen 14) full run notebook:
100% BESO-Free Self-Bootstrap targeting full overtake of BESO 3D Pareto (S1-S6 +0.6235, Combo +0.6182),
with ZERO new inference heuristics (`evaluate_inference_scenarios.py --v45-mcts`),
plus the physical multi-support connectivity bug fix (D10.2) and frozen blind test suite T1-T6 (D9, untouched).

Forensic motivation from v5.5 Gen 11-12 (S1-S6 +0.5710, G1-G4 +0.5336, Combo +0.5403, 5/10 wins):
- v5.5 closed 73% of the gap to BESO 3D Pareto and achieved majority neural handoff (54.2% collection,
  7/10 Step-0 handoff_ready), winning S1 (+0.6102), S4 (+0.5303), S6 (+0.8234 triple win), G1 (+0.5419),
  and G3 (+0.5194) with ZERO 3D checkerboard artifacts and cc6=1 on every winning design.
- Remaining gap (-0.0525 on S1-S6, -0.0792 on G1-G4) was pinpointed to 3 exact root causes:
  1. Multi-support connectivity bug (D10.2): BRIDGE_MBB (G2, -0.301) and DUAL_PAD_CLAMP (G1) previously
     exited Phase 1 upon connecting only 1 of 2 supports, leaving the 2nd support disconnected (cc6=2..4).
     Fixed at the physical root in `reward.py` (BESO 3D Pareto already satisfies 2/2 supports on G1 & G2).
  2. Asymmetric chord arrival in Phase 1 (S2 -0.129, S3 -0.135) + unmasked Phase-1 policy replay:
     `--v56-arrival-sync` synchronizes frontier distance-to-load with a load-halo arrival brake + root
     policy nudge + 1-step shortest-path bridge closure in Phase-2 tournament, while
     `--sp-p1-policy-min-hollow 0.22 --sp-require-multisup` cleans Phase-1 policy & BP supervision from
     legacy single-chord/half-bridge games while keeping 100% of FEM probes & Value/Pairwise targets.
  3. Bottleneck-focused balanced quota (`--balanced-family-mode v56`): 2x asymmetric FULL_CLAMP,
     2x asymmetric 3D RAIL_XY, 2x true 2-support BRIDGE_MBB — strictly excluding S1-S6 AND frozen T1-T6.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKED_NB_PATH = REPO_ROOT / "notebooks" / "alphabuilder-v5-6-path-a-gen13-14.ipynb"
STAGE_DIR = REPO_ROOT / "data" / "kaggle_stage" / "kernel_stage6_v56_gen13_14"


def build() -> Tuple[Path, Path, Path]:
    TRACKED_NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    cell1 = r"""import os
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
print("AlphaBuilder v5.6 Path A (Gen 13 -> Gen 14): 100% BESO-Free Full Run")
print("Multi-Support Connectivity Fix (D10.2) + Arrival Sync + 1-Step Bridge")
print("+ Phase-1 Policy/Multisup Hygiene (Blind T1-T6 frozen & untouched!)")
print("=" * 72)
n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPUs: {n_gpus}")
assert n_gpus > 0, "Nenhuma GPU CUDA detectada! Selecione GPU T4 x2 + Internet."
for idx in range(n_gpus):
    props = torch.cuda.get_device_properties(idx)
    print(f"  GPU {idx}: {torch.cuda.get_device_name(idx)} ({props.total_memory / 1024**3:.1f} GB)")
"""

    cell2 = r"""BRANCH = "feat/stage6-v44-gate-a"
REPO_URL = "https://github.com/gustavomello9600/alphabuild.git"
REPO_DIR = Path("/tmp/alphabuild_v56")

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
print("Running Fail-Fast E2E Unit Tests (v4.1..v5.6 + Blind T1-T6 + Multi-Support)")
print("=" * 72)
subprocess.run(
    [
        sys.executable,
        "-m",
        "pytest",
        "tests/unit/test_blind_suite_t1_t6.py",
        "tests/unit/test_stage6_selfplay.py",
        "tests/unit/test_stage6_v45_upgrades.py",
        "tests/unit/test_stage6_v50_trainonly.py",
        "tests/unit/test_stage6_v51_bp_growth.py",
        "tests/unit/test_stage6_v52_neural_bp_bootstrap.py",
        "tests/unit/test_stage6_v53_phys_bp_bootstrap.py",
        "tests/unit/test_stage6_v55_upgrades.py",
        "tests/unit/test_stage6_v56_upgrades.py",
        "-v",
    ],
    check=True,
)
"""

    cell3 = r"""import json
import shutil
import sqlite3
import traceback
import zipfile
from collections import Counter
import numpy as np

INPUT_ROOT = Path("/kaggle/input")
OUT_DIR = Path("/kaggle/working")
WORK_DIR = OUT_DIR / "stage6_v56_work"
WORK_DIR.mkdir(parents=True, exist_ok=True)
search_roots = [INPUT_ROOT, OUT_DIR]

def _find_all(patterns, roots=None):
    roots = roots if roots is not None else search_roots
    out, seen = [], set()
    for pat in patterns:
        for root in roots:
            if root.exists():
                for p in sorted(root.rglob(pat)):
                    rp = str(p.resolve())
                    if rp not in seen:
                        seen.add(rp)
                        out.append(p)
    return out

def _atomic_write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)

def _atomic_copy(src, dst):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)

def _copy_if_needed(src_path, dst_path):
    if not dst_path.exists() or dst_path.stat().st_size != src_path.stat().st_size:
        t0 = time.perf_counter()
        print(f"Copying {src_path} -> {dst_path} ({src_path.stat().st_size / 1e9:.2f} GB)...")
        _atomic_copy(src_path, dst_path)
        print(f"Copied in {time.perf_counter() - t0:.1f}s")

def _is_valid_json(path, required_keys=None):
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if required_keys:
            return isinstance(data, dict) and all(k in data for k in required_keys)
        return True
    except Exception:
        return False

def _is_valid_pt(path, min_bytes=5_000_000):
    p = Path(path)
    return p.exists() and p.stat().st_size >= min_bytes and zipfile.is_zipfile(p)

def _is_valid_db(path, min_games=1):
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        ok = conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        ng = int(conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]) if ok else 0
        conn.close()
        return ok and ng >= min_games
    except Exception:
        return False

def _is_valid_eval_json(path, expected_eps):
    p = Path(path)
    if not _is_valid_json(p, required_keys=["episodes"]):
        return False
    try:
        eps = json.loads(p.read_text(encoding="utf-8")).get("episodes", [])
        return isinstance(eps, list) and len(eps) >= expected_eps
    except Exception:
        return False

def _hydrate_from_input(filename, dst_path, validator):
    dst = Path(dst_path)
    if validator(dst):
        return True
    for cand in _find_all([filename], roots=[INPUT_ROOT]):
        if validator(cand):
            print(f"[RESUME-HYDRATE] Restoring verified {filename} from {cand} -> {dst}", flush=True)
            _atomic_copy(cand, dst)
            return True
    return False

def _remaining_safe_hours(ceiling_h=11.3):
    return ceiling_h - (time.time() - SESSION_T0) / 3600.0

dbs = _find_all(["warmup_v3_3_kaggle.db"])
splits = _find_all(["split_v3_3.json"])
assert dbs, "warmup_v3_3_kaggle.db nao encontrado!"
LOCAL_WU_DB = Path("/tmp/warmup_v3_3_kaggle.db")
_copy_if_needed(dbs[0], LOCAL_WU_DB)
split_path = splits[0] if splits else None

# Strictly 100% BESO-free init checkpoint (v5.5 Gen 12 last: S1-S6 +0.5710, MAE=0.0659, 4/10 BESO wins)
init_cands = _find_all(["v55_gen12_last.pt", "v55_gen12_best.pt"])
assert init_cands, "v55_gen12_last.pt nao encontrado! Anexe 'gustavomello9600/alphabuilder-v5-5-path-a-gen11-12'."
INIT_CKPT = init_cands[0]

prior_db_specs = [
    ("selfplay_v53_phys_boot.db", Path("/tmp/selfplay_v53_phys_boot.db")),
    ("selfplay_v54_gen9.db", Path("/tmp/selfplay_v54_gen9.db")),
    ("selfplay_v54_gen10.db", Path("/tmp/selfplay_v54_gen10.db")),
    ("selfplay_v55_gen11.db", Path("/tmp/selfplay_v55_gen11.db")),
    ("selfplay_v55_gen12.db", Path("/tmp/selfplay_v55_gen12.db")),
]
PRIOR_SP_DBS = []
for fname, dst in prior_db_specs:
    cands = _find_all([fname])
    if cands:
        _copy_if_needed(cands[0], dst)
        PRIOR_SP_DBS.append(dst)
assert len(PRIOR_SP_DBS) >= 2, f"Esperados bancos selfplay v5.5/v5.4/v5.3, encontrados: {PRIOR_SP_DBS}"

print(f"100% BESO-Free Init Checkpoint: {INIT_CKPT}")
print(f"100% BESO-Free Prior Replay DBs ({len(PRIOR_SP_DBS)}): {[p.name for p in PRIOR_SP_DBS]}")

from alphabuilder.src.logic.mcts.engine import build_state_tensor
from alphabuilder.src.logic.selfplay import merge_selfplay_dbs
from alphabuilder.src.logic.selfplay.p2_control import (
    compute_blueprint_growth_fields,
    measure_blueprint_truss_quality,
)
from alphabuilder.src.logic.selfplay.runner import create_empty_state
from alphabuilder.src.logic.selfplay.scenarios_stage6 import build_ood_benchmark_scenarios
from alphabuilder.src.logic.storage import deserialize_array
from alphabuilder.src.neural.inference import AlphaBuilderInference
from scripts.evaluate_inference_scenarios import RESOLUTION, SCENARIOS

def _diagnose_step0_neural_bp(ckpt_path, label):
    wrapper = AlphaBuilderInference(str(ckpt_path), device="cuda")
    rows = []
    for suite_name, sc_list in (("S1-S6", list(SCENARIOS)), ("OOD", build_ood_benchmark_scenarios())):
        for sc in sc_list:
            res = tuple(sc.get("resolution", RESOLUTION))
            st = create_empty_state(
                res, sc["load_config"], bc_type=sc["bc_type"],
                bc_masks=sc.get("bc_masks"), forces=sc.get("forces"), domain_mask=sc.get("domain_mask"),
            )
            bc_t = (st.bc_masks[0], st.bc_masks[1], st.bc_masks[2])
            f_t = (st.forces[0], st.forces[1], st.forces[2])
            st0 = build_state_tensor(st.density, bc_t, f_t)
            _, _, _, bp_prob = wrapper.predict_with_blueprint(st0, domain_mask=st.domain_mask)
            valid, tgt, core, stats = compute_blueprint_growth_fields(
                bp_prob, bc_t, f_t, sc["load_config"], domain_mask=st.domain_mask,
                adaptive_lean=True, target_max_vol=0.22,
            )
            m_bin = (tgt > 0.0) if (valid and tgt is not None) else (bp_prob >= 0.40)
            hol, iy = measure_blueprint_truss_quality(m_bin)
            handoff_ready = bool(valid and hol >= 0.22 and iy >= 0.26 and int(stats.get("bp_core_voxels", 0)) >= 400)
            rows.append({
                "suite": suite_name,
                "scenario_id": sc["id"],
                "bp_valid": bool(valid),
                "handoff_ready": handoff_ready,
                "bp_vol_pct": round(100.0 * float(m_bin.mean()), 2),
                "bp_hollow_pct": round(100.0 * hol, 1),
                "bp_iy": round(iy, 3),
                "bp_core_voxels": int(stats.get("bp_core_voxels", 0)),
            })
    del wrapper
    torch.cuda.empty_cache()
    n_val = sum(1 for r in rows if r["bp_valid"])
    n_ready = sum(1 for r in rows if r["handoff_ready"])
    summary = {
        "label": label,
        "valid_total": f"{n_val}/{len(rows)}",
        "neural_handoff_ready": f"{n_ready}/{len(rows)}",
        "mean_vol_pct": round(float(np.mean([r["bp_vol_pct"] for r in rows])), 2),
        "mean_hollow_pct": round(float(np.mean([r["bp_hollow_pct"] for r in rows])), 1),
        "mean_iy": round(float(np.mean([r["bp_iy"] for r in rows])), 3),
        "mean_core_voxels": int(round(float(np.mean([r["bp_core_voxels"] for r in rows])))),
        "scenarios": rows,
    }
    print(f"--- [{label}] Step-0 Neural BP: valid={summary['valid_total']} handoff_ready={summary['neural_handoff_ready']} | V={summary['mean_vol_pct']:.2f}% Hol={summary['mean_hollow_pct']:.1f}% Iy={summary['mean_iy']:.3f} core={summary['mean_core_voxels']} ---")
    for r in rows:
        print(f"  {r['scenario_id']:26s} valid={str(r['bp_valid']):5s} ready={str(r['handoff_ready']):5s} V={r['bp_vol_pct']:5.2f}% Hol={r['bp_hollow_pct']:5.1f}% Iy={r['bp_iy']:.3f} core={r['bp_core_voxels']:4d}")
    return summary

def _diagnose_pair_cached(best_ckpt, last_ckpt, tag_prefix, cache_json_path):
    if _hydrate_from_input(cache_json_path.name, cache_json_path, lambda p: _is_valid_json(p, ["best", "last"])):
        cached = json.loads(cache_json_path.read_text(encoding="utf-8"))
        print(f"[RESUME-SKIP] Reusing cached Step-0 Neural BP diagnostic: {cache_json_path.name}", flush=True)
        return cached["best"], cached["last"]
    b_res = _diagnose_step0_neural_bp(best_ckpt, f"{tag_prefix}_best_neural_bp")
    l_res = _diagnose_step0_neural_bp(last_ckpt, f"{tag_prefix}_last_neural_bp")
    _atomic_write_json(cache_json_path, {"best": b_res, "last": l_res})
    return b_res, l_res

def _collect_v56_generation(gen_num, ckpt_path, total_eps, base_seed, out_db_path, audit_json_path):
    has_db = _hydrate_from_input(out_db_path.name, out_db_path, lambda p: _is_valid_db(p, total_eps))
    has_audit = _hydrate_from_input(audit_json_path.name, audit_json_path, lambda p: _is_valid_json(p, ["games", "bp_source_used_counts"]))
    if has_db and has_audit:
        summary = json.loads(audit_json_path.read_text(encoding="utf-8"))
        print(f"[RESUME-SKIP] Gen {gen_num} collection already verified ({summary.get('games')} games in {out_db_path.name})!", flush=True)
        return summary

    t0 = time.time()
    sdir = WORK_DIR / f"gen{gen_num}_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    n_w = max(1, n_gpus)
    per_w = total_eps // n_w
    rem = total_eps % n_w
    shard_dbs, shard_stats, procs = [], [], []
    offset = 0
    for r in range(n_w):
        cnt = per_w + (1 if r < rem else 0)
        if cnt == 0:
            continue
        sdb = sdir / f"shard_{r}.db"
        sst = sdir / f"stats_{r}.json"
        _hydrate_from_input(f"gen{gen_num}_shard_{r}.db", sdb, lambda p: _is_valid_db(p, 1))
        shard_dbs.append(sdb); shard_stats.append(sst)
        env = os.environ.copy()
        if n_gpus > 0:
            env["CUDA_VISIBLE_DEVICES"] = str(r)
        cmd = [
            sys.executable, "scripts/run_selfplay_pipeline.py",
            "--_worker-shard",
            "--shard-db", str(sdb),
            "--shard-stats", str(sst),
            "--checkpoint", str(ckpt_path),
            "--generation", str(gen_num),
            "--episodes", str(cnt),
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
            "--v55-sync-p1-chords",
            "--v55-close-truss-tournament",
            "--v56-arrival-sync",
            "--forbid-p1-remove",
            "--balanced-family-quota",
            "--balanced-family-mode", "v56",
            "--shard-offset", str(offset),
            "--resume-shard",
            "--seed", str(base_seed + r),
        ]
        offset += cnt
        procs.append(subprocess.Popen(cmd, env=env))
    for p in procs:
        rc = p.wait()
        assert rc == 0, f"Gen {gen_num} worker shard failed with rc={rc}"

    tmp_merged = out_db_path.with_suffix(".db.tmp")
    if tmp_merged.exists():
        tmp_merged.unlink()
    n_g, n_s, n_p = merge_selfplay_dbs(shard_dbs, tmp_merged)
    os.replace(tmp_merged, out_db_path)

    ep_stats = []
    for sst in shard_stats:
        if sst.exists():
            ep_stats.extend(json.loads(sst.read_text(encoding="utf-8")))
    conn = sqlite3.connect(f"file:{out_db_path}?mode=ro", uri=True)
    p1_hols, p1_iys, p1_vols, p2_0_cs = [], [], [], []
    for (d_b, v_f, c_f) in conn.execute('''
        SELECT s.density_blob, s.volume_fraction, s.compliance_fem
        FROM game_steps s
        JOIN (SELECT game_id, MIN(step) AS fs FROM game_steps WHERE phase='REFINEMENT' GROUP BY game_id) m
          ON s.game_id = m.game_id AND s.step = m.fs
        WHERE s.is_connected = 1
    ''').fetchall():
        hol, iy = measure_blueprint_truss_quality(deserialize_array(d_b) > 0.5)
        p1_hols.append(hol); p1_iys.append(iy); p1_vols.append(float(v_f))
        if c_f is not None:
            p2_0_cs.append(float(c_f))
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
    conn_eps = [s for s in ep_stats if s.get("connected_final")]
    src_counts = dict(Counter(s.get("bp_p1_source_used", "none") for s in ep_stats))
    fam_counts = dict(Counter(s.get("family", "unknown") for s in ep_stats))
    closure_tried_tot = sum(int(s.get("v55_closure_tried", 0)) for s in ep_stats)
    closure_wins_tot = sum(int(s.get("v55_closure_wins", 0)) for s in ep_stats)
    summary = {
        "generation": gen_num,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "games": int(n_g), "steps": int(n_s), "fem_probes": int(n_p),
        "bp_source_used_counts": src_counts,
        "family_counts": fam_counts,
        "connected_rate": round(len(conn_eps) / max(1, len(ep_stats)), 4),
        "p1_connect_mean_volume_pct": round(100.0 * float(np.mean(p1_vols)), 2) if p1_vols else None,
        "p1_connect_mean_hollow_pct": round(100.0 * float(np.mean(p1_hols)), 2) if p1_hols else None,
        "p1_connect_mean_iy": round(float(np.mean(p1_iys)), 4) if p1_iys else None,
        "p2_start_low_c_lt10k_rate": round(sum(1 for c in p2_0_cs if c < 10000.0) / max(1, len(p2_0_cs)), 4) if p2_0_cs else None,
        "v55_closure_tried_total": int(closure_tried_tot),
        "v55_closure_wins_total": int(closure_wins_tot),
        "final_mean_score_connected": round(float(np.mean([s["final_score"] for s in conn_eps])), 4) if conn_eps else None,
        "final_mean_volume_connected_pct": round(100.0 * float(np.mean([s["final_volume"] for s in conn_eps])), 2) if conn_eps else None,
        "final_mean_hollow_connected_pct": round(100.0 * float(np.mean(fin_hols)), 2) if fin_hols else None,
        "final_hollow_ge25_rate": round(sum(1 for h in fin_hols if h >= 0.25) / max(1, len(fin_hols)), 4) if fin_hols else None,
        "final_mean_iy_connected": round(float(np.mean(fin_iys)), 4) if fin_iys else None,
    }
    _atomic_write_json(audit_json_path, {**summary, "episodes": ep_stats})
    print(f"Gen {gen_num} Collection Audit (v5.6):")
    print(json.dumps(summary, indent=2))
    return summary

def _train_generation(gen_num, init_ckpt, sp_dbs, out_dir, best_dst, last_dst, metrics_dst, lr, sp_frac, min_samples, bp_q, bp_min_r, bp_max_v, bp_lr_mult, bp_min_hol, pol_min_hol, p1_pol_min_hol, seed, target_epochs=6):
    has_best = _hydrate_from_input(best_dst.name, best_dst, _is_valid_pt)
    has_last = _hydrate_from_input(last_dst.name, last_dst, _is_valid_pt)
    has_met = _hydrate_from_input(metrics_dst.name, metrics_dst, lambda p: _is_valid_json(p) and len(json.loads(p.read_text(encoding="utf-8"))) >= target_epochs)
    if has_best and has_last and has_met:
        hist = json.loads(metrics_dst.read_text(encoding="utf-8"))
        best_ep = min(hist, key=lambda r: r["combined_val_loss"])["epoch"] if hist else 1
        print(f"[RESUME-SKIP] Gen {gen_num} training already verified ({len(hist)}/{target_epochs} epochs, best_ep={best_ep})!", flush=True)
        return best_ep, hist

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={n_gpus}", "scripts/train_selfplay_step.py"] if n_gpus > 1 else [sys.executable, "scripts/train_selfplay_step.py"]
    cmd.extend([
        "--init-checkpoint", str(init_ckpt),
        "--selfplay-dbs", ",".join(str(p) for p in sp_dbs),
        "--warmup-db", str(LOCAL_WU_DB),
        "--out-dir", str(out_dir),
        "--epochs", str(target_epochs),
        "--batch-size", "24",
        "--lr", str(lr),
        "--selfplay-fraction", str(sp_frac),
        "--min-epoch-samples", str(min_samples),
        "--lambda-policy", "1.0",
        "--lambda-value", "2.5",
        "--lambda-bp", "0.55",
        "--lambda-log-c", "0.50",
        "--lambda-op", "0.35",
        "--huber-beta", "0.05",
        "--lambda-pair", "2.0",
        "--pair-batch-size", "16",
        "--sed-input-prob", "0.50",
        "--allow-p1-remove",
        "--wu-bp-strategies", "NONE",
        "--enable-sp-blueprint",
        "--sp-bp-top-quantile", str(bp_q),
        "--sp-bp-min-reward", str(bp_min_r),
        "--sp-bp-max-volume", str(bp_max_v),
        "--sp-bp-min-hollow", str(bp_min_hol),
        "--sp-policy-min-hollow", str(pol_min_hol),
        "--sp-p1-policy-min-hollow", str(p1_pol_min_hol),
        "--sp-require-multisup",
        "--bp-empty-aux-prob", "0.50",
        "--lambda-bp-empty", "0.80",
        "--bp-head-lr-mult", str(bp_lr_mult),
        "--eval-bp-empty",
        "--resume",
        "--seed", str(seed),
    ])
    if split_path is not None:
        cmd.extend(["--split-json", str(split_path)])
    print(f"Gen {gen_num} Training:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    _atomic_copy(out_dir / "best_model.pt", best_dst)
    _atomic_copy(out_dir / "last_model.pt", last_dst)
    _atomic_copy(out_dir / "train_metrics.json", metrics_dst)
    hist = json.loads(metrics_dst.read_text(encoding="utf-8"))
    best_ep = min(hist, key=lambda r: r["combined_val_loss"])["epoch"] if hist else 1
    print(f"Gen {gen_num} Training DONE in {(time.time() - t0)/60:.1f} min | best_ep={best_ep}")
    for rec in hist:
        vp = rec.get("val_pair") or {}
        vsp = rec.get("val_selfplay") or {}
        print(
            f"  Ep {rec['epoch']}: Comb={rec['combined_val_loss']:.4f} | "
            f"ValSP_pol={(vsp.get('policy_loss') or 0):.4f} MAE={(vsp.get('value_mae') or 0):.4f} "
            f"SP_BP={(vsp.get('blueprint_dice') or 0):.3f} SP_BP0={(vsp.get('bp0_dice') or 0):.3f} | "
            f"ValPair_Acc={(vp.get('pair_rank_acc') or 0)*100:.1f}% (Sib={(vp.get('pair_sibling_rank_acc') or 0)*100:.1f}%)"
        )
    return best_ep, hist

def _run_eval_pair(ckpt_path, tag):
    ext_j = OUT_DIR / f"eval_{tag}_extended.json"
    ood_j = OUT_DIR / f"eval_{tag}_ood.json"
    ext_db = OUT_DIR / f"eval_{tag}_ext.db"
    ood_db = OUT_DIR / f"eval_{tag}_ood.db"
    need_ext = not _hydrate_from_input(ext_j.name, ext_j, lambda p: _is_valid_eval_json(p, 6))
    need_ood = not _hydrate_from_input(ood_j.name, ood_j, lambda p: _is_valid_eval_json(p, 4))
    if not need_ext and not need_ood:
        print(f"[RESUME-SKIP] Eval {tag} (S1-S6 + OOD) already verified -> skipping!", flush=True)
        return ext_j, ood_j

    cmd_ext = [
        sys.executable, "scripts/evaluate_inference_scenarios.py",
        "--checkpoint", str(ckpt_path),
        "--prefix", f"{tag}_ext", "--checkpoint-version", f"{tag}-ext",
        "--db-path", str(ext_db), "--json-out", str(ext_j),
        "--device", "cuda", "--num-simulations", "160",
        "--max-phase1-steps", "80", "--max-phase2-steps", "96",
        "--suite", "canonical", "--fem-backend", "fast_amg",
        "--p2-stepped-batch", "--v45-mcts",
    ]
    cmd_ood = [
        sys.executable, "scripts/evaluate_inference_scenarios.py",
        "--checkpoint", str(ckpt_path),
        "--prefix", f"{tag}_ood", "--checkpoint-version", f"{tag}-ood",
        "--db-path", str(ood_db), "--json-out", str(ood_j),
        "--device", "cuda", "--num-simulations", "160",
        "--max-phase1-steps", "80", "--max-phase2-steps", "96",
        "--suite", "ood", "--fem-backend", "fast_amg",
        "--p2-stepped-batch", "--v45-mcts",
    ]
    if need_ext and need_ood and n_gpus >= 2:
        env0 = os.environ.copy(); env0["CUDA_VISIBLE_DEVICES"] = "0"
        env1 = os.environ.copy(); env1["CUDA_VISIBLE_DEVICES"] = "1"
        p0 = subprocess.Popen(cmd_ext, env=env0)
        p1 = subprocess.Popen(cmd_ood, env=env1)
        rc0, rc1 = p0.wait(), p1.wait()
        assert rc0 == 0 and rc1 == 0, f"Eval {tag} failed: rc_ext={rc0}, rc_ood={rc1}"
    else:
        if need_ext:
            subprocess.run(cmd_ext, check=True)
        if need_ood:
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
"""

    cell4 = r"""print("=" * 72)
print("GENERATION 13 (v5.6): 36 Bottleneck-Focused Episodes")
print("  (Multi-Support Fix + Arrival Sync Gate + 1-Step Bridge + P1/Multisup Hygiene)")
print("=" * 72)

GEN13_DB = OUT_DIR / "selfplay_v56_gen13.db"
g13_collect = _collect_v56_generation(
    gen_num=13,
    ckpt_path=INIT_CKPT,
    total_eps=36,
    base_seed=5613,
    out_db_path=GEN13_DB,
    audit_json_path=OUT_DIR / "gen13_collection_audit.json",
)

GEN13_BEST = OUT_DIR / "v56_gen13_best.pt"
GEN13_LAST = OUT_DIR / "v56_gen13_last.pt"
g13_best_ep, _ = _train_generation(
    gen_num=13,
    init_ckpt=INIT_CKPT,
    sp_dbs=PRIOR_SP_DBS + [GEN13_DB],
    out_dir=WORK_DIR / "gen13_train",
    best_dst=GEN13_BEST,
    last_dst=GEN13_LAST,
    metrics_dst=OUT_DIR / "v56_gen13_train_metrics.json",
    lr="1.8e-5",
    sp_frac=0.78,
    min_samples=18000,
    bp_q=0.70,
    bp_min_r=0.40,
    bp_max_v=0.155,
    bp_lr_mult=3.0,
    bp_min_hol=0.25,
    pol_min_hol=0.22,
    p1_pol_min_hol=0.22,
    seed=5613,
)

g13_bp_best, g13_bp_last = _diagnose_pair_cached(
    GEN13_BEST, GEN13_LAST, "POST_GEN13", OUT_DIR / "gen13_post_neural_bp_diagnostic.json"
)

GEN13_ACTIVE = GEN13_BEST if g13_best_ep >= 2 else GEN13_LAST
print(f"Evaluating Gen 13 champion ({GEN13_ACTIVE.name}, best_ep={g13_best_ep}) under 100% unchanged v4.5 inference...")
g13_ext_j, g13_ood_j = _run_eval_pair(GEN13_ACTIVE, "v56_gen13")
g13_ext_s = _summ(g13_ext_j)
g13_ood_s = _summ(g13_ood_j)
g13_combo = round(0.5 * g13_ext_s["score"] + 0.5 * g13_ood_s["score"], 4)
print(
    f"[GEN 13 PURE INFERENCE] S1-S6: {g13_ext_s['score']:+.4f} ({g13_ext_s['compliance']:.1f}, V={g13_ext_s['volume_pct']:.2f}%, "
    f"Hol={g13_ext_s['hollow_pct']:.1f}%, Iy={g13_ext_s['inertia_y']:.3f}, MAE={g13_ext_s['value_mae']}, Conn={g13_ext_s['conn']}/6) | "
    f"OOD: {g13_ood_s['score']:+.4f} ({g13_ood_s['compliance']:.1f}, Hol={g13_ood_s['hollow_pct']:.1f}%, Conn={g13_ood_s['conn']}/4) | Combo: {g13_combo:+.4f}"
)

_atomic_write_json(OUT_DIR / "v56_gen13_summary.json", {
    "method": "v5.6 Path A Gen 13 (100% BESO-Free Multi-Support Fix + Arrival Sync + 1-Step Bridge + P1 Hygiene + P1 Train-Only No-Remove)",
    "elapsed_min": round((time.time() - SESSION_T0) / 60.0, 2),
    "best_epoch": int(g13_best_ep),
    "eval_ckpt": GEN13_ACTIVE.name,
    "collection": g13_collect,
    "post_bp_handoff_ready_best": g13_bp_best["neural_handoff_ready"],
    "post_bp_handoff_ready_last": g13_bp_last["neural_handoff_ready"],
    "ext": g13_ext_s, "ood": g13_ood_s, "combo": g13_combo,
})

# Evaluate best_ep checkpoint too when best_ep != last (e.g. ep 1 vs ep 6)
g13_alt_block = None
if g13_best_ep < 6 and _remaining_safe_hours(11.3) >= 1.25:
    g13_alt_ckpt = GEN13_BEST if GEN13_ACTIVE == GEN13_LAST else GEN13_LAST
    print(f"Evaluating Gen 13 alt ({g13_alt_ckpt.name}, best_ep={g13_best_ep}) under 100% unchanged v4.5 inference...")
    a13_ext_j, a13_ood_j = _run_eval_pair(g13_alt_ckpt, "v56_gen13_alt")
    a13_ext_s = _summ(a13_ext_j); a13_ood_s = _summ(a13_ood_j)
    a13_combo = round(0.5 * a13_ext_s["score"] + 0.5 * a13_ood_s["score"], 4)
    g13_alt_block = {"ckpt": g13_alt_ckpt.name, "ext": a13_ext_s, "ood": a13_ood_s, "combo": a13_combo}
    print(f"[GEN 13 ALT {g13_alt_ckpt.name}] S1-S6: {a13_ext_s['score']:+.4f} | OOD: {a13_ood_s['score']:+.4f} | Combo: {a13_combo:+.4f}")
    if a13_combo > g13_combo:
        print(f"[PROMOTE] Gen 13 ALT ({g13_alt_ckpt.name}) beats primary -> using for Gen 14!")
        GEN13_ACTIVE = g13_alt_ckpt

def _auto_upload_generation_snapshot(gen_num, files):
    \"\"\"Best-effort auto-upload of completed generation artifacts to a private Kaggle Dataset so progress is never lost on quota/timeout.\"\"\"
    ds_slug = os.environ.get("AB_AUTO_DATASET_ID", f"gustavomello9600/alphabuilder-v56-gen{gen_num}-ckpt")
    snap_dir = WORK_DIR / f"upload_snap_gen{gen_num}"
    try:
        if snap_dir.exists():
            shutil.rmtree(snap_dir)
        snap_dir.mkdir(parents=True, exist_ok=True)
        copied = []
        for f in files:
            fp = Path(f)
            if fp.exists() and fp.stat().st_size > 0:
                _atomic_copy(fp, snap_dir / fp.name)
                copied.append(fp.name)
        if not copied:
            print(f"[AUTO-UPLOAD Gen {gen_num}] No files to upload.")
            return
        meta = {
            "title": ds_slug.split("/")[-1],
            "id": ds_slug,
            "licenses": [{"name": "other"}],
        }
        (snap_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        # Try version update first; fall back to create if dataset doesn't exist yet.
        r = subprocess.run(
            ["kaggle", "datasets", "version", "-p", str(snap_dir), "-m", f"Auto-snapshot Gen {gen_num}", "--dir-mode", "zip"],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            r2 = subprocess.run(
                ["kaggle", "datasets", "create", "-p", str(snap_dir), "--dir-mode", "zip"],
                capture_output=True, text=True,
            )
            if r2.returncode == 0:
                print(f"[AUTO-UPLOAD Gen {gen_num}] CREATED dataset {ds_slug} with {len(copied)} files!", flush=True)
            else:
                print(f"[AUTO-UPLOAD Gen {gen_num}] WARNING: create failed ({r2.stderr[:240]}); local files remain safe in /kaggle/working.", flush=True)
        else:
            print(f"[AUTO-UPLOAD Gen {gen_num}] UPDATED dataset {ds_slug} with {len(copied)} files!", flush=True)
    except Exception as exc:
        print(f"[AUTO-UPLOAD Gen {gen_num}] WARNING: {type(exc).__name__}: {exc}", flush=True)

_auto_upload_generation_snapshot(13, [
    GEN13_DB, GEN13_BEST, GEN13_LAST,
    OUT_DIR / "gen13_collection_audit.json",
    OUT_DIR / "v56_gen13_train_metrics.json",
    OUT_DIR / "gen13_post_neural_bp_diagnostic.json",
    OUT_DIR / "eval_v56_gen13_extended.json",
    OUT_DIR / "eval_v56_gen13_ood.json",
    OUT_DIR / "eval_v56_gen13_alt_extended.json",
    OUT_DIR / "eval_v56_gen13_alt_ood.json",
    OUT_DIR / "v56_gen13_summary.json",
])
"""

    cell5 = r"""remaining_h = _remaining_safe_hours(11.3)
print("=" * 72)
print(f"GENERATION 14 WALL-CLOCK CHECK: elapsed={(time.time()-SESSION_T0)/3600:.2f}h | safe_remaining={remaining_h:.2f}h")
print("=" * 72)

g14_block = None
g14_error = None
try:
    GEN14_DB = OUT_DIR / "selfplay_v56_gen14.db"
    GEN14_AUDIT = OUT_DIR / "gen14_collection_audit.json"
    GEN14_BEST = OUT_DIR / "v56_gen14_best.pt"
    GEN14_LAST = OUT_DIR / "v56_gen14_last.pt"
    GEN14_MET = OUT_DIR / "v56_gen14_train_metrics.json"

    g14_pre_done = _hydrate_from_input(GEN14_DB.name, GEN14_DB, lambda p: _is_valid_db(p, 12)) and _hydrate_from_input(GEN14_AUDIT.name, GEN14_AUDIT, lambda p: _is_valid_json(p, ["games"]))
    if g14_pre_done or remaining_h >= 2.6:
        g14_eps = 36 if (g14_pre_done or remaining_h >= 6.0) else (24 if remaining_h >= 4.0 else 12)
        print(f"Launching GENERATION 14 ({g14_eps} v5.6 balanced episodes, neural_or_physics -> majority neural Option 2!)")
        g14_collect = _collect_v56_generation(
            gen_num=14,
            ckpt_path=GEN13_ACTIVE,
            total_eps=g14_eps,
            base_seed=5614,
            out_db_path=GEN14_DB,
            audit_json_path=GEN14_AUDIT,
        )

        rem_before_train = _remaining_safe_hours(11.3)
        g14_train_done = _is_valid_pt(GEN14_BEST) and _is_valid_pt(GEN14_LAST) and _is_valid_json(GEN14_MET)
        if g14_train_done or rem_before_train >= 1.35:
            g14_best_ep, _ = _train_generation(
                gen_num=14,
                init_ckpt=GEN13_ACTIVE,
                sp_dbs=PRIOR_SP_DBS + [GEN13_DB, GEN14_DB],
                out_dir=WORK_DIR / "gen14_train",
                best_dst=GEN14_BEST,
                last_dst=GEN14_LAST,
                metrics_dst=GEN14_MET,
                lr="1.5e-5",
                sp_frac=0.80,
                min_samples=20000,
                bp_q=0.65,
                bp_min_r=0.45,
                bp_max_v=0.15,
                bp_lr_mult=2.5,
                bp_min_hol=0.25,
                pol_min_hol=0.22,
                p1_pol_min_hol=0.22,
                seed=5614,
            )

            g14_bp_best, g14_bp_last = _diagnose_pair_cached(
                GEN14_BEST, GEN14_LAST, "POST_GEN14", OUT_DIR / "gen14_post_neural_bp_diagnostic.json"
            )

            rem_before_eval = _remaining_safe_hours(11.3)
            g14_primary = GEN14_BEST if g14_best_ep >= 2 else GEN14_LAST
            g14_p_ext = g14_p_ood = g14_p_combo = None
            g14_alt_block = None
            if rem_before_eval >= 0.70 or (_is_valid_eval_json(OUT_DIR / "eval_v56_gen14_primary_extended.json", 6) and _is_valid_eval_json(OUT_DIR / "eval_v56_gen14_primary_ood.json", 4)):
                g14_ext_j, g14_ood_j = _run_eval_pair(g14_primary, "v56_gen14_primary")
                g14_p_ext = _summ(g14_ext_j)
                g14_p_ood = _summ(g14_ood_j)
                g14_p_combo = round(0.5 * g14_p_ext["score"] + 0.5 * g14_p_ood["score"], 4)

                rem_after_p = _remaining_safe_hours(11.3)
                if g14_best_ep < 6 and rem_after_p >= 1.00:
                    alt_ckpt = GEN14_LAST if g14_primary == GEN14_BEST else GEN14_BEST
                    print(f"Remaining {rem_after_p:.2f}h >= 1.00h -> also evaluating {alt_ckpt.name}...")
                    a_ext_j, a_ood_j = _run_eval_pair(alt_ckpt, "v56_gen14_alt")
                    a_ext = _summ(a_ext_j); a_ood = _summ(a_ood_j)
                    g14_alt_block = {
                        "ckpt": alt_ckpt.name, "ext": a_ext, "ood": a_ood,
                        "combo": round(0.5 * a_ext["score"] + 0.5 * a_ood["score"], 4),
                    }
            else:
                print(f"[WALL-GUARD] Stopping cleanly before Gen 14 eval (remaining {rem_before_eval:.2f}h < 0.70h) -> Gen 14 weights preserved safely!")

            g14_block = {
                "episodes": int(g14_collect.get("games", g14_eps)),
                "best_epoch": int(g14_best_ep),
                "collection": g14_collect,
                "post_bp_handoff_ready_best": g14_bp_best["neural_handoff_ready"],
                "post_bp_handoff_ready_last": g14_bp_last["neural_handoff_ready"],
                "primary_ckpt": g14_primary.name,
                "primary": ({"ext": g14_p_ext, "ood": g14_p_ood, "combo": g14_p_combo} if g14_p_ext else None),
                "alt": g14_alt_block,
            }
        else:
            print(f"[WALL-GUARD] Stopping cleanly after Gen 14 collection (remaining {rem_before_train:.2f}h < 1.35h) -> selfplay_v56_gen14.db preserved safely!")
            g14_block = {
                "episodes": int(g14_collect.get("games", g14_eps)),
                "collection": g14_collect,
                "status": "collected_only_wall_guard",
            }
    else:
        print(f"[WALL-GUARD] Skipping Gen 14 safely (remaining {remaining_h:.2f}h < 2.6h) -> all Gen 13 artifacts preserved!")
except Exception as exc:
    g14_error = f"{type(exc).__name__}: {exc}"
    print(f"[SAFE-EXIT] Gen 14 interrupted cleanly ({g14_error}) -> preserving ALL completed Gen 13 & partial Gen 14 files!")
    traceback.print_exc()

final_summary = {
    "method": "v5.6 Path A Gen 13-14 (100% BESO-Free Multi-Support Fix + Arrival Sync + 1-Step Bridge + P1 Hygiene)",
    "total_wall_min": round((time.time() - SESSION_T0) / 60.0, 2),
    "target_beso3d_pareto": {"ext_score": 0.6235, "ext_C": 299.0, "ext_V_pct": 11.03, "ext_hollow_pct": 60.8, "ood_score": 0.6128, "combo": 0.6182},
    "baseline_v55_gen12_primary": {"ext_score": 0.5710, "ext_C": 363.1, "ext_V_pct": 12.16, "ext_hollow_pct": 33.05, "ood_score": 0.4884, "combo": 0.5297},
    "baseline_v55_gen12_alt": {"ext_score": 0.5469, "ext_C": 402.4, "ext_V_pct": 12.04, "ext_hollow_pct": 26.03, "ood_score": 0.5336, "combo": 0.5403},
    "gen13": {
        "best_epoch": int(g13_best_ep),
        "eval_ckpt": GEN13_ACTIVE.name,
        "collection": g13_collect,
        "post_bp_handoff_ready_best": g13_bp_best["neural_handoff_ready"],
        "post_bp_handoff_ready_last": g13_bp_last["neural_handoff_ready"],
        "ext": g13_ext_s, "ood": g13_ood_s, "combo": g13_combo,
    },
    "gen14": g14_block,
    "gen14_error": g14_error,
}
_atomic_write_json(OUT_DIR / "v56_gen13_14_summary.json", final_summary)

print("=" * 72)
print(f"FINAL v5.6 PATH A (100% BESO-FREE) VERDICT ({final_summary['total_wall_min']:.1f} min total)")
print("=" * 72)
print("BESO 3D Pareto (target)  | S1-S6: +0.6235 (299.0, V=11.03%, Hol=60.8%) | OOD: +0.6128 | Combo: +0.6182")
print(f"v5.6 Gen13 ({GEN13_ACTIVE.name:14s}) | S1-S6: {g13_ext_s['score']:+.4f} ({g13_ext_s['compliance']:.1f}, V={g13_ext_s['volume_pct']:.2f}%, Hol={g13_ext_s['hollow_pct']:.1f}%, MAE={g13_ext_s['value_mae']}) | OOD: {g13_ood_s['score']:+.4f} (Hol={g13_ood_s['hollow_pct']:.1f}%) | Combo: {g13_combo:+.4f}")
if g14_block and g14_block.get("primary"):
    pe, po = g14_block["primary"]["ext"], g14_block["primary"]["ood"]
    print(f"v5.6 Gen14 ({g14_block['primary_ckpt']:14s}) | S1-S6: {pe['score']:+.4f} ({pe['compliance']:.1f}, V={pe['volume_pct']:.2f}%, Hol={pe['hollow_pct']:.1f}%, MAE={pe['value_mae']}) | OOD: {po['score']:+.4f} (Hol={po['hollow_pct']:.1f}%) | Combo: {g14_block['primary']['combo']:+.4f}")
    if g14_block.get("alt"):
        ae, ao = g14_block["alt"]["ext"], g14_block["alt"]["ood"]
        print(f"v5.6 Gen14 ({g14_block['alt']['ckpt']:14s}) | S1-S6: {ae['score']:+.4f} ({ae['compliance']:.1f}, V={ae['volume_pct']:.2f}%, Hol={ae['hollow_pct']:.1f}%, MAE={ae['value_mae']}) | OOD: {ao['score']:+.4f} (Hol={ao['hollow_pct']:.1f}%) | Combo: {g14_block['alt']['combo']:+.4f}")
"""

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# AlphaBuilder v5.6 Caminho A (`Gen 13 → Gen 14`) — Correção Multi-Apoio (D10.2) + Arrival Sync + Higiene Fase 1 (100% Livre de BESO 3D)\n",
                "\n",
                "**Regras absolutas:** **0% BESO 3D** em toda a linhagem, **0% novas heurísticas na inferência** (`evaluate_inference_scenarios.py --v45-mcts`), e **Suíte Cega `T1–T6` congelada em Git antes desta run e 100% intocada**.\n",
                "\n",
                "- **Ataque direto aos 3 gargalos residuais da Gen 12 (`S1–S6 +0,5710`, `Combo +0,5403`, 5/10 vitórias):**\n",
                "  1. Correção física de conectividade multi-apoio (`BRIDGE_MBB` e `DUAL_PAD_CLAMP` exigem todos os grupos de apoio conectados, eliminando a meia-ponte em `G2` e o banzo único em `G1`).\n",
                "  2. `--v56-arrival-sync`: sincronização por distância real até a carga com freio de halo na Fase 1 (curando chegada precoce em `S2`/`S3`) + ponte mais curta em 1 passo no torneio da Fase 2.\n",
                "  3. `--sp-p1-policy-min-hollow 0.22 --sp-require-multisup` + quota `v56` (2× `full_clamp_asym`, 2× `rail_xy_asym`, 2× `bridge_mbb`).\n",
            ],
        },
        *[{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in src.splitlines()]} for src in (cell1, cell2, cell3, cell4, cell5)],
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
    staged_nb = STAGE_DIR / "alphabuilder-v5-6-path-a-gen13-14.ipynb"
    staged_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    meta = {
        "id": "gustavomello9600/alphabuilder-v5-6-path-a-gen13-14",
        "title": "alphabuilder-v5-6-path-a-gen13-14",
        "code_file": "alphabuilder-v5-6-path-a-gen13-14.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": ["gustavomello9600/alphabuilder-v3-3-warmup-4k"],
        "competition_sources": [],
        "kernel_sources": [
            "gustavomello9600/alphabuilder-v5-5-path-a-gen11-12",
            "gustavomello9600/alphabuilder-v5-4-path-a-gen9-10",
            "gustavomello9600/alphabuilder-v5-3-path-a-phys-bootstrap",
        ],
        "model_sources": [],
    }
    meta_path = STAGE_DIR / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return TRACKED_NB_PATH, staged_nb, meta_path


if __name__ == "__main__":
    p1, p2, p3 = build()
    print(f"Built v5.6 Gen 13-14 crash-proof notebook:\n  tracked : {p1}\n  staged  : {p2}\n  metadata: {p3}")

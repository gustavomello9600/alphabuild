#!/usr/bin/env python3
"""
Export the BESO 3D Pareto benchmark geometries (`data/analysis/beso3d_geometries.npz` +
`data/analysis/beso3d_benchmark_results.json`) into a portable AlphaBuilder Studio v4
read-only-ready `selfplay` SQLite database (`games` + `game_steps`).

Purpose:
  Allows opening BESO 3D Pareto (`S1-S6`, `G1-G4`) natively in AlphaBuilder Studio's
  Inspector and synchronized A/B Comparator (`CompareView`, Slot B) side by side with
  AlphaBuild evaluation `.db` files (Slot A) — with exact 3D mesh, boundary conditions,
  force vectors, keepout boxes (`G3`), and verified v3.3 reward/compliance/volume telemetry.

  Strictly a visualization/evaluation showcase exporter (100% read-only on benchmark
  artifacts; never used in training or self-play collection).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphabuilder.src.logic.harvest.generators import generate_bc_masks, get_load_region_bounds
from alphabuilder.src.logic.selfplay.scenarios_stage6 import build_ood_benchmark_scenarios
from alphabuilder.src.logic.selfplay.storage import GameInfo, initialize_selfplay_db, save_game
from alphabuilder.src.logic.storage import serialize_array

CANONICAL_SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "S1_cantilever_long_center",
        "bc_type": "FULL_CLAMP",
        "resolution": (64, 32, 8),
        "load_config": {"x": 63, "y": 16, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"},
    },
    {
        "id": "S2_cantilever_tip_bottom",
        "bc_type": "FULL_CLAMP",
        "resolution": (64, 32, 8),
        "load_config": {"x": 63, "y": 6, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"},
    },
    {
        "id": "S3_cantilever_midspan_top",
        "bc_type": "FULL_CLAMP",
        "resolution": (64, 32, 8),
        "load_config": {"x": 44, "y": 24, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"},
    },
    {
        "id": "S4_rail_xy_center",
        "bc_type": "RAIL_XY",
        "resolution": (64, 32, 8),
        "load_config": {"x": 58, "y": 16, "z_start": 3, "z_end": 5, "bc_type": "RAIL_XY"},
    },
    {
        "id": "S5_rail_xy_3d_eccentric",
        "bc_type": "RAIL_XY",
        "resolution": (64, 32, 8),
        "load_config": {"x": 52, "y": 11, "z_start": 1, "z_end": 3, "bc_type": "RAIL_XY"},
    },
    {
        "id": "S6_short_deep_clamp",
        "bc_type": "FULL_CLAMP",
        "resolution": (64, 32, 8),
        "load_config": {"x": 36, "y": 16, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"},
    },
]


def _scenario_spec_map() -> Dict[str, Dict[str, Any]]:
    specs: Dict[str, Dict[str, Any]] = {}
    for sc in CANONICAL_SCENARIOS:
        res = tuple(int(v) for v in sc["resolution"])
        mx, my, mz = generate_bc_masks(res, sc["bc_type"])
        bc_masks = np.stack([mx, my, mz], axis=0).astype(np.float32)
        forces = np.zeros((3, *res), dtype=np.float32)
        lx, y0, y1, z0, z1 = get_load_region_bounds(res, sc["load_config"])
        forces[1, lx, y0:y1, z0:z1] = -1.0
        specs[sc["id"]] = {
            "id": sc["id"],
            "bc_type": sc["bc_type"],
            "resolution": res,
            "load_config": dict(sc["load_config"]),
            "bc_masks": bc_masks,
            "forces": forces,
            "domain_mask": None,
        }
    for sc in build_ood_benchmark_scenarios():
        specs[sc["id"]] = {
            "id": sc["id"],
            "bc_type": sc["bc_type"],
            "resolution": tuple(int(v) for v in sc["resolution"]),
            "load_config": dict(sc["load_config"]),
            "bc_masks": np.asarray(sc["bc_masks"], dtype=np.float32),
            "forces": np.asarray(sc["forces"], dtype=np.float32),
            "domain_mask": (
                np.asarray(sc["domain_mask"], dtype=np.float32)
                if sc.get("domain_mask") is not None
                else None
            ),
        }
    return specs


def export_beso_showcase_db(
    out_db: Path,
    npz_path: Path = REPO_ROOT / "data" / "analysis" / "beso3d_geometries.npz",
    json_path: Path = REPO_ROOT / "data" / "analysis" / "beso3d_benchmark_results.json",
    include_iso_v: bool = False,
) -> Dict[str, Any]:
    """Build a single-file Studio v4 `selfplay` SQLite DB containing BESO 3D benchmark designs."""
    out_db = Path(out_db)
    if out_db.exists():
        out_db.unlink()
    out_db.parent.mkdir(parents=True, exist_ok=True)
    initialize_selfplay_db(out_db)

    bench = json.loads(Path(json_path).read_text(encoding="utf-8"))
    npz = np.load(Path(npz_path))
    spec_map = _scenario_spec_map()

    variants: List[Tuple[str, str, str]] = [("pareto_best", "pareto", "beso3d_pareto")]
    if include_iso_v:
        variants.append(("iso_v", "iso_v", "beso3d_iso_v"))

    exported: List[Dict[str, Any]] = []
    for sc in bench["scenarios"]:
        sid = str(sc["scenario_id"])
        if sid not in spec_map:
            raise KeyError(f"Scenario {sid} missing from canonical/OOD spec map")
        spec = spec_map[sid]
        res = spec["resolution"]
        for json_key, npz_suffix, tag in variants:
            rec = sc.get(json_key)
            arr_key = f"{sid}__{npz_suffix}"
            if rec is None or arr_key not in npz.files:
                continue
            density = (np.asarray(npz[arr_key]) > 0.5).astype(np.float32)
            if tuple(density.shape) != tuple(res):
                raise ValueError(f"Shape mismatch for {arr_key}: {density.shape} vs {res}")

            score = float(rec["total_score"])
            fem_r = float(rec["fem_reward"])
            comp = float(rec["compliance"])
            vol = float(rec["volume_fraction"])
            max_disp = float(rec["max_displacement"])
            is_conn = bool(rec.get("is_connected", True))
            n_isl = int(rec.get("n_islands", 1))
            loose = int(rec.get("loose_voxels", 0))
            isl_pen = float(rec.get("island_penalty", 0.0))
            iters = int(rec.get("iteration", sc.get("iterations_run", 1)))
            game_id = f"{tag}_{sid}"

            save_game(
                out_db,
                GameInfo(
                    game_id=game_id,
                    neural_engine=tag,
                    checkpoint_version=f"beso3d-iter{iters}",
                    bc_masks=spec["bc_masks"],
                    forces=spec["forces"],
                    load_config=spec["load_config"],
                    bc_type=spec["bc_type"],
                    resolution=res,
                    domain_mask=spec["domain_mask"],
                    final_score=score,
                    final_compliance=comp,
                    final_volume=vol,
                    total_steps=1,
                ),
            )

            conn = sqlite3.connect(out_db)
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO game_steps (
                        game_id, step, phase, density_blob, value,
                        n_islands, loose_voxels, is_connected,
                        compliance_fem, max_displacement, island_penalty,
                        volume_fraction, reward_components_json,
                        connected_load_fraction, value_target, final_reward, fem_reward
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        game_id,
                        0,
                        "REFINEMENT",
                        serialize_array(density),
                        score,
                        n_isl,
                        loose,
                        1 if is_conn else 0,
                        comp,
                        max_disp,
                        isl_pen,
                        vol,
                        json.dumps({
                            "source": tag,
                            "iteration": iters,
                            "fem_reward": fem_r,
                            "island_penalty": isl_pen,
                            "total_score": score,
                        }),
                        1.0 if is_conn else 0.0,
                        score,
                        score,
                        fem_r,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

            exported.append({
                "game_id": game_id,
                "scenario_id": sid,
                "variant": tag,
                "resolution": list(res),
                "bc_type": spec["bc_type"],
                "score": round(score, 6),
                "compliance": round(comp, 3),
                "volume_pct": round(vol * 100.0, 2),
                "has_domain_mask": spec["domain_mask"] is not None,
            })

    # Convert WAL to clean portable single-file SQLite DB (no -wal/-shm sidecars)
    conn = sqlite3.connect(out_db)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.execute("PRAGMA journal_mode=DELETE;")
        qc = conn.execute("PRAGMA integrity_check;").fetchone()[0]
        if qc != "ok":
            raise RuntimeError(f"Exported DB integrity check failed: {qc}")
    finally:
        conn.close()

    return {
        "out_db": str(out_db),
        "n_games": len(exported),
        "size_bytes": out_db.stat().st_size,
        "games": exported,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export BESO 3D Pareto geometries into a Studio v4 selfplay SQLite showcase DB."
    )
    parser.add_argument(
        "--out-db",
        type=Path,
        default=REPO_ROOT / "data" / "analysis" / "beso3d_pareto_showcase.db",
        help="Destination SQLite path (default: data/analysis/beso3d_pareto_showcase.db)",
    )
    parser.add_argument(
        "--npz",
        type=Path,
        default=REPO_ROOT / "data" / "analysis" / "beso3d_geometries.npz",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=REPO_ROOT / "data" / "analysis" / "beso3d_benchmark_results.json",
    )
    parser.add_argument(
        "--include-iso-v",
        action="store_true",
        default=False,
        help="Also export the 10 Iso-V BESO designs alongside the 10 Pareto-best designs.",
    )
    args = parser.parse_args()
    summary = export_beso_showcase_db(
        out_db=args.out_db,
        npz_path=args.npz,
        json_path=args.json,
        include_iso_v=args.include_iso_v,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

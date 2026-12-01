#!/usr/bin/env python3
"""
Export verified BESO 3D benchmark solutions across all 10 scenarios (S1..S6 Canonical +
G1..G4 OOD) into a standard AlphaBuilder Studio Self-Play SQLite database.

Populates `games` and `game_steps` (including `bc_masks_blob`, `forces_blob`,
`domain_mask_blob`, `displacement_map_blob`, and `sed_map_blob`) using real FEM solves
(`dolfinx` or `fast_amg`) so AlphaBuilder Studio's Inspector and Compare (A/B) modes
can visualize Structure, Deformation, and Strain lenses side-by-side against MCTS runs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphabuilder.src.logic.harvest.generators import (
    generate_bc_masks,
    get_load_region_bounds,
)
from alphabuilder.src.logic.selfplay import (
    GameInfo,
    initialize_selfplay_db,
    record_step,
    save_game,
    update_game_final,
)
from alphabuilder.src.logic.selfplay.evaluator import evaluate_main_island, resolve_fem_backend
from alphabuilder.src.logic.selfplay.reward import (
    analyze_structure_islands,
    calculate_island_penalty,
    calculate_reward,
)
from alphabuilder.src.logic.selfplay.scenarios_stage6 import build_ood_benchmark_scenarios
from alphabuilder.src.logic.storage import Phase

CANONICAL_RESOLUTION: Tuple[int, int, int] = (64, 32, 8)

CANONICAL_SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "S1_cantilever_long_center",
        "title": "Cantilever longa (x=63, carga centrada)",
        "bc_type": "FULL_CLAMP",
        "load_config": {"x": 63, "y": 16, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"},
    },
    {
        "id": "S2_cantilever_tip_bottom",
        "title": "Cantilever assimétrica inferior (x=63, y=6)",
        "bc_type": "FULL_CLAMP",
        "load_config": {"x": 63, "y": 6, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"},
    },
    {
        "id": "S3_cantilever_midspan_top",
        "title": "Cantilever intermediária superior (x=44, y=24)",
        "bc_type": "FULL_CLAMP",
        "load_config": {"x": 44, "y": 24, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"},
    },
    {
        "id": "S4_rail_xy_center",
        "title": "Suporte RAIL_XY centrado (x=58, y=16)",
        "bc_type": "RAIL_XY",
        "load_config": {"x": 58, "y": 16, "z_start": 3, "z_end": 5, "bc_type": "RAIL_XY"},
    },
    {
        "id": "S5_rail_xy_3d_eccentric",
        "title": "Suporte RAIL_XY excêntrico 3D (x=52, y=11, z=[1,3])",
        "bc_type": "RAIL_XY",
        "load_config": {"x": 52, "y": 11, "z_start": 1, "z_end": 3, "bc_type": "RAIL_XY"},
    },
    {
        "id": "S6_short_deep_clamp",
        "title": "Cantilever curta profunda (x=36, y=16)",
        "bc_type": "FULL_CLAMP",
        "load_config": {"x": 36, "y": 16, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"},
    },
]


@dataclass
class _StepState:
    """Minimal state container accepted by `selfplay.storage.record_step`."""

    game_id: str
    current_step: int
    phase: Phase
    density: np.ndarray


def _build_masks_and_forces(
    resolution: Tuple[int, int, int],
    load_config: Dict[str, Any],
    bc_type: str,
    scenario: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, bool]:
    if scenario.get("bc_masks") is not None and scenario.get("forces") is not None:
        return (
            np.asarray(scenario["bc_masks"], dtype=np.float32),
            np.asarray(scenario["forces"], dtype=np.float32),
            True,
        )
    mx, my, mz = generate_bc_masks(resolution, bc_type)
    bc_masks = np.stack([mx, my, mz], axis=0).astype(np.float32)
    fx = np.zeros(resolution, dtype=np.float32)
    fy = np.zeros(resolution, dtype=np.float32)
    fz = np.zeros(resolution, dtype=np.float32)
    lx, y_min, y_max, z_min, z_max = get_load_region_bounds(resolution, load_config)
    fy[lx, y_min:y_max, z_min:z_max] = -1.0
    forces = np.stack([fx, fy, fz], axis=0).astype(np.float32)
    return bc_masks, forces, False


def _remove_sqlite_with_sidecars(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            p.unlink()


def export_beso3d_studio_db(
    out_db: Path,
    beso_npz: Path,
    beso_json: Optional[Path] = None,
    variants: Tuple[str, ...] = ("pareto", "iso_v"),
    fem_backend: str = "auto",
    overwrite: bool = True,
) -> List[Dict[str, Any]]:
    """Export BESO 3D benchmark solutions with live FEM displacement & SED fields."""
    if not beso_npz.exists():
        raise FileNotFoundError(f"BESO 3D geometries file not found: {beso_npz}")

    out_db.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        _remove_sqlite_with_sidecars(out_db)
    initialize_selfplay_db(out_db)

    ref_by_id: Dict[str, Dict[str, Any]] = {}
    if beso_json is not None and beso_json.exists():
        raw_j = json.loads(beso_json.read_text(encoding="utf-8"))
        ref_by_id = {str(s["scenario_id"]): s for s in raw_j.get("scenarios", [])}

    scenarios: List[Dict[str, Any]] = []
    for sc in CANONICAL_SCENARIOS:
        sc_copy = dict(sc)
        sc_copy["resolution"] = CANONICAL_RESOLUTION
        scenarios.append(sc_copy)
    scenarios.extend(dict(s) for s in build_ood_benchmark_scenarios())

    npz = np.load(beso_npz)
    resolved_backend = resolve_fem_backend(fem_backend)
    print(f"Exporting BESO 3D DB -> {out_db} | backend={resolved_backend} | variants={','.join(variants)}", flush=True)

    exported: List[Dict[str, Any]] = []
    for sc in scenarios:
        sid = str(sc["id"])
        res_shape = tuple(int(v) for v in sc.get("resolution", CANONICAL_RESOLUTION))
        bc_type = str(sc["bc_type"])
        load_cfg = dict(sc["load_config"])
        load_cfg.setdefault("bc_type", bc_type)
        dm_arr = np.asarray(sc["domain_mask"], dtype=np.float32) if sc.get("domain_mask") is not None else None
        bc_masks, forces, has_custom = _build_masks_and_forces(res_shape, load_cfg, bc_type, sc)
        bc_tuple = (bc_masks[0], bc_masks[1], bc_masks[2])
        f_tuple = (forces[0], forces[1], forces[2])

        for variant in variants:
            key = f"{sid}__{variant}"
            if key not in npz:
                raise KeyError(f"Missing geometry {key!r} in {beso_npz}")
            density = (npz[key] > 0.5).astype(np.float32)
            assert density.shape == res_shape, f"Shape mismatch for {key}: {density.shape} != {res_shape}"

            vol_frac = float(np.mean(density > 0.5))
            isl = analyze_structure_islands(
                density,
                load_cfg,
                threshold=0.5,
                bc_masks=bc_tuple,
                forces=f_tuple if has_custom else None,
            )
            solid_vox = int((density > 0.5).sum())
            isl_pen = float(calculate_island_penalty(isl["n_islands"], isl["loose_voxels"], solid_vox))

            fem_res = evaluate_main_island(
                density,
                load_cfg,
                isl["main_island_mask"],
                bc_type=bc_type,
                backend=fem_backend,
                bc_masks=bc_masks if has_custom else None,
                forces=forces if has_custom else None,
                compute_sed=True,
            )
            if not fem_res.valid:
                raise RuntimeError(f"FEM evaluation failed on {key}: {fem_res.error_msg}")

            compliance = float(fem_res.compliance)
            max_disp = float(fem_res.max_displacement)
            fem_reward = float(
                calculate_reward(
                    compliance=compliance,
                    vol_frac=vol_frac,
                    is_valid=bool(isl["is_connected"]),
                    max_displacement=max_disp,
                )
            )
            total_score = float(np.clip(fem_reward - isl_pen, -1.0, 1.0)) if isl["is_connected"] else -1.0

            ref_snap = (ref_by_id.get(sid) or {}).get("pareto_best" if variant == "pareto" else "iso_v") or {}
            ref_c = ref_snap.get("compliance")
            ref_s = ref_snap.get("total_score")
            rel_c_diff = abs(compliance - float(ref_c)) / max(float(ref_c), 1e-6) if ref_c else 0.0

            game_id = f"beso3d_{variant}__{sid}"
            save_game(
                out_db,
                GameInfo(
                    game_id=game_id,
                    neural_engine="BESO-3D",
                    checkpoint_version=f"beso3d-{variant}",
                    bc_masks=bc_masks,
                    forces=forces,
                    load_config=load_cfg,
                    bc_type=bc_type,
                    resolution=res_shape,  # type: ignore[arg-type]
                    total_steps=1,
                    domain_mask=dm_arr,
                ),
            )

            zero_pol = np.zeros(res_shape, dtype=np.float32)
            dummy_res = SimpleNamespace(
                actions=[],
                visit_distribution={},
                root_value=total_score,
                num_simulations=0,
                root=None,
            )
            rc = {
                "base_reward": 0.0,
                "connectivity_bonus": 0.0,
                "connected_load_fraction": 1.0 if isl["is_connected"] else 0.0,
                "fem_reward": fem_reward,
                "island_penalty": isl_pen,
                "loose_penalty": 0.0,
                "volume_penalty": 0.0,
                "validity_penalty": 0.0 if isl["is_connected"] else -1.0,
                "n_islands": int(isl["n_islands"]),
                "loose_voxels": int(isl["loose_voxels"]),
                "disconnected_volume_fraction": isl["loose_voxels"] / solid_vox if solid_vox > 0 else 0.0,
                "total": total_score,
            }
            record_step(
                out_db,
                _StepState(game_id=game_id, current_step=0, phase=Phase.REFINEMENT, density=density),
                dummy_res,
                total_score,
                zero_pol,
                zero_pol,
                island_analysis=isl,
                compliance_fem=compliance,
                max_displacement=max_disp,
                island_penalty=isl_pen,
                volume_fraction=vol_frac,
                reward_components=rc,
                executed_actions=[],
                connected_load_fraction=1.0 if isl["is_connected"] else 0.0,
                value_target=total_score,
                final_reward=total_score,
                fem_reward=fem_reward,
                displacement_map=fem_res.displacement_map,
                sed_map=fem_res.sed_map,
            )
            update_game_final(
                out_db,
                game_id=game_id,
                final_score=total_score,
                final_compliance=compliance,
                final_volume=vol_frac,
                total_steps=1,
            )

            print(
                f"  {game_id:42s} | V={vol_frac*100:5.2f}% | C={compliance:7.2f} (ref={ref_c}) "
                f"| Score={total_score:+.4f} (ref={ref_s}) | dC={rel_c_diff:.3%}",
                flush=True,
            )
            exported.append(
                {
                    "game_id": game_id,
                    "scenario_id": sid,
                    "variant": variant,
                    "volume": vol_frac,
                    "compliance": compliance,
                    "score": total_score,
                    "rel_c_diff": rel_c_diff,
                }
            )

    conn = sqlite3.connect(out_db)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        integrity = conn.execute("PRAGMA integrity_check;").fetchone()[0]
        n_games = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
        n_steps = conn.execute("SELECT COUNT(*) FROM game_steps").fetchone()[0]
        n_disp = conn.execute("SELECT COUNT(*) FROM game_steps WHERE displacement_map_blob IS NOT NULL").fetchone()[0]
        n_sed = conn.execute("SELECT COUNT(*) FROM game_steps WHERE sed_map_blob IS NOT NULL").fetchone()[0]
    finally:
        conn.close()

    print(
        f"DB finalized: {out_db} | integrity={integrity} | games={n_games} | steps={n_steps} | "
        f"disp_blobs={n_disp} | sed_blobs={n_sed}",
        flush=True,
    )
    return exported


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export BESO 3D 10-scenario benchmarks to Studio Self-Play SQLite DB.")
    parser.add_argument("--out-db", type=Path, default=REPO_ROOT / "data" / "beso3d_benchmarks.db")
    parser.add_argument("--beso-npz", type=Path, default=REPO_ROOT / "data" / "analysis" / "beso3d_geometries.npz")
    parser.add_argument("--beso-json", type=Path, default=REPO_ROOT / "data" / "analysis" / "beso3d_benchmark_results.json")
    parser.add_argument("--variants", type=str, default="pareto,iso_v", help="Comma-separated variants: pareto,iso_v")
    parser.add_argument("--fem-backend", type=str, default="auto", choices=["auto", "dolfinx", "fast_amg"])
    parser.add_argument("--append", action="store_true", default=False, help="Append instead of recreating DB")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    variants = tuple(v.strip() for v in args.variants.split(",") if v.strip())
    if not variants or any(v not in ("pareto", "iso_v") for v in variants):
        raise ValueError(f"Unsupported variants: {variants}")
    export_beso3d_studio_db(
        out_db=args.out_db,
        beso_npz=args.beso_npz,
        beso_json=args.beso_json,
        variants=variants,
        fem_backend=args.fem_backend,
        overwrite=not args.append,
    )


if __name__ == "__main__":
    main()

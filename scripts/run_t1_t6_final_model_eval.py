#!/usr/bin/env python3
"""
Post-Opening Frozen T1-T6 Re-Evaluation Runner for the Final Manuscript Model.

Scientific & Editorial Policy (per `.agents/skills/tcc-manuscript-style/SKILL.md`):
  - The original single-shot blind evaluation of `v57_gen16_best`
    (SHA-256 `6c94db726271...`) on the frozen T1-T6 suite (`2f5fad4fc64c...`)
    is immutable and MUST NEVER be overwritten or reclassified.
  - If the final model chosen for the TCC manuscript is DIFFERENT from
    `v57_gen16_best` (for example, a promoted `v5.8c P2-only` / WiSE-FT `soup`
    candidate such as `soup_C1_50` or `armC1_ep3p0` that defeats BESO 3D on
    `G2_bridge_mbb` without regressing the remaining 9 scenarios),
    this script re-runs the exact same frozen T1-T6 suite via the official
    `scripts/evaluate_blind_suite_t1_t6.py --mode run-blind` protocol in an
    isolated output directory (default `blind_t1_t6_finalmodel`).
  - All outputs explicitly record `is_virgin_blind_suite = false` and
    `evaluation_kind = "post_opening_final_model_reevaluation"`, keeping full
    provenance (checkpoint SHA-256, suite SHA-256, artifact SHA-256s) and
    generating a side-by-side comparison against both the preserved
    `v57_gen16_best` historical record and the 4-way same-physics OOD baselines
    (`data/analysis/ood_baselines_benchmark.json`).
  - If `v57_gen16_best` remains the final manuscript model, DO NOT re-run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HISTORICAL_GEN16_BEST_SHA256 = (
    "6c94db726271dd965fd75be40400ff6096e86f575189a982aa0896b6766dcb24"
)
FROZEN_BLIND_SUITE_T1_T6_SHA256 = (
    "2f5fad4fc64c090be4d8b0da00643c8380acbcfc12c16148e759e271f682d98e"
)
# Immutable historical single-shot T1-T6 scores for v57_gen16_best (2027-01-01T20:00:38Z)
HISTORICAL_GEN16_T1_T6_SCORES: Dict[str, Dict[str, Any]] = {
    "T1_cantilever_asymmetric_top": {"ab_score": 0.586073, "ab_connected": True},
    "T2_multiload_3d_dual": {"ab_score": 0.364583, "ab_connected": True},
    "T3_double_keepout_cantilever": {"ab_score": 0.176871, "ab_connected": True},
    "T4_unseen_res_56x28x8": {"ab_score": 0.536244, "ab_connected": True},
    "T5_bridge_mbb_asymmetric": {"ab_score": -1.0, "ab_connected": False},
    "T6_corner_l_3d_angled": {"ab_score": 0.358879, "ab_connected": True},
}
FORBIDDEN_HISTORICAL_DIR_NAMES = frozenset({
    "blind_t1_t6",
    "v57_blind_t1_t6",
    "blind_t1_t6_gen16",
    "blind_t1_t6_v57_gen16_best",
})
DISCLOSURE_PT = (
    "Reavaliação da mesma suíte T1–T6 congelada sobre o modelo final escolhido "
    "para o manuscrito; a suíte já havia sido aberta no disparo único original "
    "sobre v57_gen16_best (SHA-256 6c94db72...), cujo veredito histórico "
    "permanece integralmente preservado e não reclassificado."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _git_head_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
    except Exception:
        return "unknown"


def find_first(roots: List[Path], filename: str) -> Optional[Path]:
    for root in roots:
        if not root.exists():
            continue
        direct = root / filename
        if direct.is_file():
            return direct
        hits = sorted(root.rglob(filename))
        for h in hits:
            if h.is_file():
                return h
    return None


def validate_isolated_out_dir(out_dir: Path) -> None:
    """Refuse to overwrite historical single-shot v57_gen16_best blind directories."""
    norm_name = out_dir.name.strip().lower()
    if norm_name in FORBIDDEN_HISTORICAL_DIR_NAMES:
        raise ValueError(
            f"Refusing to write into reserved historical directory name '{out_dir.name}'. "
            "Use an isolated directory such as 'blind_t1_t6_finalmodel'."
        )
    for fname in ("blind_t1_t6_verdict.json", "blind_t1_t6_freeze_manifest.json"):
        cand = out_dir / fname
        if cand.exists():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                continue
            if str(data.get("checkpoint_sha256", "")).lower() == HISTORICAL_GEN16_BEST_SHA256:
                raise RuntimeError(
                    f"Refusing to overwrite historical single-shot v57_gen16_best artifact at {cand}!"
                )


def resolve_checkpoint_from_v58b_verdict(
    verdict_path: Path,
    search_roots: List[Path],
    require_g2_victory: bool = True,
    min_combo: Optional[float] = None,
) -> Tuple[Optional[Path], Optional[str], Dict[str, Any]]:
    """Inspect a `v58c_p2only_final_verdict.json` / `v58b_mbb_final_verdict.json` and locate the promoted checkpoint (epoch or WiSE-FT soup) if eligible."""
    data = json.loads(verdict_path.read_text(encoding="utf-8"))
    cand_name = data.get("promoted_candidate")
    g2_win = bool(data.get("g2_direct_victory", False))
    dev_sum = data.get("full_dev_summary") or {}
    gates = dev_sum.get("gates") or {}
    all_conn = bool(gates.get("all_connected_10_10", False))
    combo = float(dev_sum.get("ab_combo", -1.0)) if dev_sum.get("ab_combo") is not None else -1.0
    gen16_combo = float(data.get("gen16_best_combo", 0.650979))
    combo_floor = gen16_combo if min_combo is None else float(min_combo)

    eligible = bool(
        cand_name
        and all_conn
        and combo >= combo_floor
        and (g2_win or not require_g2_victory)
    )
    info = {
        "verdict_path": str(verdict_path),
        "promoted_candidate": cand_name,
        "g2_direct_victory": g2_win,
        "all_connected_10_10": all_conn,
        "ab_combo": combo,
        "combo_floor": combo_floor,
        "eligible_for_manuscript_promotion": eligible,
    }
    if not eligible:
        return None, None, info

    lbl_prefix = "v58c_final" if "v58c" in verdict_path.name.lower() else "v58_final"
    auto_label = f"{lbl_prefix}_{cand_name}"

    ckpt_str = None
    for row in data.get("g2_screening", []):
        if row.get("name") == cand_name:
            ckpt_str = row.get("checkpoint")
            break
    if not ckpt_str:
        fr_entry = (data.get("full_reports") or {}).get(str(cand_name)) or {}
        ckpt_str = fr_entry.get("checkpoint")
    if not ckpt_str and str(cand_name).startswith("soup_"):
        ckpt_str = f"soups/{cand_name}.pt"
    if not ckpt_str:
        raise FileNotFoundError(
            f"Promoted candidate '{cand_name}' not found in g2_screening of {verdict_path}"
        )

    raw_path = Path(ckpt_str)
    if raw_path.is_file():
        return raw_path, auto_label, info
    # Handle relocation across Kaggle input mounts cleanly:
    # 1) Match exact parent_dir/filename FIRST (handles both soups/soup_C1_50.pt and disambiguates
    #    train_armC1_p2_exact/epoch_3.pt vs train_armC2_p2_val/epoch_3.pt!)
    parent_tail = f"{raw_path.parent.name}/{raw_path.name}" if raw_path.parent.name else raw_path.name
    tail_hits: List[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        for h in sorted(root.rglob(raw_path.name)):
            if h.is_file() and f"{h.parent.name}/{h.name}" == parent_tail:
                tail_hits.append(h)
    if len(tail_hits) == 1:
        return tail_hits[0], auto_label, info
    if len(tail_hits) > 1:
        raise RuntimeError(
            f"Ambiguous checkpoint match for '{parent_tail}' under {search_roots}: {tail_hits}. "
            "Pass --checkpoint explicitly."
        )
    # 2) Fallback to unique basename match ONLY if unambiguous
    base_hits: List[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        for h in sorted(root.rglob(raw_path.name)):
            if h.is_file():
                base_hits.append(h)
    if len(base_hits) == 1:
        return base_hits[0], auto_label, info
    if len(base_hits) > 1:
        raise RuntimeError(
            f"Ambiguous basename '{raw_path.name}' matched multiple files {base_hits} (expected parent '{raw_path.parent.name}'). "
            "Pass --checkpoint explicitly."
        )
    raise FileNotFoundError(
        f"Promoted checkpoint '{raw_path}' not found locally or under search roots {search_roots}"
    )


def validate_and_stage_beso_cache(
    beso_cache_path: Path,
    out_dir: Path,
    expected_suite_sha: str = FROZEN_BLIND_SUITE_T1_T6_SHA256,
) -> Optional[Path]:
    """Copy a SHA-verified frozen T1-T6 BESO baseline JSON into `out_dir` to skip redundant CPU runs."""
    if not beso_cache_path.is_file():
        return None
    payload = json.loads(beso_cache_path.read_text(encoding="utf-8"))
    if payload.get("blind_suite_sha256") != expected_suite_sha:
        raise ValueError(
            f"BESO cache {beso_cache_path} has blind_suite_sha256={payload.get('blind_suite_sha256')}, "
            f"expected {expected_suite_sha}."
        )
    if len(payload.get("scenarios", [])) != 6:
        raise ValueError(
            f"BESO cache {beso_cache_path} has {len(payload.get('scenarios', []))} scenarios, expected 6."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "beso3d_blind_t1_t6.json"
    if beso_cache_path.resolve() != dst.resolve():
        shutil.copy2(beso_cache_path, dst)
    npz_src = beso_cache_path.with_name("beso3d_blind_t1_t6_geometries.npz")
    if npz_src.is_file():
        npz_dst = out_dir / npz_src.name
        if npz_src.resolve() != npz_dst.resolve():
            shutil.copy2(npz_src, npz_dst)
    return dst


def build_official_blind_cmd(
    checkpoint: Path,
    out_dir: Path,
    device: str = "cuda",
    num_simulations: int = 160,
    max_phase1_steps: int = 80,
    max_phase2_steps: int = 96,
    beso_workers: int = 2,
    seed: int = 2026,
    tie_band: float = 0.005,
    n_resamples: int = 10000,
    allow_rerun_archive: bool = False,
) -> List[str]:
    """Construct exact official command for `scripts/evaluate_blind_suite_t1_t6.py --mode run-blind`."""
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "evaluate_blind_suite_t1_t6.py"),
        "--mode", "run-blind",
        "--checkpoint", str(checkpoint),
        "--out-dir", str(out_dir),
        "--device", str(device),
        "--num-simulations", str(int(num_simulations)),
        "--max-phase1-steps", str(int(max_phase1_steps)),
        "--max-phase2-steps", str(int(max_phase2_steps)),
        "--beso-workers", str(int(beso_workers)),
        "--seed", str(int(seed)),
        "--tie-band", str(float(tie_band)),
        "--n-resamples", str(int(n_resamples)),
    ]
    if allow_rerun_archive:
        cmd.append("--allow-rerun-archive")
    return cmd


def build_reeval_record(
    *,
    model_label: str,
    checkpoint: Path,
    checkpoint_sha256: str,
    out_dir: Path,
    verdict_data: Dict[str, Any],
    ood_4way_json: Optional[Path] = None,
    historical_verdict_json: Optional[Path] = None,
    beso_reused_from: Optional[Path] = None,
) -> Dict[str, Any]:
    """Assemble transparent post-opening re-evaluation provenance & 4-way side-by-side summary."""
    artifacts_sha256: Dict[str, Optional[str]] = {}
    for fname in (
        "blind_t1_t6_freeze_manifest.json",
        "eval_blind_t1_t6_alphabuild.json",
        "eval_blind_t1_t6_alphabuild.db",
        "beso3d_blind_t1_t6.json",
        "blind_t1_t6_verdict.json",
    ):
        fp = out_dir / fname
        artifacts_sha256[fname] = sha256_file(fp) if fp.is_file() else None

    hist_rows: Dict[str, Dict[str, Any]] = {}
    hist_summary: Optional[Dict[str, Any]] = None
    if historical_verdict_json is not None and historical_verdict_json.is_file():
        hd = json.loads(historical_verdict_json.read_text(encoding="utf-8"))
        hist_summary = {
            "source": str(historical_verdict_json),
            "checkpoint_sha256": hd.get("checkpoint_sha256"),
            "verdict": hd.get("verdict"),
            "connected_count": hd.get("connected_count"),
            "mean_ab": (hd.get("bootstrap") or {}).get("mean_a"),
            "mean_delta_vs_beso": (hd.get("bootstrap") or {}).get("mean_delta"),
        }
        for r in hd.get("per_scenario", []):
            hist_rows[str(r["scenario_id"])] = r

    four_way_ref: Dict[str, Dict[str, Any]] = {}
    if ood_4way_json is not None and ood_4way_json.is_file():
        ref_d = json.loads(ood_4way_json.read_text(encoding="utf-8"))
        for r in ref_d.get("scenarios", []):
            if str(r.get("suite")) == "blind":
                sid = str(r["scenario_id"])
                four_way_ref[sid] = r
    for sid, hrec in HISTORICAL_GEN16_T1_T6_SCORES.items():
        hist_rows.setdefault(sid, dict(hrec))

    side_by_side: List[Dict[str, Any]] = []
    conn_scores: List[float] = []
    conn_ea_scores: List[float] = []
    for row in verdict_data.get("per_scenario", []):
        sid = str(row["scenario_id"])
        ab_sc = float(row["ab_score"])
        ab_conn = bool(row["ab_connected"])
        beso_sc = float(row["beso_score"])
        entry: Dict[str, Any] = {
            "scenario_id": sid,
            "final_model_score": round(ab_sc, 6),
            "final_model_connected": ab_conn,
            "final_model_volume_pct": row.get("ab_volume_pct"),
            "final_model_compliance": row.get("ab_compliance"),
            "final_model_hollow_pct": row.get("ab_hollow_pct"),
            "end_reason": row.get("end_reason"),
            "beso_score": round(beso_sc, 6),
            "delta_vs_beso": round(ab_sc - beso_sc, 6),
        }
        if sid in hist_rows:
            g16_sc = float(hist_rows[sid]["ab_score"])
            entry["historical_gen16_score"] = round(g16_sc, 6)
            entry["delta_vs_gen16_best"] = round(ab_sc - g16_sc, 6)
        if sid in four_way_ref:
            ref = four_way_ref[sid]
            simp_h = ((ref.get("simp3d") or {}).get("bin_topv") or {}).get("score")
            ea_hc = (ref.get("ea_hc_64") or {}).get("score")
            ugh = (ref.get("uniform_geodesic") or {}).get("score")
            if simp_h is not None:
                entry["simp_topv_halo_score"] = round(float(simp_h), 6)
                entry["delta_vs_simp_topv_halo"] = round(ab_sc - float(simp_h), 6)
            if ea_hc is not None:
                entry["ea_hc_64_score"] = round(float(ea_hc), 6)
                entry["delta_vs_ea_hc_64"] = round(ab_sc - float(ea_hc), 6)
                if ab_conn:
                    conn_scores.append(ab_sc)
                    conn_ea_scores.append(float(ea_hc))
            if ugh is not None:
                entry["ugh_13_score"] = round(float(ugh), 6)
        side_by_side.append(entry)

    record = {
        "evaluation_kind": "post_opening_final_model_reevaluation",
        "is_virgin_blind_suite": False,
        "disclosure_pt": DISCLOSURE_PT,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit_sha": _git_head_sha(),
        "model_label": model_label,
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_filename": checkpoint.name,
        "checkpoint_sha256": checkpoint_sha256,
        "historical_single_shot_checkpoint_sha256": HISTORICAL_GEN16_BEST_SHA256,
        "historical_single_shot_preserved_unmodified": True,
        "blind_suite_sha256": verdict_data.get("blind_suite_sha256"),
        "matches_frozen_t1_t6_suite_sha256": (
            verdict_data.get("blind_suite_sha256") == FROZEN_BLIND_SUITE_T1_T6_SHA256
        ),
        "beso_cache_reused_from": str(beso_reused_from) if beso_reused_from else None,
        "verdict_raw_rule": verdict_data.get("verdict"),
        "connected_count": verdict_data.get("connected_count"),
        "total_count": verdict_data.get("total_count"),
        "bootstrap_vs_beso": verdict_data.get("bootstrap"),
        "connected_subset_summary": (
            {
                "n_connected": len(conn_scores),
                "mean_final_model": round(sum(conn_scores) / len(conn_scores), 6),
                "mean_ea_hc_64": round(sum(conn_ea_scores) / len(conn_ea_scores), 6),
                "mean_delta_vs_ea_hc_64": round(
                    (sum(conn_scores) - sum(conn_ea_scores)) / len(conn_scores), 6
                ),
            }
            if conn_scores
            else None
        ),
        "historical_gen16_summary": hist_summary,
        "per_scenario_side_by_side": side_by_side,
        "artifacts_sha256": artifacts_sha256,
    }
    return record


def package_json_bundle(out_dir: Path, zip_name: str = "t1_t6_finalmodel_bundle.zip") -> Path:
    """Zip all JSON reports in `out_dir` (excluding large SQLite DBs) for easy Kaggle download."""
    zip_path = out_dir / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.glob("*.json")):
            zf.write(p, arcname=p.name)
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Re-run frozen T1-T6 suite on a DIFFERENT final manuscript checkpoint "
            "using official scripts/evaluate_blind_suite_t1_t6.py --mode run-blind "
            "in an isolated output directory."
        )
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Explicit path to final model .pt")
    parser.add_argument(
        "--checkpoint-name",
        type=str,
        default=None,
        help="Filename to auto-discover under --search-roots when --checkpoint is omitted",
    )
    parser.add_argument(
        "--from-v58b-verdict",
        "--verdict-json",
        dest="from_v58b_verdict",
        type=Path,
        default=None,
        help="Path or filename of v58c_p2only_final_verdict.json / v58b_mbb_final_verdict.json; auto-selects promoted winner (epoch or soup_C1_50) if eligible",
    )
    parser.add_argument(
        "--min-combo",
        type=float,
        default=None,
        help="Optional override for Combo promotion floor when using --from-v58b-verdict (default: gen16_best_combo from verdict)",
    )
    parser.add_argument(
        "--model-label",
        type=str,
        default="final_manuscript_model",
        help="Human-readable label for provenance JSON (e.g., v58b_armA_ep1_5)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/kaggle/working/blind_t1_t6_finalmodel"),
        help="Isolated output directory (NEVER overwrites historical v57_gen16_best directory)",
    )
    parser.add_argument(
        "--search-roots",
        type=str,
        default="/kaggle/input,/kaggle/working,/content/work",
        help="Comma-separated search roots for auto-discovering checkpoint / BESO cache",
    )
    parser.add_argument(
        "--beso-cache",
        type=Path,
        default=None,
        help="Optional SHA-verified beso3d_blind_t1_t6.json to skip redundant CPU BESO recomputation",
    )
    parser.add_argument(
        "--no-beso-cache",
        action="store_true",
        default=False,
        help="Force fresh BESO 3D Pareto recomputation on T1-T6 even if a verified cache exists",
    )
    parser.add_argument(
        "--historical-verdict",
        type=Path,
        default=None,
        help="Optional path to preserved v57_gen16_best blind_t1_t6_verdict.json for side-by-side deltas",
    )
    parser.add_argument(
        "--ood-4way-json",
        type=Path,
        default=REPO_ROOT / "data/analysis/ood_baselines_benchmark.json",
        help="Read-only 4-way OOD benchmark JSON for side-by-side comparison vs BESO/SIMP+H/EA-HC-64",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-simulations", type=int, default=160)
    parser.add_argument("--max-phase1-steps", type=int, default=80)
    parser.add_argument("--max-phase2-steps", type=int, default=96)
    parser.add_argument("--beso-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--tie-band", type=float, default=0.005)
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--allow-rerun-archive", action="store_true", default=False)
    parser.add_argument(
        "--force-same-checkpoint",
        action="store_true",
        default=False,
        help="Override guard refusing to re-run identical v57_gen16_best SHA-256",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate guards, SHA-256s, and BESO cache, print command, and exit without running GPU eval",
    )
    args = parser.parse_args()

    search_roots = [Path(p.strip()) for p in args.search_roots.split(",") if p.strip()]
    validate_isolated_out_dir(args.out_dir)

    ckpt: Optional[Path] = args.checkpoint
    model_label = args.model_label
    if ckpt is None and args.from_v58b_verdict is not None:
        v_path = args.from_v58b_verdict
        if not v_path.is_file():
            found_v = find_first(search_roots, v_path.name)
            if found_v is None:
                raise FileNotFoundError(f"v58b verdict JSON not found: {v_path}")
            v_path = found_v
        ckpt, auto_lbl, info = resolve_checkpoint_from_v58b_verdict(
            v_path, search_roots, min_combo=args.min_combo
        )
        print("[V58 VERDICT CHECK]", json.dumps(info, indent=2), flush=True)
        if ckpt is None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            skip_rec = {
                "status": "SKIPPED_NO_NEW_CHAMPION",
                "reason": (
                    "Verdict did not promote a new manuscript champion over v57_gen16_best; "
                    "per editorial policy, T1-T6 does NOT need to be re-run."
                ),
                "v58b_check": info,
                "historical_single_shot_checkpoint_sha256": HISTORICAL_GEN16_BEST_SHA256,
            }
            atomic_write_json(args.out_dir / "final_model_t1_t6_reeval_record.json", skip_rec)
            print("[SKIP] No new final model promoted -> nothing to re-run on T1-T6.")
            return
        if auto_lbl and model_label == "final_manuscript_model":
            model_label = auto_lbl

    if ckpt is None and args.checkpoint_name:
        ckpt = find_first(search_roots, args.checkpoint_name)

    if ckpt is None or not ckpt.is_file():
        raise FileNotFoundError(
            "Final model checkpoint not found. Supply --checkpoint, --checkpoint-name, or --from-v58b-verdict."
        )

    ckpt_sha = sha256_file(ckpt)
    if ckpt_sha.lower() == HISTORICAL_GEN16_BEST_SHA256 and not args.force_same_checkpoint:
        raise RuntimeError(
            f"Checkpoint {ckpt} has SHA-256 {ckpt_sha}, which is IDENTICAL to historical v57_gen16_best. "
            "Per policy, if the final model is still v57_gen16_best there is nothing to re-run on T1-T6 "
            "(pass --force-same-checkpoint only for explicit reproducibility audits)."
        )

    beso_reused_from: Optional[Path] = None
    if not args.no_beso_cache:
        cache_cand = args.beso_cache
        if cache_cand is None:
            cache_cand = find_first(search_roots + [REPO_ROOT / "data" / "analysis"], "beso3d_blind_t1_t6.json")
        if cache_cand is not None and cache_cand.is_file():
            if not args.dry_run:
                validate_and_stage_beso_cache(cache_cand, args.out_dir)
            else:
                # Validate without mutating out_dir during dry-run
                p_check = json.loads(cache_cand.read_text(encoding="utf-8"))
                if p_check.get("blind_suite_sha256") != FROZEN_BLIND_SUITE_T1_T6_SHA256:
                    raise ValueError(f"Mismatched BESO cache suite SHA in {cache_cand}")
            beso_reused_from = cache_cand

    cmd = build_official_blind_cmd(
        checkpoint=ckpt,
        out_dir=args.out_dir,
        device=args.device,
        num_simulations=args.num_simulations,
        max_phase1_steps=args.max_phase1_steps,
        max_phase2_steps=args.max_phase2_steps,
        beso_workers=args.beso_workers,
        seed=args.seed,
        tie_band=args.tie_band,
        n_resamples=args.n_resamples,
        allow_rerun_archive=args.allow_rerun_archive,
    )

    print("=" * 78)
    print("POST-OPENING FINAL-MODEL T1-T6 RE-EVALUATION PLAN")
    print(f"  Model label         : {model_label}")
    print(f"  Checkpoint          : {ckpt} (SHA-256 {ckpt_sha})")
    print(f"  Isolated out_dir    : {args.out_dir}")
    print(f"  BESO verified cache : {beso_reused_from or 'NONE (will run fresh BESO on T1-T6)'}")
    print(f"  Virgin blind suite? : FALSE (post-opening re-evaluation; historical Gen16 preserved)")
    print(f"  Official command    : {' '.join(cmd)}")
    print("=" * 78, flush=True)

    if args.dry_run:
        print("[DRY-RUN] All guards and fingerprints passed. Exiting without running GPU evaluation.")
        return

    subprocess.run(cmd, check=True)

    verdict_path = args.out_dir / "blind_t1_t6_verdict.json"
    verdict_data = json.loads(verdict_path.read_text(encoding="utf-8"))
    if verdict_data.get("blind_suite_sha256") != FROZEN_BLIND_SUITE_T1_T6_SHA256:
        raise RuntimeError(
            f"Suite SHA mismatch! Got {verdict_data.get('blind_suite_sha256')}, "
            f"expected frozen {FROZEN_BLIND_SUITE_T1_T6_SHA256}"
        )

    record = build_reeval_record(
        model_label=model_label,
        checkpoint=ckpt,
        checkpoint_sha256=ckpt_sha,
        out_dir=args.out_dir,
        verdict_data=verdict_data,
        ood_4way_json=args.ood_4way_json if args.ood_4way_json.is_file() else None,
        historical_verdict_json=args.historical_verdict,
        beso_reused_from=beso_reused_from,
    )
    rec_path = args.out_dir / "final_model_t1_t6_reeval_record.json"
    atomic_write_json(rec_path, record)
    bundle_path = package_json_bundle(args.out_dir)

    print("=" * 78)
    print(f"[DONE] Saved post-opening re-evaluation record -> {rec_path}")
    print(f"[DONE] Packaged JSON bundle -> {bundle_path}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()

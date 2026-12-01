#!/usr/bin/env python3
"""Parse Stage 6 v4.3 live log and optional downloaded eval reports into `data/analysis/v43_campaign_metrics.json`."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = REPO_ROOT / "data" / "kaggle_stage" / "v43_live_snapshot.log"
OUT_DIR = REPO_ROOT / "data" / "kaggle_stage" / "stage6_v43_full_out"
JSON_OUT = REPO_ROOT / "data" / "analysis" / "v43_campaign_metrics.json"

PAT_EVAL = re.compile(
    r"^\[([^\]]+)\]\s+(\S+)\s+DONE in ([\d.]+)s \(([^)]+)\)\s+\|\s+"
    r"P1=(\d+)\s+P2=(\d+)\s+\|\s+V=([\d.]+)%\s+\|\s+C_start=([\d.]+)\s+->\s+C_final=([\d.]+)\s+\|\s+"
    r"Score=([+-][\d.]+)\s+\|\s+hollow=([\d.]+)"
)
PAT_EP = re.compile(
    r"Ep (\d+)/(\d+) \(([\d.]+)s, lr=([^)]+)\)\s+\|\s+Train=([\d.]+)\s+\|\s+"
    r"ValSP=([\d.]+)\(MAE=([\d.]+),logC=([\d.]+)\)\s+\|\s+"
    r"ValWU=([\d.]+)\(Dice=([\d.]+)\)\s+\|\s+Comb=([\d.]+)"
)
PAT_MERGED = re.compile(
    r"^\[GEN (\d+)\] Merged (\d+) games, (\d+) steps, (\d+) fem_probes \| "
    r"conn=([\d.]+)% REM=([\d.]+)% probes_adopted=(\d+)/(\d+)"
)
PAT_COMPLETE = re.compile(
    r"^\[GEN (\d+) COMPLETE in ([\d.]+)m\] S1-S6\(30x8\) Score=([+-][\d.]+) "
    r"C=([\d.]+) logC_MAE=([\d.]+) \| ExtScore=([\d.-]+) \| OOD=([\d.-]+)"
)
PAT_RB = re.compile(r"^\[ROLLBACK GEN (\d+)\] (.+)$")


def parse_log(log_path: Path) -> Dict[str, Any]:
    raw = log_path.read_text(encoding="utf-8", errors="replace")
    lines = []
    for l in raw.splitlines():
        s = l.strip()
        if not lines or lines[-1] != s:
            lines.append(s)

    evals: Dict[str, Dict[str, Any]] = {}
    gens: Dict[int, Dict[str, Any]] = {}
    cur_train_gen: Optional[int] = None

    for l in lines:
        m = PAT_EVAL.match(l)
        if m:
            tag, sid, sec, reason, p1, p2, vol, cs, cf, sc, hol = m.groups()
            evals.setdefault(tag, {})[sid] = {
                "scenario_id": sid,
                "elapsed_sec": float(sec),
                "end_reason": reason,
                "phase1_steps": int(p1),
                "phase2_steps": int(p2),
                "volume_pct": float(vol),
                "compliance_start": float(cs),
                "compliance_final": float(cf),
                "score": float(sc),
                "hollow_xy_pct": float(hol) * 100.0,
            }
            continue
        m = PAT_MERGED.match(l)
        if m:
            g = int(m.group(1))
            cur_train_gen = g
            gens.setdefault(g, {})["merge"] = {
                "games": int(m.group(2)),
                "steps": int(m.group(3)),
                "fem_probes": int(m.group(4)),
                "conn_pct": float(m.group(5)),
                "rem_pct": float(m.group(6)),
                "probes_adopted": int(m.group(7)),
                "probes_run": int(m.group(8)),
            }
            continue
        m = PAT_EP.match(l)
        if m and cur_train_gen is not None:
            gens.setdefault(cur_train_gen, {}).setdefault("epochs", []).append(
                {
                    "epoch": int(m.group(1)),
                    "train_loss": float(m.group(5)),
                    "val_sp_loss": float(m.group(6)),
                    "val_sp_mae": float(m.group(7)),
                    "val_sp_log_c_mae": float(m.group(8)),
                    "val_wu_loss": float(m.group(9)),
                    "val_wu_dice": float(m.group(10)),
                    "combined_loss": float(m.group(11)),
                }
            )
            continue
        m = PAT_RB.match(l)
        if m:
            g = int(m.group(1))
            gens.setdefault(g, {})["rollback"] = m.group(2)
            continue
        m = PAT_COMPLETE.match(l)
        if m:
            g = int(m.group(1))
            gens.setdefault(g, {})["complete"] = {
                "elapsed_min": float(m.group(2)),
                "can_score": float(m.group(3)),
                "can_compliance": float(m.group(4)),
                "can_log_c_mae": float(m.group(5)),
                "ext_score": float(m.group(6)),
                "ood_score": float(m.group(7)),
            }

    def _agg_tag(tag: str) -> Optional[Dict[str, Any]]:
        sc = evals.get(tag, {})
        if not sc:
            return None
        vals = list(sc.values())
        return {
            "n": len(vals),
            "mean_score": float(np.mean([v["score"] for v in vals])),
            "mean_compliance": float(np.mean([v["compliance_final"] for v in vals])),
            "mean_volume_pct": float(np.mean([v["volume_pct"] for v in vals])),
            "mean_hollow_xy_pct": float(np.mean([v["hollow_xy_pct"] for v in vals])),
            "scenarios": sc,
        }

    # Prefer exact JSON evolution history & eval reports if downloaded outputs exist
    hist_json = OUT_DIR / "selfplay_v43_full_evolution_history.json"
    downloaded_hist = json.loads(hist_json.read_text(encoding="utf-8")) if hist_json.exists() else None

    payload = {
        "gate0d_ext": _agg_tag("GATE0D_GEN6_CANONICAL"),
        "gate0d_ood": _agg_tag("GATE0D_GEN6_OOD"),
        "eval_tags": {tag: _agg_tag(tag) for tag in sorted(evals)},
        "generations": {str(g): gens[g] for g in sorted(gens)},
        "downloaded_history": downloaded_hist,
    }
    return payload


def main() -> None:
    if not LOG_PATH.exists():
        raise FileNotFoundError(f"Missing log snapshot: {LOG_PATH}")
    payload = parse_log(LOG_PATH)
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {JSON_OUT}")
    for tag, agg in payload["eval_tags"].items():
        print(
            f"  {tag:24s} | n={agg['n']} | R={agg['mean_score']:+.4f} | "
            f"C={agg['mean_compliance']:7.1f} | V={agg['mean_volume_pct']:5.2f}% | "
            f"hol={agg['mean_hollow_xy_pct']:5.1f}%"
        )
    for g, gd in payload["generations"].items():
        if "complete" in gd:
            c = gd["complete"]
            print(f"  GEN {g} COMPLETE: 30x8={c['can_score']:+.3f}, Ext={c['ext_score']:+.4f}, OOD={c['ood_score']:+.4f}, rb={gd.get('rollback')}")


if __name__ == "__main__":
    main()

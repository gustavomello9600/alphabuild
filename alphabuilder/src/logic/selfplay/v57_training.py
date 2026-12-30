"""
Stage 6 v5.7 Training-Only Utilities (100% BESO-Free, Pure NumPy/SQLite).

Provides modular, unit-testable primitives used by `SelfPlayDataset`,
`BucketedResolutionBatchSampler`, `train_selfplay_step.py`, and
`evaluate_blind_suite_t1_t6.py`:
1. Family- & resolution-normalized AWR/RWR policy weights with episode-length
   normalization and optional per-DB recency weighting (fixes 96-step heavy-episode
   gradient dominance).
2. Strict STOP supervision filter (prevents teaching `op_target=STOP` on heavy or
   MAX_PHASE2_STEPS-truncated trajectories).
3. Short-horizon Phase-2 TD lookahead target blending (preserving exact instant
   FEM `log10(C)` supervision).
4. Stratified `(bc_type, resolution)` train/val game split (prevents rare `48x24x12`
   or `BRIDGE_MBB` games from starving training).
5. Temperature-controlled rare-resolution bucket upsampling for
   `BucketedResolutionBatchSampler`.
6. Paired bootstrap CI95% statistical verifier against BESO 3D Pareto.
"""

from __future__ import annotations

import json
import math
import random
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


def compute_awr_game_weights(
    game_records: Sequence[Dict[str, Any]],
    awr_beta: float = 0.0,
    episode_len_norm: bool = False,
    clip_min: float = 0.25,
    clip_max: float = 4.0,
) -> Dict[str, float]:
    """
    Compute per-step policy weight `w_g` for each game ID.

    Each item in `game_records` must provide:
      - `game_id`: str
      - `group_key`: Tuple[str, Tuple[int, int, int]] (e.g. `(bc_type, resolution)`)
      - `score`: Optional[float] (final connected score)
      - `n_pol_steps`: int (number of valid policy steps in this game)
      - `recency_weight`: float (default 1.0)
      - `connected`: bool

    When `awr_beta <= 0` and `not episode_len_norm` and all `recency_weight == 1.0`,
    returns uniform `1.0` for all games (exact legacy behavior).
    """
    if not game_records:
        return {}

    beta = float(awr_beta)
    c_min = float(max(0.01, clip_min))
    c_max = float(max(c_min, clip_max))

    # Group baselines over connected games with finite scores
    group_scores: Dict[Any, List[float]] = {}
    pol_lengths: List[int] = []
    for rec in game_records:
        n_pol = int(rec.get("n_pol_steps", 0))
        if n_pol > 0:
            pol_lengths.append(n_pol)
        sc = rec.get("score")
        if bool(rec.get("connected", False)) and sc is not None and np.isfinite(float(sc)):
            group_scores.setdefault(rec["group_key"], []).append(float(sc))

    group_mean: Dict[Any, float] = {
        k: float(np.mean(v)) for k, v in group_scores.items() if v
    }
    mean_len = float(np.mean(pol_lengths)) if pol_lengths else 1.0

    raw_weights: Dict[str, float] = {}
    for rec in game_records:
        gid = str(rec["game_id"])
        w = float(max(0.0, rec.get("recency_weight", 1.0)))

        if beta > 0.0:
            sc = rec.get("score")
            mu = group_mean.get(rec["group_key"])
            if bool(rec.get("connected", False)) and sc is not None and np.isfinite(float(sc)) and mu is not None:
                adv = float(sc) - float(mu)
                # Clamp exponent to avoid overflow
                w *= float(math.exp(max(-10.0, min(10.0, adv / beta))))
            else:
                w *= c_min

        if episode_len_norm:
            n_pol = max(1, int(rec.get("n_pol_steps", 1)))
            w *= float(mean_len / float(n_pol))

        raw_weights[gid] = float(min(max(w, c_min), c_max))

    # Normalize so mean weight over all valid policy steps is 1.0 (preserves effective LR)
    total_weighted_steps = 0.0
    total_steps = 0
    for rec in game_records:
        n_pol = int(rec.get("n_pol_steps", 0))
        if n_pol > 0:
            gid = str(rec["game_id"])
            total_weighted_steps += raw_weights[gid] * n_pol
            total_steps += n_pol

    if total_steps > 0 and total_weighted_steps > 1e-8:
        scale = float(total_steps) / total_weighted_steps
        return {
            gid: float(min(max(val * scale, c_min), c_max))
            for gid, val in raw_weights.items()
        }
    return raw_weights


def is_stop_target_eligible(
    *,
    is_final: bool,
    is_connected: bool,
    is_probe: bool,
    phase: str,
    value: float,
    strict_stop_filter: bool = False,
    final_volume: Optional[float] = None,
    final_hollow: Optional[float] = None,
    n_p2_steps: int = 0,
    bc_type: str = "",
    stop_max_volume: float = 0.140,
    stop_min_hollow: float = 0.20,
    stop_max_p2_steps: int = 92,
    stop_min_score: float = 0.45,
) -> bool:
    """
    Determine whether the final Refinement frame should supervise `op_target = [0, 0, 1]` (STOP).

    Legacy behavior (`strict_stop_filter=False`): identical to v5.6 (`is_final and is_connected
    and not is_probe and phase == 'REFINEMENT' and value > -0.8`).

    Strict v5.7 behavior (`strict_stop_filter=True`): blocks premature STOP supervision on
    overweight trajectories (`V > stop_max_volume`), MAX_PHASE2_STEPS-truncated runs
    (`n_p2_steps >= stop_max_p2_steps`), low-score endings (`value < stop_min_score`), and
    low-hollow non-bridge beams (`hollow < stop_min_hollow`, allowing very stiff bridges
    with `score >= 0.70`).
    """
    base_ok = bool(
        is_final
        and is_connected
        and (not is_probe)
        and phase == "REFINEMENT"
        and np.isfinite(value)
        and value > -0.8
    )
    if not base_ok or not strict_stop_filter:
        return base_ok

    if value < float(stop_min_score):
        return False
    if int(n_p2_steps) >= int(stop_max_p2_steps):
        return False
    if final_volume is not None and np.isfinite(final_volume) and float(final_volume) > float(stop_max_volume):
        return False
    is_bridge = str(bc_type).upper() == "BRIDGE_MBB"
    if (
        final_hollow is not None
        and np.isfinite(final_hollow)
        and float(stop_min_hollow) > 0.0
        and float(final_hollow) < float(stop_min_hollow)
    ):
        if not (is_bridge and value >= 0.70):
            return False
    return True


def compute_td_lookahead_values(
    phases: Sequence[str],
    is_connected: Sequence[bool],
    base_values: Sequence[float],
    alpha: float = 0.0,
    horizon: int = 4,
    gamma: float = 0.97,
) -> List[float]:
    """
    Optional Phase-2 value target blending:
      V_i = (1 - alpha) * R_i + alpha * max_{k in [0..H]} gamma^k * R_{i+k}
    over contiguous connected REFINEMENT steps of a single game.
    """
    n = len(base_values)
    out = [float(np.clip(v, -1.0, 1.0)) for v in base_values]
    a = float(min(max(alpha, 0.0), 1.0))
    h = int(max(1, horizon))
    g = float(min(max(gamma, 0.0), 1.0))
    if a <= 0.0 or n <= 1:
        return out

    for i in range(n):
        if phases[i] != "REFINEMENT" or not bool(is_connected[i]):
            continue
        best_fut = out[i]
        for k in range(1, h + 1):
            j = i + k
            if j >= n or phases[j] != "REFINEMENT" or not bool(is_connected[j]):
                break
            cand = (g ** k) * out[j]
            if cand > best_fut:
                best_fut = cand
        out[i] = float(np.clip((1.0 - a) * out[i] + a * best_fut, -1.0, 1.0))
    return out


def stratified_train_val_game_split(
    db_paths: Sequence[Union[str, Path]],
    val_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """
    Split unique games across `db_paths` into `(train_games, val_games)` stratified by
    `(bc_type, resolution)`. Rare groups with <= 2 games are kept in `train_games` so
    rare 3D resolutions (`48x24x12`) or `BRIDGE_MBB` trajectories are never starved.
    """
    seen: set = set()
    groups: Dict[Tuple[str, Tuple[int, ...]], List[str]] = {}

    for dbp in db_paths:
        p = Path(dbp)
        if not p.exists():
            continue
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            g_cols = {r[1] for r in cur.execute("PRAGMA table_info(games)").fetchall()}
            bc_expr = "bc_type" if "bc_type" in g_cols else "'UNKNOWN' AS bc_type"
            res_expr = "resolution" if "resolution" in g_cols else "'[64,32,8]' AS resolution"
            rows = cur.execute(
                f"SELECT game_id, {bc_expr}, {res_expr} FROM games ORDER BY created_at ASC, game_id ASC"
            ).fetchall()
            for gid, bc_raw, res_raw in rows:
                s = str(gid)
                if s in seen:
                    continue
                seen.add(s)
                try:
                    res_t = tuple(int(v) for v in json.loads(res_raw))
                except Exception:
                    res_t = (64, 32, 8)
                gkey = (str(bc_raw or "UNKNOWN"), res_t)
                groups.setdefault(gkey, []).append(s)
        finally:
            conn.close()

    rng = random.Random(int(seed))
    train_ids: List[str] = []
    val_ids: List[str] = []
    vf = float(min(max(val_frac, 0.0), 0.5))

    for gkey in sorted(groups.keys()):
        ids = list(groups[gkey])
        rng.shuffle(ids)
        if len(ids) <= 2 or vf <= 0.0:
            train_ids.extend(ids)
        else:
            n_val = max(1, int(round(len(ids) * vf)))
            n_val = min(n_val, len(ids) - 2) if len(ids) >= 3 else 0
            val_ids.extend(ids[:n_val])
            train_ids.extend(ids[n_val:])

    # Guarantee at least 1 val game if total >= 6 and stratified groups were all tiny
    if not val_ids and len(train_ids) >= 6 and vf > 0.0:
        largest_key = max(groups.keys(), key=lambda k: len(groups[k]))
        ids = [g for g in train_ids if g in set(groups[largest_key])]
        if len(ids) >= 2:
            moved = ids[0]
            train_ids.remove(moved)
            val_ids.append(moved)

    return train_ids, val_ids


def build_resolution_balanced_bucket_indices(
    buckets: Dict[Tuple[int, int, int], Sequence[int]],
    res_balance_alpha: float = 0.0,
    max_bucket_repeat: int = 6,
    rng: Optional[np.random.Generator] = None,
) -> Dict[Tuple[int, int, int], np.ndarray]:
    """
    Optionally upsample rare spatial-resolution buckets (`res_balance_alpha > 0`) so
    `48x24x12` / `56x24x12` receive meaningful gradient share alongside `64x32x8`.

    Formula: target_r = min(len_r * max_bucket_repeat, round(N_max * (len_r / N_max)^(1 - alpha))).
    At `alpha = 0.0`, returns original counts untouched.
    """
    gen = rng if rng is not None else np.random.default_rng(42)
    alpha = float(min(max(res_balance_alpha, 0.0), 1.0))
    max_rep = int(max(1, max_bucket_repeat))

    out: Dict[Tuple[int, int, int], np.ndarray] = {}
    if not buckets:
        return out

    max_len = max(len(v) for v in buckets.values())
    for res in sorted(buckets.keys()):
        arr = np.asarray(buckets[res], dtype=np.int64)
        n_r = len(arr)
        if alpha <= 0.0 or n_r == 0 or n_r >= max_len or max_rep <= 1:
            out[res] = arr.copy()
            continue
        ratio = float(n_r) / float(max_len)
        desired = int(round(float(max_len) * (ratio ** (1.0 - alpha))))
        target_n = max(n_r, min(desired, n_r * max_rep))
        reps = (target_n + n_r - 1) // n_r
        expanded = np.tile(arr, reps)[:target_n].copy()
        gen.shuffle(expanded)
        out[res] = expanded
    return out


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 2026,
    tie_band: float = 0.005,
) -> Dict[str, Any]:
    """
    Compute exact paired difference stats and bootstrap 95% CI for `delta = A - B`.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("scores_a and scores_b must be non-empty arrays of identical length")

    deltas = a - b
    n = int(deltas.size)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = deltas[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    wins = int(np.sum(deltas > float(tie_band)))
    ties = int(np.sum(np.abs(deltas) <= float(tie_band)))
    losses = int(np.sum(deltas < -float(tie_band)))

    return {
        "n": n,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_delta": float(deltas.mean()),
        "median_delta": float(np.median(deltas)),
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "tie_band": float(tie_band),
        "n_resamples": int(n_resamples),
    }


def evaluate_blind_verdict(
    connected_count: int,
    total_count: int,
    boot_stats: Dict[str, Any],
) -> str:
    """
    Apply the frozen T1-T6 protocol verdict rule:
      - VITORIA: all connected AND mean_delta > 0 AND ci95_low > 0 AND (wins >= 4/6 or losses == 0)
      - DERROTA: not all connected OR ci95_high < 0
      - EMPATE_TECNICO: all connected and CI95 contains 0 (or insufficient win margin)
    """
    if int(connected_count) < int(total_count):
        return "DERROTA"
    if float(boot_stats["ci95_high"]) < 0.0:
        return "DERROTA"
    min_wins = max(1, int(math.ceil(2.0 * total_count / 3.0)))  # 4/6 for n=6
    if (
        float(boot_stats["mean_delta"]) > 0.0
        and float(boot_stats["ci95_low"]) > 0.0
        and (int(boot_stats["wins"]) >= min_wins or int(boot_stats["losses"]) == 0)
    ):
        return "VITORIA"
    return "EMPATE_TECNICO"

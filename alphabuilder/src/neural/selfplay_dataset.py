"""
PyTorch Datasets & Multi-Resolution Batching for AlphaBuilder v4.0 Stage 6 Self-Play.

Provides:
- `SelfPlayDataset`: Reads Self-Play `games`, `game_steps`, and `fem_probes` SQLite databases,
  extracting normalized MCTS visit distributions (with advantage gating), real FEM
  backpropagated value targets, `log10(Compliance)`, connectivity labels, optional `domain_mask`
  (keep-out regions), and optional `sed_target = log1p(SED_map)` fields.
- `MixedReplayDataset`: Combines `SelfPlayDataset` + `TopologyDatasetV31` (warmup anchor)
  with consistent batch keys and per-epoch synchronized index sampling.
- `BucketedResolutionBatchSampler`: Yields DDP-safe batches grouped by spatial resolution
  `(D, H, W)` so Tier-3 multi-resolution domains train together with 0% zero-padding.
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from alphabuilder.src.logic.mcts.legal_moves import get_legal_moves
from alphabuilder.src.logic.selfplay.v57_training import (
    build_resolution_balanced_bucket_indices,
    compute_awr_game_weights,
    compute_td_lookahead_values,
    is_stop_target_eligible,
    stratified_train_val_game_split,
)
from alphabuilder.src.logic.storage import (
    deserialize_array,
    deserialize_sparse,
    sparse_decode,
)
from alphabuilder.src.neural.augmentation import flip_x, flip_y, flip_z, load_multiplier


_LOG10_9 = float(2.0 * math.log10(3.0))


def _flip_spatial_only(arr: np.ndarray, axis_4d: int) -> np.ndarray:
    ax = axis_4d if arr.ndim == 4 else (axis_4d - 1)
    return np.flip(arr, axis=ax).copy()


def collect_game_ids_from_dbs(db_paths: Sequence[Union[str, Path]]) -> List[str]:
    """Return sorted unique game IDs across one or more self-play SQLite databases."""
    seen: set = set()
    ordered: List[str] = []
    for dbp in db_paths:
        p = Path(dbp)
        if not p.exists():
            continue
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            rows = conn.execute("SELECT game_id FROM games ORDER BY created_at ASC, game_id ASC").fetchall()
            for (gid,) in rows:
                s = str(gid)
                if s not in seen:
                    seen.add(s)
                    ordered.append(s)
        finally:
            conn.close()
    return ordered


class SelfPlayDataset(Dataset):
    """
    Memory-efficient compressed-blob dataset over Self-Play `game_steps` + `fem_probes`.
    Safe under multi-worker `DataLoader` and `DistributedSampler` / `BucketedResolutionBatchSampler`.
    """

    def __init__(
        self,
        db_paths: Sequence[Union[str, Path]],
        allowed_game_ids: Optional[Iterable[str]] = None,
        augment: bool = True,
        include_probes: bool = True,
        phase_filter: Optional[str] = None,
        policy_delta_tol: float = 0.005,
        compute_legal_mask: bool = True,
        load_mult_prob: float = 0.05,
        zero_growth_remove: bool = True,
        enable_selfplay_blueprint: bool = False,
        bp_top_quantile: float = 0.50,
        bp_min_reward: float = 0.25,
        bp_max_volume: float = 0.22,
        bp_min_hollow: float = 0.0,
        policy_min_hollow: float = 0.0,
        p1_policy_min_hollow: float = 0.0,
        hollow_exempt_bcs: Sequence[str] = (),
        require_multisup_connected: bool = False,
        awr_beta: float = 0.0,
        awr_clip_min: float = 0.25,
        awr_clip_max: float = 4.0,
        episode_len_norm: bool = False,
        db_recency_weights: Optional[Sequence[float]] = None,
        multisup_p1_weight: float = 1.0,
        bc_policy_weights: Optional[Dict[str, float]] = None,
        bc_p2_only: bool = False,
        p1_policy_exclude_db_indices: Sequence[int] = (),
        strict_stop_filter: bool = False,
        stop_max_volume: float = 0.140,
        stop_min_hollow: float = 0.20,
        stop_max_p2_steps: int = 92,
        stop_min_score: float = 0.45,
        td_lookahead_alpha: float = 0.0,
        td_lookahead_horizon: int = 4,
        td_lookahead_gamma: float = 0.97,
    ):
        self.db_paths = [Path(p) for p in db_paths]
        self.allowed_game_ids = {str(g) for g in allowed_game_ids} if allowed_game_ids is not None else None
        self.augment = bool(augment)
        self.include_probes = bool(include_probes)
        self.phase_filter = phase_filter
        self.policy_delta_tol = float(policy_delta_tol)
        self.compute_legal_mask = bool(compute_legal_mask)
        self.load_mult_prob = float(load_mult_prob)
        self.zero_growth_remove = bool(zero_growth_remove)
        self.enable_selfplay_blueprint = bool(enable_selfplay_blueprint)
        self.bp_top_quantile = float(min(max(bp_top_quantile, 0.05), 1.0))
        self.bp_min_reward = float(bp_min_reward)
        self.bp_max_volume = float(bp_max_volume)
        self.bp_min_hollow = float(max(0.0, bp_min_hollow))
        self.policy_min_hollow = float(max(0.0, policy_min_hollow))
        self.p1_policy_min_hollow = float(max(0.0, p1_policy_min_hollow))
        self.hollow_exempt_bcs = {str(b).strip().upper() for b in hollow_exempt_bcs if str(b).strip()}
        self.require_multisup_connected = bool(require_multisup_connected)
        self.awr_beta = float(max(0.0, awr_beta))
        self.awr_clip_min = float(max(0.01, awr_clip_min))
        self.awr_clip_max = float(max(self.awr_clip_min, awr_clip_max))
        self.episode_len_norm = bool(episode_len_norm)
        self.db_recency_weights = (
            [float(w) for w in db_recency_weights]
            if db_recency_weights is not None
            else None
        )
        self.multisup_p1_weight = float(max(0.1, multisup_p1_weight))
        self.bc_policy_weights: Dict[str, float] = {
            str(k).strip().upper(): float(max(0.1, v))
            for k, v in (bc_policy_weights or {}).items()
            if str(k).strip()
        }
        self.bc_p2_only = bool(bc_p2_only)
        self.p1_policy_exclude_db_indices = {int(i) for i in p1_policy_exclude_db_indices}
        self.strict_stop_filter = bool(strict_stop_filter)
        self.stop_max_volume = float(stop_max_volume)
        self.stop_min_hollow = float(stop_min_hollow)
        self.stop_max_p2_steps = int(stop_max_p2_steps)
        self.stop_min_score = float(stop_min_score)
        self.td_lookahead_alpha = float(min(max(td_lookahead_alpha, 0.0), 1.0))
        self.td_lookahead_horizon = int(max(1, td_lookahead_horizon))
        self.td_lookahead_gamma = float(min(max(td_lookahead_gamma, 0.0), 1.0))
        self.bp_eligible_games_count: int = 0
        self.bp_eligible_by_bc: Dict[str, int] = {}
        self.p2_policy_masked_games_count: int = 0
        self.p1_policy_masked_games_count: int = 0
        self.multisup_rejected_games_count: int = 0
        self.stop_filtered_games_count: int = 0
        self.game_policy_weights: Dict[str, float] = {}

        self.games: Dict[str, dict] = {}
        self._game_idx_to_id: List[str] = []
        self._blob_buf: bytes = b""
        # Offsets columns: (d0, d1, a0, a1, r0, r1, s0, s1)
        self._offsets: np.ndarray = np.zeros((0, 8), dtype=np.int64)
        self._game_indices: np.ndarray = np.zeros((0,), dtype=np.int32)
        self._phases: np.ndarray = np.zeros((0,), dtype=np.uint8)
        self._is_final: np.ndarray = np.zeros((0,), dtype=np.uint8)
        self._is_connected: np.ndarray = np.zeros((0,), dtype=np.uint8)
        self._values: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._compliances: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._policy_valid_flag: np.ndarray = np.zeros((0,), dtype=np.uint8)
        self._policy_weights: np.ndarray = np.ones((0,), dtype=np.float32)
        self._is_probe: np.ndarray = np.zeros((0,), dtype=np.uint8)

        self._load_all()

    def _load_all(self) -> None:
        buf = bytearray()
        offsets_list: List[Tuple[int, int, int, int, int, int, int, int]] = []
        game_indices_list: List[int] = []
        phases_list: List[int] = []
        final_list: List[int] = []
        conn_list: List[int] = []
        values_list: List[float] = []
        comp_list: List[float] = []
        pol_valid_list: List[int] = []
        probe_list: List[int] = []

        gid_to_idx: Dict[str, int] = {}
        # Candidate best connected state per game for optional KataGo-style self-play Blueprint supervision
        bp_candidates: Dict[str, Tuple[float, bytes, str, Tuple[int, int, int]]] = {}
        game_awr_records: Dict[str, Dict[str, object]] = {}

        for db_idx, db_path in enumerate(self.db_paths):
            if not db_path.exists():
                continue
            db_rec_w = (
                float(self.db_recency_weights[db_idx])
                if (self.db_recency_weights is not None and db_idx < len(self.db_recency_weights))
                else 1.0
            )
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                cur = conn.cursor()
                g_cols = {r[1] for r in cur.execute("PRAGMA table_info(games)").fetchall()}
                dm_expr = "domain_mask_blob" if "domain_mask_blob" in g_cols else "NULL AS domain_mask_blob"
                bc_type_expr = "bc_type" if "bc_type" in g_cols else "'UNKNOWN' AS bc_type"
                cur.execute(
                    f"""
                    SELECT game_id, bc_masks_blob, forces_blob, resolution, final_score, {dm_expr}, {bc_type_expr}
                    FROM games
                    """
                )
                game_meta: Dict[str, Optional[float]] = {}
                for gid, bc_blob, f_blob, res_json, fin_score, dm_blob, bc_type_raw in cur.fetchall():
                    gkey = str(gid)
                    if self.allowed_game_ids is not None and gkey not in self.allowed_game_ids:
                        continue
                    game_meta[gkey] = float(fin_score) if fin_score is not None else None
                    if gkey not in gid_to_idx:
                        bc_raw = deserialize_array(bc_blob)
                        bc_stored = (
                            bc_raw.astype(np.uint8)
                            if np.all((bc_raw == 0) | (bc_raw == 1))
                            else bc_raw.astype(np.float32)
                        )
                        forces = deserialize_array(f_blob).astype(np.float32)
                        resolution = tuple(int(v) for v in json.loads(res_json))
                        dm_arr = (
                            (deserialize_array(dm_blob) > 0.5).astype(np.uint8)
                            if dm_blob
                            else None
                        )
                        gid_to_idx[gkey] = len(self._game_idx_to_id)
                        self._game_idx_to_id.append(gkey)
                        self.games[gkey] = {
                            "bc_masks": bc_stored,
                            "forces": forces,
                            "resolution": resolution,
                            "domain_mask": dm_arr,
                            "bc_type": str(bc_type_raw or "UNKNOWN"),
                            "blueprint": None,
                            "final_volume": None,
                            "final_hollow": None,
                            "n_p2_steps": 0,
                        }

                if not game_meta:
                    continue

                s_cols = {r[1] for r in cur.execute("PRAGMA table_info(game_steps)").fetchall()}
                s_sed_expr = "sed_map_blob" if "sed_map_blob" in s_cols else "NULL AS sed_map_blob"
                cur.execute(
                    f"""
                    SELECT game_id, step, phase, density_blob,
                           mcts_visit_add_blob, mcts_visit_remove_blob,
                           is_connected, compliance_fem, value_target, fem_reward, final_reward, {s_sed_expr}
                    FROM game_steps
                    ORDER BY game_id ASC, step ASC
                    """
                )
                steps_by_game: Dict[str, List[tuple]] = {}
                for row in cur:
                    gkey = str(row[0])
                    if gkey in game_meta:
                        steps_by_game.setdefault(gkey, []).append(row)

                for gkey, rows in steps_by_game.items():
                    g_idx = gid_to_idx[gkey]
                    fin_score = game_meta[gkey]
                    reached_phase2 = any(r[2] == "REFINEMENT" for r in rows)
                    n_rows = len(rows)

                    if self.enable_selfplay_blueprint and reached_phase2:
                        best_bp_r = -1e9
                        best_bp_blob = None
                        for r in rows:
                            _gid, _st, ph_s, d_b, _va, _vr, is_c, _cf, _vt, fr, finr, _sb = r
                            if not bool(is_c) or not d_b:
                                continue
                            sc = None
                            if fr is not None and np.isfinite(fr):
                                sc = float(fr)
                            elif finr is not None and np.isfinite(finr):
                                sc = float(finr)
                            elif fin_score is not None and np.isfinite(fin_score):
                                sc = float(fin_score)
                            if sc is not None and sc >= best_bp_r:
                                best_bp_r = sc
                                best_bp_blob = d_b
                        if best_bp_blob is not None and best_bp_r >= self.bp_min_reward:
                            prev = bp_candidates.get(gkey)
                            if prev is None or best_bp_r > prev[0]:
                                bp_candidates[gkey] = (
                                    best_bp_r,
                                    best_bp_blob,
                                    self.games[gkey]["bc_type"],
                                    self.games[gkey]["resolution"],
                                )

                    game_p2_hollow_ok = True
                    game_p1_hollow_ok = True
                    game_multisup_ok = True
                    n_p2_steps_game = sum(1 for r_p in rows if r_p[2] == "REFINEMENT")
                    self.games[gkey]["n_p2_steps"] = int(n_p2_steps_game)
                    need_last_geom = bool(
                        self.policy_min_hollow > 0.0
                        or self.p1_policy_min_hollow > 0.0
                        or self.require_multisup_connected
                        or self.strict_stop_filter
                    )
                    if reached_phase2 and need_last_geom:
                        from ..logic.selfplay.p2_control import measure_blueprint_truss_quality
                        from ..logic.selfplay.reward import check_structure_connectivity

                        last_conn_blob = None
                        for r_chk in reversed(rows):
                            if r_chk[6]:
                                last_conn_blob = r_chk[3]
                                break
                        if last_conn_blob is not None:
                            last_arr = deserialize_array(last_conn_blob)
                            last_vol = float((last_arr > 0.5).mean())
                            self.games[gkey]["final_volume"] = last_vol
                            if self.policy_min_hollow > 0.0 or self.p1_policy_min_hollow > 0.0 or self.strict_stop_filter:
                                hol_fin, _ = measure_blueprint_truss_quality(last_arr > 0.5)
                                self.games[gkey]["final_hollow"] = float(hol_fin)
                                bc_u = str(self.games[gkey]["bc_type"]).upper()
                                hol_exempt = bc_u in self.hollow_exempt_bcs
                                if (not hol_exempt) and self.policy_min_hollow > 0.0 and hol_fin < self.policy_min_hollow:
                                    game_p2_hollow_ok = False
                                    self.p2_policy_masked_games_count += 1
                                if (not hol_exempt) and self.p1_policy_min_hollow > 0.0 and hol_fin < self.p1_policy_min_hollow:
                                    game_p1_hollow_ok = False
                                    self.p1_policy_masked_games_count += 1
                            if self.require_multisup_connected:
                                g_bc = self.games[gkey]["bc_masks"]
                                g_f = self.games[gkey]["forces"]
                                _, ok_ms = check_structure_connectivity(
                                    last_arr,
                                    {},
                                    threshold=0.5,
                                    bc_masks=(g_bc[0], g_bc[1], g_bc[2]),
                                    forces=(g_f[0], g_f[1], g_f[2]),
                                )
                                if not ok_ms:
                                    game_multisup_ok = False
                                    self.multisup_rejected_games_count += 1
                                    bp_candidates.pop(gkey, None)

                    raw_row_vals: List[float] = []
                    row_phases: List[str] = []
                    row_conns: List[bool] = []
                    for row in rows:
                        _, _step, phase_str, _d_b, _va, _vr, is_conn, _cf, val_tgt, fem_r, fin_r, _sb = row
                        if val_tgt is not None and np.isfinite(val_tgt):
                            v_val = float(val_tgt)
                        elif fem_r is not None and np.isfinite(fem_r):
                            v_val = float(fem_r)
                        elif fin_r is not None and np.isfinite(fin_r):
                            v_val = float(fin_r)
                        elif fin_score is not None and np.isfinite(fin_score):
                            v_val = float(fin_score)
                        else:
                            v_val = -1.0
                        raw_row_vals.append(float(np.clip(v_val, -1.0, 1.0)))
                        row_phases.append(str(phase_str))
                        row_conns.append(bool(is_conn))

                    adj_row_vals = (
                        compute_td_lookahead_values(
                            row_phases,
                            row_conns,
                            raw_row_vals,
                            alpha=self.td_lookahead_alpha,
                            horizon=self.td_lookahead_horizon,
                            gamma=self.td_lookahead_gamma,
                        )
                        if self.td_lookahead_alpha > 0.0
                        else raw_row_vals
                    )

                    n_pol_ok_game = 0
                    for i, row in enumerate(rows):
                        _, _step, phase_str, d_blob, va_blob, vr_blob, is_conn, comp_fem, val_tgt, fem_r, fin_r, sed_blob = row
                        if self.phase_filter and phase_str != self.phase_filter:
                            continue

                        has_visits = bool((va_blob and len(va_blob) > 0) or (vr_blob and len(vr_blob) > 0))
                        v_val = adj_row_vals[i]

                        pol_ok = False
                        if has_visits:
                            if phase_str == "GROWTH":
                                pol_ok = bool(
                                    (db_idx not in self.p1_policy_exclude_db_indices)
                                    and reached_phase2
                                    and (fin_score is None or fin_score > -0.80)
                                    and game_p1_hollow_ok
                                    and game_multisup_ok
                                )
                            else:
                                next_fem = None
                                if i + 1 < n_rows and rows[i + 1][2] == "REFINEMENT":
                                    nxt = rows[i + 1][9]
                                    if nxt is not None and np.isfinite(nxt):
                                        next_fem = float(nxt)
                                cur_ok = bool(is_conn and fem_r is not None and np.isfinite(fem_r) and float(fem_r) > -0.99)
                                delta_ok = (next_fem is None) or (fem_r is not None and next_fem >= float(fem_r) - self.policy_delta_tol)
                                pol_ok = cur_ok and delta_ok and game_p2_hollow_ok and game_multisup_ok
                        if pol_ok:
                            n_pol_ok_game += 1

                        d0 = len(buf)
                        buf.extend(d_blob)
                        d1 = len(buf)
                        a0 = len(buf)
                        if va_blob and pol_ok:
                            buf.extend(va_blob)
                        a1 = len(buf)
                        r0 = len(buf)
                        if vr_blob and pol_ok:
                            buf.extend(vr_blob)
                        r1 = len(buf)
                        s0 = len(buf)
                        if sed_blob and is_conn:
                            buf.extend(sed_blob)
                        s1 = len(buf)

                        offsets_list.append((d0, d1, a0, a1, r0, r1, s0, s1))
                        game_indices_list.append(g_idx)
                        phases_list.append(0 if phase_str == "GROWTH" else 1)
                        final_list.append(1 if i == n_rows - 1 else 0)
                        conn_list.append(1 if is_conn else 0)
                        values_list.append(v_val)
                        comp_val = float(comp_fem) if (comp_fem is not None and np.isfinite(comp_fem) and float(comp_fem) > 0.0) else float("nan")
                        comp_list.append(comp_val)
                        pol_valid_list.append(1 if pol_ok else 0)
                        probe_list.append(0)

                    game_awr_records[gkey] = {
                        "game_id": gkey,
                        "group_key": (self.games[gkey]["bc_type"], self.games[gkey]["resolution"]),
                        "score": fin_score,
                        "n_pol_steps": n_pol_ok_game,
                        "recency_weight": db_rec_w,
                        "connected": bool(reached_phase2 and game_multisup_ok and (fin_score is not None and fin_score > -0.80)),
                    }

                if self.include_probes and self.phase_filter in (None, "REFINEMENT"):
                    has_probes = cur.execute(
                        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='fem_probes'"
                    ).fetchone()[0]
                    if has_probes:
                        p_cols = {r[1] for r in cur.execute("PRAGMA table_info(fem_probes)").fetchall()}
                        p_sed_expr = "sed_map_blob" if "sed_map_blob" in p_cols else "NULL AS sed_map_blob"
                        cur.execute(
                            f"""
                            SELECT game_id, density_blob, is_connected, compliance_fem, fem_reward, {p_sed_expr}
                            FROM fem_probes
                            ORDER BY id ASC
                            """
                        )
                        for gkey_raw, d_blob, is_conn, comp_fem, fem_r, sed_blob in cur:
                            gkey = str(gkey_raw)
                            if gkey not in gid_to_idx:
                                continue
                            if fem_r is None or not np.isfinite(fem_r):
                                continue
                            g_idx = gid_to_idx[gkey]
                            d0 = len(buf)
                            buf.extend(d_blob)
                            d1 = len(buf)
                            s0 = len(buf)
                            if sed_blob and is_conn:
                                buf.extend(sed_blob)
                            s1 = len(buf)
                            offsets_list.append((d0, d1, d1, d1, d1, d1, s0, s1))
                            game_indices_list.append(g_idx)
                            phases_list.append(1)
                            final_list.append(0)
                            conn_list.append(1 if is_conn else 0)
                            values_list.append(float(np.clip(float(fem_r), -1.0, 1.0)))
                            comp_val = float(comp_fem) if (comp_fem is not None and np.isfinite(comp_fem) and float(comp_fem) > 0.0) else float("nan")
                            comp_list.append(comp_val)
                            pol_valid_list.append(0)
                            probe_list.append(1)
            finally:
                conn.close()

        if self.enable_selfplay_blueprint and bp_candidates:
            from ..logic.selfplay.p2_control import measure_blueprint_truss_quality

            by_group: Dict[Tuple[str, Tuple[int, int, int]], List[Tuple[float, str, np.ndarray]]] = {}
            for gkey, (sc, blob, bc_t, res) in bp_candidates.items():
                arr = deserialize_array(blob)
                mask_u8 = (arr > 0.5).astype(np.uint8)
                vol = float(mask_u8.mean())
                if 0.01 <= vol <= self.bp_max_volume:
                    if self.bp_min_hollow > 0.0 and str(bc_t).upper() not in self.hollow_exempt_bcs:
                        hol_bp, _ = measure_blueprint_truss_quality(mask_u8 > 0)
                        if hol_bp < self.bp_min_hollow:
                            continue
                    by_group.setdefault((bc_t, res), []).append((sc, gkey, mask_u8))
            for (bc_t, _res), items in by_group.items():
                items.sort(key=lambda x: x[0], reverse=True)
                keep_n = max(1, int(math.ceil(len(items) * self.bp_top_quantile)))
                for _sc, gkey, mask_u8 in items[:keep_n]:
                    self.games[gkey]["blueprint"] = mask_u8
                    self.bp_eligible_games_count += 1
                    self.bp_eligible_by_bc[bc_t] = self.bp_eligible_by_bc.get(bc_t, 0) + 1

        self._blob_buf = bytes(buf)
        self._offsets = np.asarray(offsets_list, dtype=np.int64) if offsets_list else np.zeros((0, 8), dtype=np.int64)
        self._game_indices = np.asarray(game_indices_list, dtype=np.int32)
        self._phases = np.asarray(phases_list, dtype=np.uint8)
        self._is_final = np.asarray(final_list, dtype=np.uint8)
        self._is_connected = np.asarray(conn_list, dtype=np.uint8)
        self._values = np.asarray(values_list, dtype=np.float32)
        self._compliances = np.asarray(comp_list, dtype=np.float32)
        self._policy_valid_flag = np.asarray(pol_valid_list, dtype=np.uint8)
        self._is_probe = np.asarray(probe_list, dtype=np.uint8)

        # Compute v5.7 family-normalized AWR + episode-length + recency policy weights.
        # CRITICAL: Phase-1 GROWTH steps are protected from Phase-2 AWR / episode-length
        # down-weighting (using DB recency weight, boosted by `multisup_p1_weight` on
        # multi-support BCs BRIDGE_MBB / DUAL_PAD_CLAMP) so multi-support connection (G1/G2)
        # is never starved by long 96-step Phase-2 trajectories or multires upsampling.
        use_weights = bool(
            self.awr_beta > 0.0
            or self.episode_len_norm
            or abs(self.multisup_p1_weight - 1.0) > 1e-6
            or bool(self.bc_policy_weights)
            or (self.db_recency_weights is not None and any(abs(w - 1.0) > 1e-6 for w in self.db_recency_weights))
        )
        multisup_bcs = {"BRIDGE_MBB", "DUAL_PAD_CLAMP"}
        if use_weights and game_awr_records:
            self.game_policy_weights = compute_awr_game_weights(
                list(game_awr_records.values()),
                awr_beta=self.awr_beta,
                episode_len_norm=self.episode_len_norm,
                clip_min=self.awr_clip_min,
                clip_max=self.awr_clip_max,
            )
            max_bc_mult = max(self.bc_policy_weights.values(), default=1.0)
            p2_cap = max(self.awr_clip_max, self.awr_clip_max * max_bc_mult)
            if self.bc_policy_weights:
                for gid in list(self.game_policy_weights.keys()):
                    bc_u = str(self.games[gid]["bc_type"]).upper()
                    bc_m = self.bc_policy_weights.get(bc_u, 1.0)
                    if abs(bc_m - 1.0) > 1e-6:
                        self.game_policy_weights[gid] = float(
                            min(p2_cap, max(self.awr_clip_min, self.game_policy_weights[gid] * bc_m))
                        )
            game_rec_map = {
                gid: float(max(self.awr_clip_min, min(self.awr_clip_max, rec.get("recency_weight", 1.0))))
                for gid, rec in game_awr_records.items()
            }
            p1_weights_by_gid: Dict[str, float] = {}
            if self.bc_p2_only:
                p1_cap = float(min(4.0, max(self.awr_clip_max, self.multisup_p1_weight * 1.5)))
            else:
                p1_cap = max(self.awr_clip_max, self.multisup_p1_weight * max_bc_mult * 2.0)
            for gid in game_awr_records:
                w_p1 = game_rec_map.get(gid, 1.0)
                bc_u = str(self.games[gid]["bc_type"]).upper()
                if bc_u in multisup_bcs:
                    w_p1 = w_p1 * self.multisup_p1_weight
                if (not self.bc_p2_only) and (bc_u in self.bc_policy_weights):
                    w_p1 = w_p1 * self.bc_policy_weights[bc_u]
                p1_weights_by_gid[gid] = float(min(p1_cap, w_p1))
            self._policy_weights = np.asarray(
                [
                    (
                        p1_weights_by_gid.get(self._game_idx_to_id[int(gi)], 1.0)
                        if int(ph) == 0
                        else self.game_policy_weights.get(self._game_idx_to_id[int(gi)], 1.0)
                    )
                    for gi, ph in zip(self._game_indices, self._phases)
                ],
                dtype=np.float32,
            )
        else:
            self.game_policy_weights = {g: 1.0 for g in self._game_idx_to_id}
            self._policy_weights = np.ones((len(self._game_indices),), dtype=np.float32)

    def get_sample_resolution(self, idx: int) -> Tuple[int, int, int]:
        gid = self._game_idx_to_id[int(self._game_indices[idx])]
        return self.games[gid]["resolution"]

    def __len__(self) -> int:
        return int(self._values.shape[0])

    def get_memory_usage_mb(self) -> float:
        total = len(self._blob_buf)
        for g in self.games.values():
            total += g["bc_masks"].nbytes + g["forces"].nbytes
            if g["domain_mask"] is not None:
                total += g["domain_mask"].nbytes
            if g.get("blueprint") is not None:
                total += g["blueprint"].nbytes
        for arr in (self._offsets, self._game_indices, self._phases, self._values, self._compliances):
            total += arr.nbytes
        return total / (1024.0 * 1024.0)

    def __getitem__(self, idx: int) -> dict:
        gid = self._game_idx_to_id[int(self._game_indices[idx])]
        ginfo = self.games[gid]
        resolution = ginfo["resolution"]

        d0, d1, a0, a1, r0, r1, s0, s1 = [int(v) for v in self._offsets[idx]]
        density = deserialize_array(self._blob_buf[d0:d1]).astype(np.float32)
        if a1 > a0:
            add_idx, add_val = deserialize_sparse(self._blob_buf[a0:a1])
            policy_add = sparse_decode(add_idx, add_val, resolution)
        else:
            policy_add = np.zeros(resolution, dtype=np.float32)
        if r1 > r0:
            rem_idx, rem_val = deserialize_sparse(self._blob_buf[r0:r1])
            policy_remove = sparse_decode(rem_idx, rem_val, resolution)
        else:
            policy_remove = np.zeros(resolution, dtype=np.float32)

        if s1 > s0:
            sed_raw = deserialize_array(self._blob_buf[s0:s1]).astype(np.float32)
            sed_target = np.log1p(np.maximum(0.0, sed_raw))[None]
            sed_valid = True
        else:
            sed_target = np.zeros((1, *resolution), dtype=np.float32)
            sed_valid = False

        if ginfo["domain_mask"] is not None:
            domain_mask = ginfo["domain_mask"].astype(np.float32)[None]
        else:
            domain_mask = np.ones((1, *resolution), dtype=np.float32)

        bc_masks = ginfo["bc_masks"].astype(np.float32)
        forces = ginfo["forces"].astype(np.float32)
        state = np.concatenate([density[None], bc_masks, forces], axis=0).astype(np.float32)
        policy = np.stack([policy_add, policy_remove], axis=0).astype(np.float32)
        bp_arr = ginfo.get("blueprint")
        if self.enable_selfplay_blueprint and bp_arr is not None and (not bool(self._is_probe[idx])):
            blueprint = bp_arr.astype(np.float32)[None]
            bp_valid = bool(blueprint.sum() > 0.0)
        else:
            blueprint = np.zeros((1, *resolution), dtype=np.float32)
            bp_valid = False

        value = float(self._values[idx])
        phase = "GROWTH" if int(self._phases[idx]) == 0 else "REFINEMENT"
        is_final = bool(self._is_final[idx])
        is_connected = bool(self._is_connected[idx])
        comp_raw = float(self._compliances[idx])
        comp_valid = bool(np.isfinite(comp_raw) and comp_raw > 0.0 and is_connected)
        log_compliance = float(math.log10(comp_raw)) if comp_valid else 0.0
        conn_target = 1.0 if is_connected else 0.0
        conn_valid = True
        pol_ok = bool(self._policy_valid_flag[idx])

        if self.augment:
            if (
                phase == "REFINEMENT"
                and is_connected
                and self.load_mult_prob > 0.0
                and np.random.random() < self.load_mult_prob
            ):
                new_state, new_pol, new_val = load_multiplier(state, policy, value, k=3.0)
                if new_val != value:
                    state, policy, value = new_state, new_pol, new_val
                    pol_ok = True
                    # Original 1x blueprint no longer describes optimal 3x design
                    bp_valid = False
                    if comp_valid:
                        log_compliance += _LOG10_9
                    if sed_valid:
                        # Linear elasticity scaling under 3F: SED(3F) = 9 * SED(F)
                        sed_raw_scaled = np.expm1(sed_target) * 9.0
                        sed_target = np.log1p(np.maximum(0.0, sed_raw_scaled)).astype(np.float32)

            if np.random.random() < 0.5:
                state, policy, domain_mask = flip_x(state, policy, domain_mask)
                sed_target = _flip_spatial_only(sed_target, 1)
                if bp_valid:
                    blueprint = _flip_spatial_only(blueprint, 1)
            if np.random.random() < 0.5:
                state, policy, domain_mask = flip_y(state, policy, domain_mask)
                sed_target = _flip_spatial_only(sed_target, 2)
                if bp_valid:
                    blueprint = _flip_spatial_only(blueprint, 2)
            if np.random.random() < 0.5:
                state, policy, domain_mask = flip_z(state, policy, domain_mask)
                sed_target = _flip_spatial_only(sed_target, 3)
                if bp_valid:
                    blueprint = _flip_spatial_only(blueprint, 3)

        if self.compute_legal_mask and state.shape[0] >= 7:
            valid_add, valid_remove = get_legal_moves(
                state[0],
                threshold=0.5,
                bc_masks=(state[1], state[2], state[3]),
                forces=(state[4], state[5], state[6]),
                domain_mask=domain_mask[0],
            )
            if phase == "GROWTH" and self.zero_growth_remove:
                valid_remove = np.zeros_like(valid_remove)
            legal_mask = np.stack([valid_add, valid_remove], axis=0).astype(np.float32)
        else:
            legal_mask = np.ones_like(policy, dtype=np.float32)

        masked_pol = np.maximum(0.0, policy) * legal_mask
        add_mass = float(masked_pol[0].sum())
        rem_mass = float(masked_pol[1].sum())
        pol_sum = add_mass + rem_mass
        if pol_ok and pol_sum > 1e-6:
            policy = (masked_pol / pol_sum).astype(np.float32)
            policy_mask = 1.0
            op_target = np.array([add_mass / pol_sum, rem_mass / pol_sum, 0.0], dtype=np.float32)
            op_mask = 1.0
        elif is_stop_target_eligible(
            is_final=is_final,
            is_connected=is_connected,
            is_probe=bool(self._is_probe[idx]),
            phase=phase,
            value=value,
            strict_stop_filter=self.strict_stop_filter,
            final_volume=ginfo.get("final_volume"),
            final_hollow=ginfo.get("final_hollow"),
            n_p2_steps=int(ginfo.get("n_p2_steps", 0)),
            bc_type=str(ginfo.get("bc_type", "")),
            stop_max_volume=self.stop_max_volume,
            stop_min_hollow=self.stop_min_hollow,
            stop_max_p2_steps=self.stop_max_p2_steps,
            stop_min_score=self.stop_min_score,
        ):
            policy = np.zeros_like(policy, dtype=np.float32)
            policy_mask = 0.0
            op_target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            op_mask = 1.0
        else:
            policy = np.zeros_like(policy, dtype=np.float32)
            policy_mask = 0.0
            op_target = np.array([0.5, 0.5, 0.0], dtype=np.float32)
            op_mask = 0.0

        pol_w = float(self._policy_weights[idx]) if idx < len(self._policy_weights) else 1.0

        return {
            "state": torch.from_numpy(np.ascontiguousarray(state)).float(),
            "domain_mask": torch.from_numpy(np.ascontiguousarray(domain_mask)).float(),
            "policy": torch.from_numpy(np.ascontiguousarray(policy)).float(),
            "legal_mask": torch.from_numpy(np.ascontiguousarray(legal_mask)).float(),
            "policy_mask": torch.tensor(policy_mask, dtype=torch.float32),
            "policy_weight": torch.tensor(pol_w, dtype=torch.float32),
            "value": torch.tensor([value], dtype=torch.float32),
            "blueprint": torch.from_numpy(np.ascontiguousarray(blueprint)).float(),
            "blueprint_mask": torch.tensor(1.0 if bp_valid else 0.0, dtype=torch.float32),
            "log_compliance": torch.tensor([log_compliance], dtype=torch.float32),
            "compliance_mask": torch.tensor(1.0 if comp_valid else 0.0, dtype=torch.float32),
            "conn_target": torch.tensor([conn_target], dtype=torch.float32),
            "conn_mask": torch.tensor(1.0 if conn_valid else 0.0, dtype=torch.float32),
            "sed_target": torch.from_numpy(np.ascontiguousarray(sed_target)).float(),
            "sed_mask": torch.tensor(1.0 if (sed_valid and is_connected) else 0.0, dtype=torch.float32),
            "op_target": torch.from_numpy(op_target).float(),
            "op_mask": torch.tensor(op_mask, dtype=torch.float32),
            "phase": phase,
            "is_final": is_final,
            "is_connected": is_connected,
        }


class MixedReplayDataset(Dataset):
    """
    Epoch-resampled replay buffer mixing `SelfPlayDataset` and `TopologyDatasetV31` (warmup anchor).

    Call `set_epoch(epoch)` before iterating each epoch so all DDP ranks share an identical,
    deterministic index permutation table and consistent tensor keys across sources.
    """

    def __init__(
        self,
        selfplay_ds: Optional[SelfPlayDataset],
        warmup_ds: Optional[Dataset],
        selfplay_fraction: float = 0.60,
        min_epoch_samples: int = 12000,
        max_sp_repeat: int = 4,
        seed: int = 42,
    ):
        self.selfplay_ds = selfplay_ds
        self.warmup_ds = warmup_ds
        self.selfplay_fraction = float(min(max(selfplay_fraction, 0.0), 1.0))
        self.min_epoch_samples = int(max(1, min_epoch_samples))
        self.max_sp_repeat = int(max(1, max_sp_repeat))
        self.seed = int(seed)

        self._plan_is_sp: np.ndarray = np.zeros((0,), dtype=bool)
        self._plan_idx: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        rng = np.random.default_rng(self.seed + int(epoch) * 1009)
        n_sp_avail = len(self.selfplay_ds) if self.selfplay_ds is not None else 0
        n_wu_avail = len(self.warmup_ds) if self.warmup_ds is not None else 0

        if n_sp_avail == 0 and n_wu_avail == 0:
            self._plan_is_sp = np.zeros((0,), dtype=bool)
            self._plan_idx = np.zeros((0,), dtype=np.int64)
            return

        if n_sp_avail == 0:
            n_wu = min(n_wu_avail, self.min_epoch_samples)
            self._plan_is_sp = np.zeros((n_wu,), dtype=bool)
            self._plan_idx = rng.choice(n_wu_avail, size=n_wu, replace=False).astype(np.int64)
            return

        if n_wu_avail == 0 or self.selfplay_fraction >= 1.0:
            target_sp = min(n_sp_avail * self.max_sp_repeat, max(n_sp_avail, self.min_epoch_samples))
            reps = (target_sp + n_sp_avail - 1) // n_sp_avail
            sp_idx = np.tile(np.arange(n_sp_avail, dtype=np.int64), reps)[:target_sp]
            rng.shuffle(sp_idx)
            self._plan_is_sp = np.ones((len(sp_idx),), dtype=bool)
            self._plan_idx = sp_idx
            return

        target_sp_raw = int(round(self.selfplay_fraction * self.min_epoch_samples))
        n_sp = max(n_sp_avail, min(target_sp_raw, n_sp_avail * self.max_sp_repeat))
        n_wu_desired = int(round(n_sp * (1.0 - self.selfplay_fraction) / max(self.selfplay_fraction, 1e-6)))
        n_wu = max(1, min(n_wu_avail, n_wu_desired))

        reps = (n_sp + n_sp_avail - 1) // n_sp_avail
        sp_idx = np.tile(np.arange(n_sp_avail, dtype=np.int64), reps)[:n_sp]
        wu_idx = rng.choice(n_wu_avail, size=n_wu, replace=False).astype(np.int64)

        is_sp = np.concatenate([np.ones(n_sp, dtype=bool), np.zeros(n_wu, dtype=bool)])
        indices = np.concatenate([sp_idx, wu_idx])
        perm = rng.permutation(len(indices))
        self._plan_is_sp = is_sp[perm]
        self._plan_idx = indices[perm]

    def get_sample_resolution(self, idx: int) -> Tuple[int, int, int]:
        src_idx = int(self._plan_idx[idx])
        if bool(self._plan_is_sp[idx]):
            assert self.selfplay_ds is not None
            return self.selfplay_ds.get_sample_resolution(src_idx)
        assert self.warmup_ds is not None
        if hasattr(self.warmup_ds, "schema_version") and getattr(self.warmup_ds, "schema_version") == "v2":
            ep_id = self.warmup_ds._ep_idx_to_id[int(self.warmup_ds._ep_indices[src_idx])]  # type: ignore[attr-defined]
            return self.warmup_ds.episodes[ep_id]["resolution"]  # type: ignore[attr-defined]
        return (64, 32, 8)

    def __len__(self) -> int:
        return int(self._plan_idx.shape[0])

    def __getitem__(self, idx: int) -> dict:
        src_idx = int(self._plan_idx[idx])
        if bool(self._plan_is_sp[idx]):
            assert self.selfplay_ds is not None
            return self.selfplay_ds[src_idx]
        assert self.warmup_ds is not None
        sample = self.warmup_ds[src_idx]
        _, D, H, W = sample["state"].shape
        if "domain_mask" not in sample:
            sample["domain_mask"] = torch.ones((1, D, H, W), dtype=torch.float32)
        if "sed_target" not in sample:
            sample["sed_target"] = torch.zeros((1, D, H, W), dtype=torch.float32)
        if "sed_mask" not in sample:
            sample["sed_mask"] = torch.tensor(0.0, dtype=torch.float32)
        if "op_target" not in sample:
            sample["op_target"] = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float32)
        if "op_mask" not in sample:
            sample["op_mask"] = torch.tensor(0.0, dtype=torch.float32)
        if "policy_weight" not in sample:
            sample["policy_weight"] = torch.tensor(1.0, dtype=torch.float32)
        return sample


class BucketedResolutionBatchSampler(Sampler[List[int]]):
    """
    Groups dataset indices by spatial `(D, H, W)` resolution before yielding batches so
    multi-resolution Tier-3 domains train cleanly alongside `(64, 32, 8)` with 0% padding.
    Supports distributed DDP sharding (`rank`, `world_size`) and optional v5.7 rare-resolution
    temperature upsampling (`res_balance_alpha`).
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        res_balance_alpha: float = 0.0,
        max_bucket_repeat: int = 6,
    ):
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.seed = int(seed)
        self.res_balance_alpha = float(min(max(res_balance_alpha, 0.0), 1.0))
        self.max_bucket_repeat = int(max(1, max_bucket_repeat))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_batches(self) -> List[List[int]]:
        n = len(self.dataset)
        buckets: Dict[Tuple[int, int, int], List[int]] = {}
        get_res = getattr(self.dataset, "get_sample_resolution", None)
        for idx in range(n):
            res = get_res(idx) if callable(get_res) else (64, 32, 8)
            buckets.setdefault(tuple(int(v) for v in res), []).append(idx)  # type: ignore[arg-type]

        rng = np.random.default_rng(self.seed + self.epoch * 7919)
        if self.res_balance_alpha > 0.0:
            balanced = build_resolution_balanced_bucket_indices(
                buckets,
                res_balance_alpha=self.res_balance_alpha,
                max_bucket_repeat=self.max_bucket_repeat,
                rng=rng,
            )
        else:
            balanced = {res: np.asarray(idxs, dtype=np.int64) for res, idxs in buckets.items()}

        batches: List[List[int]] = []
        for _res, arr in sorted(balanced.items()):
            if self.shuffle:
                rng.shuffle(arr)
            for start in range(0, len(arr), self.batch_size):
                chunk = arr[start : start + self.batch_size]
                if len(chunk) < self.batch_size and self.drop_last:
                    continue
                batches.append(chunk.tolist())

        if self.shuffle and len(batches) > 1:
            perm = rng.permutation(len(batches))
            batches = [batches[int(p)] for p in perm]

        if self.world_size > 1 and batches:
            # Make batch count divisible across DDP ranks cleanly to prevent NCCL barriers from hanging
            if len(batches) < self.world_size:
                reps = (self.world_size + len(batches) - 1) // len(batches)
                batches = (batches * reps)[: self.world_size]
            usable = (len(batches) // self.world_size) * self.world_size
            if usable > 0:
                batches = batches[:usable]
            batches = batches[self.rank :: self.world_size]

        return batches

    def __iter__(self) -> Iterator[List[int]]:
        return iter(self._build_batches())

    def __len__(self) -> int:
        return len(self._build_batches())


class CounterfactualPairDataset(Dataset):
    """
    Training-only dataset of counterfactual sibling state pairs `(s_a, s_b)` originating
    from the same `(game_id, step)` in Phase 2 (`game_steps` + `fem_probes`).

    Applies identical random spatial flips to both states in a pair and supports
    `BucketedResolutionBatchSampler` via `get_sample_resolution(idx)`.
    """

    def __init__(
        self,
        db_paths: Sequence[Union[str, Path]],
        allowed_game_ids: Optional[Iterable[str]] = None,
        augment: bool = True,
        min_delta: float = 0.0005,
        max_pairs_per_step: int = 4,
    ):
        self.db_paths = [Path(p) for p in db_paths]
        self.allowed_game_ids = {str(g) for g in allowed_game_ids} if allowed_game_ids is not None else None
        self.augment = bool(augment)
        self.min_delta = float(min_delta)
        self.max_pairs_per_step = max(1, int(max_pairs_per_step))

        self.games: Dict[str, dict] = {}
        self._game_idx_to_id: List[str] = []
        self._blob_buf: bytes = b""
        # Offsets per pair: (a0, a1, b0, b1)
        self._offsets: np.ndarray = np.zeros((0, 4), dtype=np.int64)
        self._game_indices: np.ndarray = np.zeros((0,), dtype=np.int32)
        self._val_a: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._val_b: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._comp_a: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._comp_b: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._is_sibling_pair: np.ndarray = np.zeros((0,), dtype=np.uint8)

        self._load_pairs()

    def _load_pairs(self) -> None:
        buf = bytearray()
        offsets_list: List[Tuple[int, int, int, int]] = []
        gidx_list: List[int] = []
        va_list: List[float] = []
        vb_list: List[float] = []
        ca_list: List[float] = []
        cb_list: List[float] = []
        sib_list: List[int] = []

        gid_to_idx: Dict[str, int] = {}

        for db_path in self.db_paths:
            if not db_path.exists():
                continue
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                cur = conn.cursor()
                has_probes = cur.execute(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='fem_probes'"
                ).fetchone()[0]
                if not has_probes:
                    continue

                g_cols = {r[1] for r in cur.execute("PRAGMA table_info(games)").fetchall()}
                dm_expr = "domain_mask_blob" if "domain_mask_blob" in g_cols else "NULL AS domain_mask_blob"
                cur.execute(f"SELECT game_id, bc_masks_blob, forces_blob, resolution, {dm_expr} FROM games")
                active_gids: set = set()
                for gid, bc_blob, f_blob, res_json, dm_blob in cur.fetchall():
                    gkey = str(gid)
                    if self.allowed_game_ids is not None and gkey not in self.allowed_game_ids:
                        continue
                    active_gids.add(gkey)
                    if gkey not in gid_to_idx:
                        bc_raw = deserialize_array(bc_blob)
                        bc_stored = (
                            bc_raw.astype(np.uint8)
                            if np.all((bc_raw == 0) | (bc_raw == 1))
                            else bc_raw.astype(np.float32)
                        )
                        forces = deserialize_array(f_blob).astype(np.float32)
                        resolution = tuple(int(v) for v in json.loads(res_json))
                        dm_arr = (deserialize_array(dm_blob) > 0.5).astype(np.uint8) if dm_blob else None
                        gid_to_idx[gkey] = len(self._game_idx_to_id)
                        self._game_idx_to_id.append(gkey)
                        self.games[gkey] = {
                            "bc_masks": bc_stored,
                            "forces": forces,
                            "resolution": resolution,
                            "domain_mask": dm_arr,
                        }

                if not active_gids:
                    continue

                # Load connected Phase-2 game_steps indexed by (game_id, step)
                cur.execute(
                    """
                    SELECT game_id, step, density_blob, compliance_fem, volume_fraction, fem_reward
                    FROM game_steps
                    WHERE phase = 'REFINEMENT' AND is_connected = 1 AND fem_reward IS NOT NULL AND fem_reward > -0.99
                    ORDER BY game_id ASC, step ASC
                    """
                )
                steps_by_game: Dict[str, List[Tuple[int, bytes, float, float, float]]] = {}
                for gkey_raw, st, d_blob, comp_f, vol_f, fem_r in cur:
                    gkey = str(gkey_raw)
                    if gkey not in active_gids or not np.isfinite(fem_r):
                        continue
                    c_val = float(comp_f) if (comp_f is not None and np.isfinite(comp_f) and float(comp_f) > 0.0) else float("nan")
                    steps_by_game.setdefault(gkey, []).append(
                        (int(st), bytes(d_blob), c_val, float(vol_f or 0.0), float(np.clip(float(fem_r), -1.0, 1.0)))
                    )

                # Load connected fem_probes indexed by (game_id, step)
                cur.execute(
                    """
                    SELECT game_id, step, probe_type, density_blob, compliance_fem, volume_fraction, fem_reward
                    FROM fem_probes
                    WHERE is_connected = 1 AND fem_reward IS NOT NULL AND fem_reward > -0.99
                    ORDER BY id ASC
                    """
                )
                probes_by_key: Dict[Tuple[str, int], List[Tuple[str, bytes, float, float, float]]] = {}
                for gkey_raw, st, ptype, d_blob, comp_f, vol_f, fem_r in cur:
                    gkey = str(gkey_raw)
                    if gkey not in active_gids or not np.isfinite(fem_r):
                        continue
                    c_val = float(comp_f) if (comp_f is not None and np.isfinite(comp_f) and float(comp_f) > 0.0) else float("nan")
                    probes_by_key.setdefault((gkey, int(st)), []).append(
                        (str(ptype), bytes(d_blob), c_val, float(vol_f or 0.0), float(np.clip(float(fem_r), -1.0, 1.0)))
                    )

                for gkey, s_rows in steps_by_game.items():
                    g_idx = gid_to_idx[gkey]
                    step_map = {r[0]: r for r in s_rows}
                    step_order = [r[0] for r in s_rows]
                    next_step_map = {step_order[i]: step_map[step_order[i + 1]] for i in range(len(step_order) - 1)}

                    for st, cur_blob, cur_c, cur_v, cur_r in s_rows:
                        p_list = probes_by_key.get((gkey, st))
                        if not p_list:
                            continue

                        # Collect unique sibling children of step `st`
                        siblings: List[Tuple[bytes, float, float, float]] = []
                        seen_blobs: set = set()
                        nxt = next_step_map.get(st)
                        if nxt is not None and nxt[1] != cur_blob:
                            seen_blobs.add(nxt[1])
                            siblings.append((nxt[1], nxt[2], nxt[3], nxt[4]))
                        for _ptype, p_blob, p_c, p_v, p_r in p_list:
                            if p_blob != cur_blob and p_blob not in seen_blobs:
                                seen_blobs.add(p_blob)
                                siblings.append((p_blob, p_c, p_v, p_r))

                        cand_pairs: List[Tuple[float, int, Tuple[bytes, float, float], Tuple[bytes, float, float]]] = []
                        # Priority 1: Sibling vs Sibling (especially opposite volume direction: REM vs ADD!)
                        for i in range(len(siblings)):
                            bi, ci, vi, ri = siblings[i]
                            for j in range(i + 1, len(siblings)):
                                bj, cj, vj, rj = siblings[j]
                                dr = abs(ri - rj)
                                if dr < self.min_delta:
                                    continue
                                opp_vol = ((vi - cur_v) * (vj - cur_v)) < 0.0
                                priority = (2.0 if opp_vol else 1.0) + min(dr, 0.25)
                                cand_pairs.append((priority, 1, (bi, ci, ri), (bj, cj, rj)))

                        # Priority 2: Parent `st` vs best sibling probe (teaches exact step delta)
                        for bi, ci, _vi, ri in siblings:
                            dr = abs(ri - cur_r)
                            if dr >= self.min_delta:
                                cand_pairs.append((0.5 + min(dr, 0.25), 0, (cur_blob, cur_c, cur_r), (bi, ci, ri)))

                        cand_pairs.sort(key=lambda x: x[0], reverse=True)
                        for _, is_sib, (ba, ca, ra), (bb, cb, rb) in cand_pairs[: self.max_pairs_per_step]:
                            a0 = len(buf)
                            buf.extend(ba)
                            a1 = len(buf)
                            b0 = len(buf)
                            buf.extend(bb)
                            b1 = len(buf)
                            offsets_list.append((a0, a1, b0, b1))
                            gidx_list.append(g_idx)
                            va_list.append(ra)
                            vb_list.append(rb)
                            ca_list.append(ca)
                            cb_list.append(cb)
                            sib_list.append(is_sib)
            finally:
                conn.close()

        self._blob_buf = bytes(buf)
        self._offsets = np.asarray(offsets_list, dtype=np.int64) if offsets_list else np.zeros((0, 4), dtype=np.int64)
        self._game_indices = np.asarray(gidx_list, dtype=np.int32)
        self._val_a = np.asarray(va_list, dtype=np.float32)
        self._val_b = np.asarray(vb_list, dtype=np.float32)
        self._comp_a = np.asarray(ca_list, dtype=np.float32)
        self._comp_b = np.asarray(cb_list, dtype=np.float32)
        self._is_sibling_pair = np.asarray(sib_list, dtype=np.uint8)

    def get_sample_resolution(self, idx: int) -> Tuple[int, int, int]:
        gid = self._game_idx_to_id[int(self._game_indices[idx])]
        return self.games[gid]["resolution"]

    def __len__(self) -> int:
        return int(self._val_a.shape[0])

    def __getitem__(self, idx: int) -> dict:
        gid = self._game_idx_to_id[int(self._game_indices[idx])]
        ginfo = self.games[gid]
        resolution = ginfo["resolution"]

        a0, a1, b0, b1 = [int(v) for v in self._offsets[idx]]
        dens_a = deserialize_array(self._blob_buf[a0:a1]).astype(np.float32)
        dens_b = deserialize_array(self._blob_buf[b0:b1]).astype(np.float32)
        val_a = float(self._val_a[idx])
        val_b = float(self._val_b[idx])
        comp_a = float(self._comp_a[idx])
        comp_b = float(self._comp_b[idx])

        # Randomly swap (a, b) during training for exact 50/50 pairwise symmetry
        if self.augment and np.random.random() < 0.5:
            dens_a, dens_b = dens_b, dens_a
            val_a, val_b = val_b, val_a
            comp_a, comp_b = comp_b, comp_a

        bc_masks = ginfo["bc_masks"].astype(np.float32)
        forces = ginfo["forces"].astype(np.float32)
        domain_mask = (
            ginfo["domain_mask"].astype(np.float32)[None]
            if ginfo["domain_mask"] is not None
            else np.ones((1, *resolution), dtype=np.float32)
        )

        state_a = np.concatenate([dens_a[None], bc_masks, forces], axis=0).astype(np.float32)
        state_b = np.concatenate([dens_b[None], bc_masks, forces], axis=0).astype(np.float32)

        if self.augment:
            dummy_pol = np.zeros((2, *resolution), dtype=np.float32)
            if np.random.random() < 0.5:
                state_a, _, domain_mask_next = flip_x(state_a, dummy_pol, domain_mask)
                state_b, _, _ = flip_x(state_b, dummy_pol, domain_mask)
                domain_mask = domain_mask_next
            if np.random.random() < 0.5:
                state_a, _, domain_mask_next = flip_y(state_a, dummy_pol, domain_mask)
                state_b, _, _ = flip_y(state_b, dummy_pol, domain_mask)
                domain_mask = domain_mask_next
            if np.random.random() < 0.5:
                state_a, _, domain_mask_next = flip_z(state_a, dummy_pol, domain_mask)
                state_b, _, _ = flip_z(state_b, dummy_pol, domain_mask)
                domain_mask = domain_mask_next

        lc_ok = bool(np.isfinite(comp_a) and comp_a > 0.0 and np.isfinite(comp_b) and comp_b > 0.0)
        log_ca = float(math.log10(comp_a)) if lc_ok else 0.0
        log_cb = float(math.log10(comp_b)) if lc_ok else 0.0

        return {
            "state_a": torch.from_numpy(np.ascontiguousarray(state_a)).float(),
            "state_b": torch.from_numpy(np.ascontiguousarray(state_b)).float(),
            "domain_mask": torch.from_numpy(np.ascontiguousarray(domain_mask)).float(),
            "val_a": torch.tensor([val_a], dtype=torch.float32),
            "val_b": torch.tensor([val_b], dtype=torch.float32),
            "log_c_a": torch.tensor([log_ca], dtype=torch.float32),
            "log_c_b": torch.tensor([log_cb], dtype=torch.float32),
            "log_c_mask": torch.tensor(1.0 if lc_ok else 0.0, dtype=torch.float32),
            "is_sibling": torch.tensor(float(self._is_sibling_pair[idx]), dtype=torch.float32),
        }

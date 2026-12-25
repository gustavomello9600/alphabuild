"""Unit tests for Stage 6 v5.1 training-only Phase-1 Blueprint growth reference (Option A)."""

from __future__ import annotations

import numpy as np
import pytest

from alphabuilder.src.logic.selfplay.p2_control import (
    compute_blueprint_growth_fields,
    compute_blueprint_p1_potential,
)


def _cantilever_bc_forces(shape=(16, 12, 4)):
    bc_x = np.zeros(shape, dtype=np.float32)
    bc_x[0, :, :] = 1.0
    bc = (bc_x, bc_x.copy(), bc_x.copy())
    fx = np.zeros(shape, dtype=np.float32)
    fy = np.zeros(shape, dtype=np.float32)
    fz = np.zeros(shape, dtype=np.float32)
    fy[shape[0] - 1, shape[1] // 2 - 1 : shape[1] // 2 + 1, 1:3] = -1.0
    forces = (fx, fy, fz)
    load_config = {"x": shape[0] - 1, "y": shape[1] // 2, "bc_type": "FULL_CLAMP"}
    return bc, forces, load_config


def test_blueprint_growth_fields_identifies_two_chords_and_hollow_core():
    pytest.importorskip("scipy")
    shape = (16, 12, 4)
    bc, forces, lc = _cantilever_bc_forces(shape)

    # Synthetic connected 2-chord hollow truss blueprint (top chord y=10, bottom chord y=1, meeting at load x=15)
    bp = np.zeros(shape, dtype=np.float32)
    bp[0:15, 1, 1:3] = 0.90
    bp[0:15, 10, 1:3] = 0.90
    bp[14:16, 1:11, 1:3] = 0.90  # end web connecting both chords at load
    bp[0, 1:11, 1:3] = 0.90      # support flange
    # Floating noise blob outside main island must be zeroed out
    bp[6, 5, 0] = 0.85

    valid, bp_target, bp_core_void, stats = compute_blueprint_growth_fields(bp, bc, forces, lc)
    assert valid is True
    assert bp_target is not None and bp_core_void is not None
    # Floating noise removed from bp_target
    assert float(bp_target[6, 5, 0]) == 0.0
    # Interior neutral core between y=2..9 along x=2..12 must be marked as core void!
    assert bool(bp_core_void[7, 5, 1]) is True
    assert bool(bp_core_void[7, 6, 2]) is True
    # Chords themselves must NOT be marked as core void
    assert bool(bp_core_void[7, 1, 1]) is False
    assert bool(bp_core_void[7, 10, 1]) is False
    assert stats["bp_core_voxels"] > 100


def test_blueprint_growth_fields_graceful_fallback_on_disconnected_bp():
    pytest.importorskip("scipy")
    shape = (16, 12, 4)
    bc, forces, lc = _cantilever_bc_forces(shape)

    # Disconnected blueprint (never reaches load at x=15)
    bp = np.zeros(shape, dtype=np.float32)
    bp[0:6, 1:4, 1:3] = 0.90
    valid, bp_target, bp_core_void, stats = compute_blueprint_growth_fields(bp, bc, forces, lc)
    assert valid is False
    assert bp_target is None and bp_core_void is None
    assert stats["bp_valid"] is False


def test_blueprint_p1_potential_prefers_wide_chords_over_solid_central_spine():
    pytest.importorskip("scipy")
    shape = (16, 12, 4)
    bc, forces, lc = _cantilever_bc_forces(shape)

    bp = np.zeros(shape, dtype=np.float32)
    bp[0:15, 1, 1:3] = 0.90
    bp[0:15, 10, 1:3] = 0.90
    bp[14:16, 1:11, 1:3] = 0.90
    valid, bp_target, bp_core_void, _ = compute_blueprint_growth_fields(bp, bc, forces, lc)
    assert valid and bp_target is not None and bp_core_void is not None

    # Candidate A: grows wide top + bottom chords from x=0..7
    d_chords = np.zeros(shape, dtype=np.float32)
    d_chords[0:8, 1, 1:3] = 1.0
    d_chords[0:8, 10, 1:3] = 1.0

    # Candidate B: grows same volume as a narrow central spine down y=5..6
    d_spine = np.zeros(shape, dtype=np.float32)
    d_spine[0:8, 5:7, 1:3] = 1.0

    phi_chords = compute_blueprint_p1_potential(d_chords, bp_target, bp_core_void, phi_geo=0.30, island_pen=0.0)
    phi_spine = compute_blueprint_p1_potential(d_spine, bp_target, bp_core_void, phi_geo=0.30, island_pen=0.0)
    assert phi_chords > phi_spine + 0.40


def test_v51_bp_p1_guide_is_strictly_opt_in_training_only():
    pytest.importorskip("scipy")
    from alphabuilder.src.logic.selfplay.runner import EpisodeConfig

    cfg = EpisodeConfig()
    assert cfg.v51_bp_p1_guide is False
    assert cfg.v51_bp_source == "neural"
    assert cfg.v50_train_tournament is False

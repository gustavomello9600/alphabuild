"""Unit tests for the frozen blind test suite T1-T6 (Decision D9).

Verifies physical validity, divisor=4 compatibility, non-leakage from training
samplers, multi-load integrity (T2), double keep-out integrity (T3), unseen
resolution (T4), asymmetric bridge (T5), and 3D out-of-plane corner load (T6).
"""

from __future__ import annotations

import random

import numpy as np
from scipy import ndimage

from alphabuilder.src.logic.selfplay.scenarios_stage6 import (
    build_blind_test_scenarios,
    build_ood_benchmark_scenarios,
    is_near_blind_scenario,
    is_near_canonical_scenario,
    sample_balanced_family_scenario,
)


def test_blind_suite_t1_t6_validity_and_disjointness():
    blind = build_blind_test_scenarios()
    ids = [s["id"] for s in blind]
    assert ids == [
        "T1_cantilever_asymmetric_top",
        "T2_multiload_3d_dual",
        "T3_double_keepout_cantilever",
        "T4_unseen_res_56x28x8",
        "T5_bridge_mbb_asymmetric",
        "T6_corner_l_3d_angled",
    ]
    ood_ids = {s["id"] for s in build_ood_benchmark_scenarios()}
    assert not (set(ids) & ood_ids)

    for sc in blind:
        nx, ny, nz = sc["resolution"]
        assert nx % 4 == 0 and ny % 4 == 0 and nz % 4 == 0
        bc = sc["bc_masks"]
        f = sc["forces"]
        assert bc.shape == (3, nx, ny, nz)
        assert f.shape == (3, nx, ny, nz)
        sup_mask = (bc[0] > 0.5) | (bc[1] > 0.5) | (bc[2] > 0.5)
        fmag = np.sqrt(f[0] ** 2 + f[1] ** 2 + f[2] ** 2)
        load_mask = fmag > 1e-6
        assert sup_mask.any(), f"{sc['id']} has empty support"
        assert load_mask.any(), f"{sc['id']} has empty load"
        if sc["domain_mask"] is not None:
            dm = sc["domain_mask"] > 0.5
            assert np.all(dm[sup_mask]), f"{sc['id']} support overlaps keep-out"
            assert np.all(dm[load_mask]), f"{sc['id']} load overlaps keep-out"

    # T1 must be strictly outside canonical S1-S6 bands
    assert not is_near_canonical_scenario(blind[0]["load_config"], blind[0]["bc_type"], tol_xy=2)

    # T2 must have 2 disconnected 3D force patches with opposite Fz components
    f2 = blind[1]["forces"]
    fmag2 = np.abs(f2[0]) + np.abs(f2[1]) + np.abs(f2[2])
    _, n_load_patches = ndimage.label(fmag2 > 1e-6)
    assert n_load_patches == 2
    assert float(f2[2].max()) > 0.1 and float(f2[2].min()) < -0.1

    # T3 must have 2 disconnected forbidden keep-out windows
    dm3 = blind[2]["domain_mask"]
    assert dm3 is not None
    _, n_voids = ndimage.label(dm3 < 0.5)
    assert n_voids == 2

    # T4 must have unseen resolution (56, 28, 8)
    assert blind[3]["resolution"] == (56, 28, 8)

    # T5 must have 2 disconnected bridge supports and shifted load x=20
    bc5 = blind[4]["bc_masks"]
    sup5 = (bc5[0] > 0.5) | (bc5[1] > 0.5) | (bc5[2] > 0.5)
    _, n_sup5 = ndimage.label(sup5, structure=np.ones((3, 3, 3)))
    assert n_sup5 == 2
    assert blind[4]["load_config"]["x"] == 20

    # T6 must have out-of-plane 3D load (Fx, Fy, Fz all nonzero)
    f6 = blind[5]["forces"]
    assert np.any(np.abs(f6[0]) > 0.1) and np.any(np.abs(f6[1]) > 0.1) and np.any(np.abs(f6[2]) > 0.1)


def test_balanced_sampler_never_leaks_blind_t1():
    rng = random.Random(1314)
    for slot in range(120):
        sc = sample_balanced_family_scenario(slot, rng=rng)
        if sc.resolution == (64, 32, 8) and sc.bc_type == "FULL_CLAMP":
            assert not is_near_blind_scenario(sc.load_config, sc.bc_type, tol_xy=2)

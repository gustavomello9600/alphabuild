import numpy as np

from alphabuilder.src.logic.boundary_presets import (
    build_bc_masks,
    build_domain_mask,
    build_forces,
    default_keepout_boxes,
    normalize_keepout_boxes,
)


def test_legacy_presets_match_harvest_semantics():
    res = (16, 8, 4)
    mx, my, mz = build_bc_masks(res, "FULL_CLAMP")
    assert mx[0].all() and my[0].all() and mz[0].all()
    assert not mx[1:].any() and not my[1:].any() and not mz[1:].any()

    mx, my, mz = build_bc_masks(res, "RAIL_XY")
    assert mx[0].all() and my[0].all() and not mz.any()

    mx, my, mz = build_bc_masks(res, "ROLLER_Y")
    assert not mx.any() and my[0].all() and not mz.any()

    mx, my, mz = build_bc_masks(res, "ROLLER_Z")
    assert not mx.any() and not my.any() and mz[0].all()


def test_dual_pad_partial_and_corner_presets_keep_support_face():
    res = (24, 12, 4)
    for preset in ("DUAL_PAD_CLAMP", "PARTIAL_CLAMP", "BRIDGE_MBB"):
        mx, my, mz = build_bc_masks(res, preset)
        assert mx[0].any() or my[0].any() or mz[0].any()
        assert not mx[1:, :, :].any() or preset == "BRIDGE_MBB"
        assert not my[1:, :, :].any() or preset == "BRIDGE_MBB"
        assert not mz[1:, :, :].any()

    mx, my, mz = build_bc_masks(res, "CORNER_L")
    assert mx[0].any() and my[0].any() and mz[0].any()
    assert mx[:8, 0, :].all()
    # Corner supports stay on the X=0 or Y=0 faces.
    assert not mx[1:, 1:, :].any()
    assert not my[1:, 1:, :].any()
    assert not mz[1:, 1:, :].any()


def test_bridge_mbb_has_pin_and_roller_on_opposite_faces():
    mx, my, mz = build_bc_masks((24, 12, 4), "BRIDGE_MBB")
    assert mx[0].any() and my[0].any() and mz[0].any()
    assert not mx[-1].any()
    assert my[-1].any()
    assert not mz[-1].any()


def test_multiple_load_patches_are_painted_independently():
    res = (24, 12, 4)
    patches = [
        {"x": 20, "y": 3, "z_start": 1, "z_end": 3, "fx": 0.0, "fy": -0.5, "fz": 0.0},
        {"x": 18, "y": 9, "z_start": 1, "z_end": 3, "fx": 0.25, "fy": -0.5, "fz": 0.0},
    ]
    forces = build_forces(res, patches)
    assert forces[1, 20].sum() < 0
    assert forces[1, 18].sum() < 0
    assert forces[0, 18].sum() > 0


def test_keepout_window_blocks_interior_but_not_support_face():
    res = (24, 12, 4)
    boxes = default_keepout_boxes(res, "KEEPOUT_WINDOW")
    assert boxes
    mask = build_domain_mask(res, boxes)
    assert mask[0].all()
    assert (mask < 0.5).any()
    assert not (mask[1:6, :, :] < 0.5).any()


def test_normalize_keepout_keeps_support_face_clear():
    boxes = [{"x0": 0, "x1": 5, "y0": 2, "y1": 4, "z0": 0, "z1": 2}]
    out = normalize_keepout_boxes((16, 8, 4), boxes)
    assert out and out[0]["x0"] >= 1

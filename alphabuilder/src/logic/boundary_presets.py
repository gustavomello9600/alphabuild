"""Canonical boundary-condition presets shared by live sessions and self-play.

The preset only generates the canonical support masks, load patches and keep-out
boxes. Persisted/derived data remains the source of truth: per-voxel DOF masks,
volumetric force vectors and an optional sparse keep-out mask.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence, Tuple

import numpy as np

from .harvest.generators import get_load_region_bounds

BC_PRESETS: Tuple[str, ...] = (
    "FULL_CLAMP",
    "RAIL_XY",
    "ROLLER_Y",
    "ROLLER_Z",
    "DUAL_PAD_CLAMP",
    "PARTIAL_CLAMP",
    "BRIDGE_MBB",
    "CORNER_L",
    "KEEPOUT_WINDOW",
    "CUSTOM",
)

LEGACY_PRESETS = frozenset({"FULL_CLAMP", "RAIL_XY", "ROLLER_Y", "ROLLER_Z"})
FEM_PRESETS = frozenset({"FULL_CLAMP", "RAIL_XY"})

LoadPatchLike = Any
KeepoutBoxLike = Any


def _value(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _empty_masks(resolution: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(np.zeros(resolution, dtype=np.float32) for _ in range(3))  # type: ignore[return-value]


def build_bc_masks(
    resolution: Tuple[int, int, int], preset: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate the canonical 3-channel support masks for a preset."""
    nx, ny, nz = resolution
    name = str(preset or "FULL_CLAMP").upper()
    mx, my, mz = _empty_masks(resolution)

    if name == "RAIL_XY":
        mx[0, :, :] = 1.0
        my[0, :, :] = 1.0
    elif name == "ROLLER_Y":
        my[0, :, :] = 1.0
    elif name == "ROLLER_Z":
        mz[0, :, :] = 1.0
    elif name == "DUAL_PAD_CLAMP":
        pad_h = max(4, ny // 4)
        mx[0, 0:pad_h, :] = 1.0
        my[0, 0:pad_h, :] = 1.0
        mz[0, 0:pad_h, :] = 1.0
        mx[0, ny - pad_h : ny, :] = 1.0
        my[0, ny - pad_h : ny, :] = 1.0
        mz[0, ny - pad_h : ny, :] = 1.0
    elif name == "PARTIAL_CLAMP":
        y0 = max(2, ny // 4)
        y1 = min(ny - 2, 3 * ny // 4)
        mx[0, y0:y1, :] = 1.0
        my[0, y0:y1, :] = 1.0
        mz[0, y0:y1, :] = 1.0
    elif name == "BRIDGE_MBB":
        pad_y = max(4, ny // 6)
        mx[0, 0:pad_y, :] = 1.0
        my[0, 0:pad_y, :] = 1.0
        mz[0, 0:pad_y, :] = 1.0
        # Right support is a roller: only the vertical (Y) DOF is constrained.
        my[nx - 1, 0:pad_y, :] = 1.0
    elif name == "CORNER_L":
        wall = max(8, ny // 2)
        floor = max(8, nx // 4)
        mx[0, 0:wall, :] = 1.0
        my[0, 0:wall, :] = 1.0
        mz[0, 0:wall, :] = 1.0
        mx[0:floor, 0, :] = 1.0
        my[0:floor, 0, :] = 1.0
        mz[0:floor, 0, :] = 1.0
    elif name in ("CUSTOM",):
        pass
    else:
        # FULL_CLAMP, KEEPOUT_WINDOW and unknown legacy labels.
        mx[0, :, :] = 1.0
        my[0, :, :] = 1.0
        mz[0, :, :] = 1.0
    return mx, my, mz


def _patch_bounds(
    resolution: Tuple[int, int, int], patch: LoadPatchLike
) -> Tuple[int, int, int, int, int]:
    cfg = {
        "x": _value(patch, "x"),
        "y": _value(patch, "y"),
        "z_start": _value(patch, "z_start"),
        "z_end": _value(patch, "z_end"),
    }
    return get_load_region_bounds(resolution, cfg)


def build_forces(
    resolution: Tuple[int, int, int],
    load_patches: Optional[Sequence[LoadPatchLike]] = None,
    fallback_load_config: Optional[Any] = None,
) -> np.ndarray:
    """Paint one or more load patches into the canonical `(3,D,H,W)` force field."""
    nx, ny, nz = resolution
    forces = np.zeros((3, nx, ny, nz), dtype=np.float32)
    patches: list[LoadPatchLike] = list(load_patches or [])
    if not patches and fallback_load_config is not None:
        patches = [
            {
                "x": _value(fallback_load_config, "x"),
                "y": _value(fallback_load_config, "y"),
                "z_start": _value(fallback_load_config, "z_start"),
                "z_end": _value(fallback_load_config, "z_end"),
                "fx": 0.0,
                "fy": -1.0,
                "fz": 0.0,
            }
        ]
    for patch in patches:
        lx, y_min, y_max, z_min, z_max = _patch_bounds(resolution, patch)
        forces[0, lx, y_min:y_max, z_min:z_max] += float(_value(patch, "fx", 0.0) or 0.0)
        forces[1, lx, y_min:y_max, z_min:z_max] += float(_value(patch, "fy", -1.0) or 0.0)
        forces[2, lx, y_min:y_max, z_min:z_max] += float(_value(patch, "fz", 0.0) or 0.0)
    return forces


def _clamp_box(
    resolution: Tuple[int, int, int], box: KeepoutBoxLike
) -> Tuple[int, int, int, int, int, int]:
    nx, ny, nz = resolution
    x0 = max(0, min(nx - 1, int(_value(box, "x0", 0))))
    x1 = max(x0, min(nx - 1, int(_value(box, "x1", nx - 1))))
    y0 = max(0, min(ny - 1, int(_value(box, "y0", 0))))
    y1 = max(y0, min(ny - 1, int(_value(box, "y1", ny - 1))))
    z0 = max(0, min(nz - 1, int(_value(box, "z0", 0))))
    z1 = max(z0, min(nz - 1, int(_value(box, "z1", nz - 1))))
    return x0, x1, y0, y1, z0, z1


def build_domain_mask(
    resolution: Tuple[int, int, int], keepout_boxes: Optional[Sequence[KeepoutBoxLike]] = None
) -> np.ndarray:
    """Return a dense mask with 0 inside keep-out boxes and 1 elsewhere."""
    mask = np.ones(resolution, dtype=np.float32)
    for box in keepout_boxes or []:
        x0, x1, y0, y1, z0, z1 = _clamp_box(resolution, box)
        mask[x0 : x1 + 1, y0 : y1 + 1, z0 : z1 + 1] = 0.0
    # The support face must remain available even if a caller sends a bad box.
    mask[0, :, :] = 1.0
    return mask


def default_keepout_boxes(
    resolution: Tuple[int, int, int],
    preset: str,
    load_patches: Optional[Sequence[LoadPatchLike]] = None,
) -> list[dict[str, int]]:
    """Default interior window for the KEEPOUT_WINDOW preset."""
    if str(preset or "").upper() != "KEEPOUT_WINDOW":
        return []
    nx, ny, nz = resolution
    load_x = nx - 1
    if load_patches:
        load_x = int(_value(load_patches[0], "x", nx - 1))
    x0 = min(max(1, nx // 4), max(1, nx - 8))
    x1 = min(nx - 2, max(x0 + 2, nx // 2 + 4), max(x0 + 1, load_x - 6))
    y0 = min(max(1, ny // 2 - 5), max(1, ny - 4))
    y1 = max(y0, min(ny - 2, ny // 2 + 5))
    return [{"x0": x0, "x1": x1, "y0": y0, "y1": y1, "z0": 0, "z1": nz - 1}]


def normalize_load_patches(
    resolution: Tuple[int, int, int], patches: Iterable[LoadPatchLike]
) -> list[dict[str, float]]:
    """Validate and normalize patches to plain snake_case dicts."""
    nx, ny, nz = resolution
    out: list[dict[str, float]] = []
    for patch in patches:
        x = min(nx - 1, max(0, int(_value(patch, "x", 0))))
        y = min(ny - 1.0, max(0.0, float(_value(patch, "y", ny / 2))))
        z_start = min(nz - 1.0, max(0.0, float(_value(patch, "z_start", nz / 2 - 1))))
        z_end = min(nz - 1.0, max(z_start, float(_value(patch, "z_end", nz / 2 + 1))))
        out.append(
            {
                "x": float(x),
                "y": float(y),
                "z_start": float(z_start),
                "z_end": float(z_end),
                "fx": float(_value(patch, "fx", 0.0) or 0.0),
                "fy": float(_value(patch, "fy", -1.0) or 0.0),
                "fz": float(_value(patch, "fz", 0.0) or 0.0),
            }
        )
    return out


def normalize_keepout_boxes(
    resolution: Tuple[int, int, int], boxes: Iterable[KeepoutBoxLike]
) -> list[dict[str, int]]:
    out: list[dict[str, int]] = []
    for box in boxes:
        x0, x1, y0, y1, z0, z1 = _clamp_box(resolution, box)
        if x0 == 0:
            x0 = 1
        if x1 < x0:
            continue
        out.append({"x0": x0, "x1": x1, "y0": y0, "y1": y1, "z0": z0, "z1": z1})
    return out

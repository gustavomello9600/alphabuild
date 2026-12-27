#!/usr/bin/env python3
"""
Standard 3-Panel Orthographic Structural Visualization for AlphaBuilder Studies & TCC.

Convention (standardized permanently across technical studies and final TCC):
1. `XY` Side Elevation (depth-averaged thickness along Z, supports, load vector, keepout),
   marked with architectural section line `A–A'` at `x_mid = round(0.5 * (x_min + x_max))`
   measured from the actual occupied X-span of the structure, with arrows pointing in `-X`.
2. `YZ` Front Elevation looking in `-X` (from load tip toward supports):
   right-handed view places `+Z` (`Z = nz - 1`) on the LEFT and `Z = 0` on the RIGHT.
   Darker shading encodes closer proximity (`x_front -> x_max`); supports recede into pale blue.
3. `Corte A–A'` at `x = x_mid` looking in `-X`:
   same right-handed `Z` axis (`nz-1 -> 0`); exact cut plane voxels (`solid[x_mid]`) appear
   in crisp dark charcoal `#0F172A` over a faint depth-shaded receding background (`x < x_mid`).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np


LoadVec = Union[Tuple[float, float, float, float], Tuple[float, float, float, float, float]]


def compute_occupied_x_span(density: np.ndarray, threshold: float = 0.5) -> Tuple[int, int, int]:
    """Return `(x_min, x_max, x_mid)` from actual occupied voxels in `density`."""
    solid = np.asarray(density) > threshold
    if not np.any(solid):
        nx = density.shape[0]
        return 0, nx - 1, nx // 2
    xs = np.nonzero(solid)[0]
    x_min = int(xs.min())
    x_max = int(xs.max())
    x_mid = int(round(0.5 * (x_min + x_max)))
    return x_min, x_max, x_mid


def _front_depth_map_neg_x(
    solid: np.ndarray,
    x_min: int,
    x_max: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute depth proximity map in `[0, 1]` looking from `+X` toward `-X`.
    `prox[y, z] = 1.0` when front-most solid voxel lies at `x_max`, `0.0` at `x_min`.
    """
    nx, ny, nz = solid.shape
    occ = np.any(solid, axis=0)  # (ny, nz)
    # Reverse X to locate highest occupied index directly
    rev = solid[::-1, :, :]
    first_from_front = np.argmax(rev, axis=0)
    x_front = (nx - 1) - first_from_front
    span = max(1.0, float(x_max - x_min))
    prox = np.clip((x_front.astype(np.float32) - float(x_min)) / span, 0.0, 1.0)
    return prox, occ


def draw_structure_3view(
    fig: plt.Figure,
    subplot_spec: gridspec.SubplotSpec,
    density: np.ndarray,
    bc_kind: str,
    load_vec: LoadVec,
    title_txt: str,
    sub_txt: str,
    keepout: Optional[Tuple[int, int, int, int]] = None,
    show_axis_labels: bool = False,
    show_section_headers: bool = True,
    cmap_name: str = "Blues",
    title_color: str = "#0F172A",
) -> Tuple[plt.Axes, plt.Axes, plt.Axes]:
    """Render the standardized 3-panel (`XY`, `YZ (-X)`, `Corte A-A' (-X)`) view into `subplot_spec`."""
    dens = np.asarray(density, dtype=np.float32)
    solid = dens > 0.5
    nx, ny, nz = dens.shape
    x_min, x_max, x_mid = compute_occupied_x_span(dens)

    if len(load_vec) == 5:
        lx, ly, lz, fx, fy = load_vec  # type: ignore[misc]
    else:
        lx, ly, fx, fy = load_vec  # type: ignore[misc]
        lz = 0.5 * float(nz - 1)

    inner = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=subplot_spec, width_ratios=[3.85, 1.15, 1.15], wspace=0.14
    )
    ax_xy = fig.add_subplot(inner[0])
    ax_yz = fig.add_subplot(inner[1])
    ax_cut = fig.add_subplot(inner[2])

    cmap_blue = plt.get_cmap(cmap_name).copy()
    cmap_blue.set_bad(color="#F8FAFC")

    # 1) Lateral XY facade (depth-averaged Z thickness)
    xy_mean = dens.mean(axis=2).T
    xy_mask = np.ma.masked_where(dens.sum(axis=2).T <= 0.0, xy_mean)
    ax_xy.imshow(xy_mask, origin="lower", cmap=cmap_blue, vmin=0.0, vmax=1.0, aspect="auto")

    if bc_kind == "full":
        ax_xy.add_patch(patches.Rectangle((-0.4, -0.4), 1.3, ny - 0.2, facecolor="#1E293B", edgecolor="none"))
    elif bc_kind == "rail":
        ax_xy.add_patch(patches.Rectangle((-0.4, -0.4), 1.3, ny - 0.2, facecolor="#475569", edgecolor="none"))
    elif bc_kind == "dual":
        ax_xy.add_patch(patches.Rectangle((-0.4, 0.0), 1.4, 8.0, facecolor="#1E293B", edgecolor="none"))
        ax_xy.add_patch(patches.Rectangle((-0.4, 24.0), 1.4, 8.0, facecolor="#1E293B", edgecolor="none"))
    elif bc_kind == "mbb":
        ax_xy.add_patch(patches.Rectangle((-0.4, -0.4), 1.5, 6.2, facecolor="#1E293B", edgecolor="none"))
        ax_xy.add_patch(patches.Rectangle((nx - 1.3, -0.4), 1.5, 6.2, facecolor="#B45309", edgecolor="none"))

    if keepout is not None:
        x0, x1, y0, y1 = keepout
        ax_xy.add_patch(
            patches.Rectangle(
                (x0 - 0.5, y0 - 0.5),
                x1 - x0,
                y1 - y0,
                facecolor="#FEE2E2",
                edgecolor="#DC2626",
                hatch="////",
                linewidth=0.9,
                alpha=0.82,
            )
        )

    # Architectural section line A-A' at x_mid with -X look arrows (pointing left)
    halo = [pe.Stroke(linewidth=2.2, foreground="white", alpha=0.88), pe.Normal()]
    ax_xy.axvline(x_mid, color="#0F172A", ls="--", lw=1.05, alpha=0.85, zorder=5, path_effects=halo)
    # Place A / A' carefully to avoid colliding with midspan vertical load arrow if x_mid ~= lx
    top_load_clash = abs(x_mid - lx) < 5 and ly > ny - 6
    label_dx = -4.2 if top_load_clash else (-1.6 if abs(x_mid - lx) < 4 else 1.2)
    ha_lbl = "right" if label_dx < 0 else "left"
    y_top_a = ny - 6.8 if top_load_clash else ny - 2.3
    for y_arr, lbl in ((y_top_a, "A"), (1.8, "A'")):
        arr = ax_xy.annotate(
            "",
            xy=(max(0.5, x_mid - 3.8), y_arr),
            xytext=(x_mid, y_arr),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color="#0F172A", lw=1.15),
            zorder=6,
        )
        arr.arrow_patch.set_path_effects(halo)
        ax_xy.text(
            x_mid + label_dx,
            y_arr,
            lbl,
            fontsize=6.6,
            fontweight="bold",
            color="#0F172A",
            ha=ha_lbl,
            va="center",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="#CBD5E1", lw=0.4, alpha=0.92),
            zorder=7,
        )

    # Load arrow on XY (keep inside top border when load sits right at the upper edge, e.g. G2 MBB)
    arrow_scale = 2.6 if (ly > ny - 4 and fy < -0.5) else 5.4
    ax_xy.annotate(
        "",
        xy=(lx, ly),
        xytext=(lx - fx * arrow_scale, min(ny - 0.6, ly - fy * arrow_scale) if fy < -0.5 and ly > ny - 4 else ly - fy * arrow_scale),
        arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.45", color="#DC2626", lw=1.65),
        zorder=7,
    )
    ax_xy.scatter([lx], [ly], color="#DC2626", s=16, zorder=8)

    ax_xy.set_xlim(-1.0, nx - 0.5)
    ax_xy.set_ylim(-0.5, ny - 0.5)
    ax_xy.grid(False)

    # 2) Front YZ facade looking in -X (Z runs nz-1 -> 0 left-to-right; load closer = darker)
    prox, occ = _front_depth_map_neg_x(solid, x_min, x_max)
    thick_yz = dens.mean(axis=0)
    yz_score = np.clip(0.22 + 0.74 * (0.82 * prox + 0.18 * thick_yz), 0.22, 0.96)
    yz_view = np.fliplr(yz_score)
    occ_view = np.fliplr(occ)
    yz_masked = np.ma.masked_where(~occ_view, yz_view)
    ax_yz.imshow(yz_masked, origin="lower", cmap=cmap_blue, vmin=0.0, vmax=1.0, aspect="auto")

    # Mark foreground load point on YZ (-X right-handed: z_plot = (nz - 1) - lz)
    z_plot = float(nz - 1) - float(lz)
    ax_yz.scatter([z_plot], [ly], color="#DC2626", edgecolors="white", linewidths=0.6, s=24, zorder=7)
    ax_yz.grid(False)

    # 3) Mid-span section cut A-A' at x = x_mid looking in -X
    if x_mid > x_min:
        bg_solid = solid[:x_mid, :, :]
        prox_bg, occ_bg = _front_depth_map_neg_x(bg_solid, x_min, max(x_min + 1, x_mid - 1))
        bg_val = np.clip(0.14 + 0.24 * prox_bg, 0.14, 0.38)
    else:
        occ_bg = np.zeros((ny, nz), dtype=bool)
        bg_val = np.zeros((ny, nz), dtype=np.float32)

    bg_view = np.fliplr(bg_val)
    occ_bg_view = np.fliplr(occ_bg)
    ax_cut.imshow(
        np.ma.masked_where(~occ_bg_view, bg_view),
        origin="lower",
        cmap=cmap_blue,
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
        zorder=2,
    )

    cut_plane = np.fliplr(solid[x_mid, :, :])
    cut_rgba = np.zeros((ny, nz, 4), dtype=np.float32)
    cut_rgba[cut_plane] = mcolors.to_rgba("#0F172A", alpha=0.96)
    ax_cut.imshow(cut_rgba, origin="lower", aspect="auto", zorder=4)
    ax_cut.grid(False)

    # Clean axis formatting and ticks across all 3 views
    for ax_box in (ax_xy, ax_yz, ax_cut):
        for sp in ("top", "right", "bottom", "left"):
            ax_box.spines[sp].set_visible(True)
            ax_box.spines[sp].set_color("#94A3B8" if ax_box is ax_xy else "#CBD5E1")
            ax_box.spines[sp].set_linewidth(0.75)
    for ax_side in (ax_yz, ax_cut):
        ax_side.set_xlim(-0.5, nz - 0.5)
        ax_side.set_ylim(-0.5, ny - 0.5)
        ax_side.set_yticks([])

    if show_axis_labels:
        ax_xy.set_xticks([0, nx // 2, nx - 1])
        ax_xy.set_yticks([0, ny - 1])
        ax_xy.tick_params(labelsize=6.8, length=2.0, pad=1.5)
        ax_yz.set_xticks([0, nz - 1])
        ax_yz.set_xticklabels([f"{nz - 1}", "0"])
        ax_yz.tick_params(labelsize=6.8, length=2.0, pad=1.5)
        ax_cut.set_xticks([0, nz - 1])
        ax_cut.set_xticklabels([f"{nz - 1}", "0"])
        ax_cut.tick_params(labelsize=6.8, length=2.0, pad=1.5)
        ax_xy.set_xlabel("X (apoio → carga)", fontsize=7.0, labelpad=1.5)
        ax_yz.set_xlabel("Z (−X)", fontsize=7.0, labelpad=1.5)
        ax_cut.set_xlabel("Z (−X)", fontsize=7.0, labelpad=1.5)
    else:
        ax_xy.set_xticks([])
        ax_xy.set_yticks([])
        ax_yz.set_xticks([])
        ax_cut.set_xticks([])

    # Separated 3-tier headers: title (top) -> sub_txt (middle) -> pane badges (bottom)
    if show_section_headers:
        ax_xy.text(0.5, 1.015, "XY", transform=ax_xy.transAxes, ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#334155")
        ax_yz.text(0.5, 1.015, "YZ (−X)", transform=ax_yz.transAxes, ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#334155")
        ax_cut.text(0.5, 1.015, f"A–A' ({x_mid})", transform=ax_cut.transAxes, ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#0F172A")
    elif not show_axis_labels:
        ax_yz.text(0.5, -0.05, "YZ", transform=ax_yz.transAxes, ha="center", va="top", fontsize=6.0, color="#64748B")
        ax_cut.text(0.5, -0.05, f"x={x_mid}", transform=ax_cut.transAxes, ha="center", va="top", fontsize=6.0, color="#334155")

    y_sub = 1.11 if show_section_headers else 1.015
    y_title = 1.21 if show_section_headers else 1.115
    ax_xy.text(0.0, y_title, title_txt, transform=ax_xy.transAxes, ha="left", va="bottom", fontsize=7.6, fontweight="bold", color=title_color)
    ax_xy.text(0.0, y_sub, sub_txt, transform=ax_xy.transAxes, ha="left", va="bottom", fontsize=5.9, color="#334155")
    return ax_xy, ax_yz, ax_cut


def _self_test() -> None:
    """Verify (-X) right-handed orientation, adaptive x_mid, and rendering."""
    import tempfile
    from pathlib import Path

    # Asymmetric beam spanning x in [0, 36] with extra eccentric feature at x=30, z=1..2
    d = np.zeros((64, 32, 8), dtype=np.float32)
    d[:37, 26:29, 2:6] = 1.0
    d[:37, 3:6, 2:6] = 1.0
    d[30:37, 10:22, 1:3] = 1.0  # closer to Z=0 -> must appear on RIGHT of fliplr
    x0, x1, xm = compute_occupied_x_span(d)
    assert (x0, x1, xm) == (0, 36, 18), f"Unexpected span {(x0, x1, xm)}"
    prox, occ = _front_depth_map_neg_x(d > 0.5, x0, x1)
    assert prox[15, 1] > 0.99 and occ[15, 1]
    assert prox[27, 4] > 0.99
    # After fliplr, z=1 moves to index nz-1-1 = 6 (right half)
    assert np.fliplr(occ)[15, 6] and not np.fliplr(occ)[15, 1]

    fig = plt.figure(figsize=(8.0, 2.5))
    gs = gridspec.GridSpec(1, 1)
    draw_structure_3view(
        fig,
        gs[0],
        d,
        "full",
        (36, 16, 1.5, 0.0, -1.0),
        "Self-test 3-view (−X + Corte A–A')",
        "x_span=[0,36] | x_mid=18 | load z=1..3 (dir.)",
        show_axis_labels=True,
        show_section_headers=True,
    )
    out = Path(tempfile.gettempdir()) / "study_viz_standard_selftest.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"study_viz_standard self-test PASSED -> {out}")


if __name__ == "__main__":
    _self_test()

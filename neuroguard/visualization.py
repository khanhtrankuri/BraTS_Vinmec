"""2D tri-planar viewing and 3D surface rendering.

Display orientation (documented, verified transform — no interpolation):

1. ``to_ras`` permutes/flips voxel axes according to the NIfTI affine
   (``nib.orientations``) so array axes become (R, A, S) increasing. For the BraTS
   LPS-stored data this is a flip of axes 0 and 1. The same transform is applied to MRI
   and segmentation, so they stay voxel-aligned.
2. Slices use radiological convention: axial/coronal show patient RIGHT on screen LEFT;
   axial has anterior at the top; coronal/sagittal have superior at the top; sagittal has
   anterior on the left. Orientation letters are drawn on every view.

Quantitative values are never computed from display arrays or meshes.
"""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from . import config  # noqa: E402

PLANES = ("axial", "coronal", "sagittal")
# RAS array axis that is sliced for each plane
PLANE_AXIS = {"sagittal": 0, "coronal": 1, "axial": 2}
# (left, right, top, bottom) screen labels after display transform
PLANE_LABELS = {"axial": ("R", "L", "A", "P"), "coronal": ("R", "L", "S", "I"), "sagittal": ("A", "P", "S", "I")}
DIFF_COLORS = {"TP": (0, 200, 255), "FP": (255, 0, 255), "FN": (255, 165, 0)}


# --------------------------------------------------------------------------------------
# Orientation
# --------------------------------------------------------------------------------------
def ras_transform(affine: np.ndarray) -> np.ndarray:
    return nib.orientations.ornt_transform(nib.orientations.io_orientation(affine), nib.orientations.axcodes2ornt("RAS"))


def to_ras(arr: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Reorient a 3D array (or [C, X, Y, Z]) to RAS index order via flips/transposes only."""
    t = ras_transform(affine)
    if arr.ndim == 3:
        return np.ascontiguousarray(nib.orientations.apply_orientation(arr, t))
    return np.stack([nib.orientations.apply_orientation(a, t) for a in arr])


def ras_zooms(affine: np.ndarray) -> np.ndarray:
    """Voxel spacing along the RAS-ordered array axes."""
    zooms = np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(axis=0))
    t = ras_transform(affine)
    out = np.empty(3)
    for src, (dst, _) in enumerate(t):
        out[int(dst)] = zooms[src]
    return out


def voxel_to_ras_index(ijk, affine: np.ndarray, shape) -> list[int]:
    """Map an on-disk voxel index to the corresponding index in the RAS-reoriented array."""
    t = ras_transform(affine)
    out = [0, 0, 0]
    for src, (dst, flip) in enumerate(t):
        v = int(round(ijk[src]))
        out[int(dst)] = (shape[src] - 1 - v) if flip < 0 else v
    return out


def display_slice(vol_ras: np.ndarray, plane: str, index: int) -> np.ndarray:
    """2D display array (rows top->bottom, cols left->right) for a RAS volume."""
    if plane == "axial":
        s = vol_ras[:, :, index]      # (R, A)
    elif plane == "coronal":
        s = vol_ras[:, index, :]      # (R, S)
    elif plane == "sagittal":
        s = vol_ras[index, :, :]      # (A, S)
    else:
        raise ValueError(plane)
    # transpose -> rows=second axis; flip both so top = A/S and left = R (or A for sagittal)
    return s.T[::-1, ::-1]


def display_aspect(zooms_ras: np.ndarray, plane: str) -> float:
    """Pixel aspect (row spacing / column spacing) for matplotlib imshow."""
    if plane == "axial":
        return zooms_ras[1] / zooms_ras[0]
    if plane == "coronal":
        return zooms_ras[2] / zooms_ras[0]
    return zooms_ras[2] / zooms_ras[1]


# --------------------------------------------------------------------------------------
# 2D rendering
# --------------------------------------------------------------------------------------
def intensity_window(vol: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5) -> tuple[float, float]:
    nz = vol[vol != 0]
    if nz.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(nz, [lo_pct, hi_pct])
    return float(min(lo, 0.0)), float(hi if hi > lo else lo + 1)


def to_gray_rgb(img2d: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    lo, hi = window
    g = np.clip((img2d.astype(np.float32) - lo) / (hi - lo), 0, 1)
    return np.repeat((g * 255).astype(np.uint8)[..., None], 3, axis=2)


def _boundary(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    return mask & ~ndimage.binary_erosion(mask)


def overlay_regions(rgb: np.ndarray, seg2d: np.ndarray, opacity: float = 0.45,
                    regions=("WT", "TC", "ET"), boundary: bool = False) -> np.ndarray:
    """Blend nested regions (WT, then TC, then ET on top) with consistent colours."""
    out = rgb.astype(np.float32)
    masks = {"WT": seg2d > 0, "TC": np.isin(seg2d, (1, 4)), "ET": seg2d == 4}
    for r in ("WT", "TC", "ET"):
        if r not in regions:
            continue
        m = masks[r]
        if boundary:
            m = _boundary(m)
            a = 1.0
        else:
            a = opacity
        if m.any():
            out[m] = (1 - a) * out[m] + a * np.array(config.REGION_COLORS[r], dtype=np.float32)
    return out.clip(0, 255).astype(np.uint8)


def overlay_difference(rgb: np.ndarray, pred2d: np.ndarray, ref2d: np.ndarray, opacity: float = 0.6) -> np.ndarray:
    out = rgb.astype(np.float32)
    p, r = pred2d.astype(bool), ref2d.astype(bool)
    for key, m in (("TP", p & r), ("FP", p & ~r), ("FN", ~p & r)):
        if m.any():
            out[m] = (1 - opacity) * out[m] + opacity * np.array(DIFF_COLORS[key], dtype=np.float32)
    return out.clip(0, 255).astype(np.uint8)


def _annotate(ax, plane: str, color="w"):
    left, right, top, bottom = PLANE_LABELS[plane]
    kw = dict(color=color, fontsize=11, fontweight="bold", transform=ax.transAxes, ha="center", va="center")
    ax.text(0.03, 0.5, left, **kw)
    ax.text(0.97, 0.5, right, **kw)
    ax.text(0.5, 0.97, top, **kw)
    ax.text(0.5, 0.03, bottom, **kw)


def slice_figure(rgb: np.ndarray, plane: str, aspect: float, title: str = "", legend: str | None = "regions",
                 regions=("WT", "TC", "ET"), figsize=(4.2, 4.2)):
    fig, ax = plt.subplots(figsize=figsize, facecolor="#0e1117")
    ax.imshow(rgb, aspect=aspect, interpolation="nearest")
    ax.set_axis_off()
    _annotate(ax, plane)
    if title:
        ax.set_title(title, color="#e6e6e6", fontsize=10)
    if legend == "regions":
        handles = [Patch(color=np.array(config.REGION_COLORS[r]) / 255, label=r) for r in regions]
        if handles:
            ax.legend(handles=handles, loc="lower right", fontsize=7, framealpha=0.5, facecolor="#222", labelcolor="w")
    elif legend == "diff":
        handles = [Patch(color=np.array(DIFF_COLORS[k]) / 255, label=lab) for k, lab in
                   (("TP", "AI ∩ Ref"), ("FP", "AI only"), ("FN", "Ref only"))]
        ax.legend(handles=handles, loc="lower right", fontsize=7, framealpha=0.5, facecolor="#222", labelcolor="w")
    fig.tight_layout(pad=0.2)
    return fig


def fig_to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def triplanar_png(mri_ras: np.ndarray, seg_ras: np.ndarray | None, zooms_ras: np.ndarray, center_ras,
                  title: str = "", opacity: float = 0.45, ref_ras: np.ndarray | None = None) -> bytes:
    """Axial/coronal/sagittal panel through ``center_ras`` (used for reports)."""
    win = intensity_window(mri_ras)
    rows = 2 if ref_ras is not None else 1
    fig, axes = plt.subplots(rows, 3, figsize=(11, 3.9 * rows), facecolor="#0e1117", squeeze=False)
    for j, plane in enumerate(PLANES):
        idx = int(center_ras[PLANE_AXIS[plane]])
        base = to_gray_rgb(display_slice(mri_ras, plane, idx), win)
        rgb = overlay_regions(base, display_slice(seg_ras, plane, idx), opacity) if seg_ras is not None else base
        ax = axes[0, j]
        ax.imshow(rgb, aspect=display_aspect(zooms_ras, plane), interpolation="nearest")
        ax.set_axis_off(); _annotate(ax, plane)
        ax.set_title(f"{plane.capitalize()} [{idx}] — AI", color="#e6e6e6", fontsize=10)
        if ref_ras is not None:
            rgb2 = overlay_regions(base, display_slice(ref_ras, plane, idx), opacity)
            ax2 = axes[1, j]
            ax2.imshow(rgb2, aspect=display_aspect(zooms_ras, plane), interpolation="nearest")
            ax2.set_axis_off(); _annotate(ax2, plane)
            ax2.set_title(f"{plane.capitalize()} [{idx}] — Reference", color="#e6e6e6", fontsize=10)
    handles = [Patch(color=np.array(config.REGION_COLORS[r]) / 255, label=f"{r} – {config.REGION_NAMES[r]}") for r in config.REGIONS]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, facecolor="#222", labelcolor="w", framealpha=0.6)
    if title:
        fig.suptitle(title, color="#e6e6e6", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    return fig_to_png(fig)


# --------------------------------------------------------------------------------------
# 3D
# --------------------------------------------------------------------------------------
def mask_mesh(mask: np.ndarray, affine: np.ndarray, step: int = 1):
    """Marching-cubes surface of a binary mask in world (scanner RAS, mm) coordinates.

    ``step`` > 1 coarsens ONLY the rendered geometry. Returns (verts[N,3], faces[M,3]) or None.
    """
    from skimage import measure
    if mask.sum() < 8:
        return None
    padded = np.pad(mask.astype(np.float32), 1)
    try:
        verts, faces, _, _ = measure.marching_cubes(padded, level=0.5, step_size=max(1, int(step)))
    except (ValueError, RuntimeError):
        return None
    verts = verts - 1.0  # undo padding offset -> voxel index coordinates
    world = nib.affines.apply_affine(affine, verts)
    return world.astype(np.float32), faces.astype(np.int32)


def plotly_3d(meshes: dict, brain_mesh=None, title: str = "", opacity: dict | None = None):
    import plotly.graph_objects as go
    opacity = opacity or {"WT": 0.25, "TC": 0.5, "ET": 0.9}
    fig = go.Figure()
    if brain_mesh is not None:
        v, f = brain_mesh
        fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                                color="#9aa4b1", opacity=0.08, name="Brain (FLAIR nonzero)", hoverinfo="skip", showlegend=True))
    for r in ("WT", "TC", "ET"):
        if r not in meshes or meshes[r] is None:
            continue
        v, f = meshes[r]
        c = "rgb(%d,%d,%d)" % config.REGION_COLORS[r]
        fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2], color=c,
                                opacity=opacity.get(r, 0.5), name=f"{r} – {config.REGION_NAMES[r]}", showlegend=True,
                                flatshading=False, lighting=dict(ambient=0.5, diffuse=0.8, specular=0.3)))
    fig.update_layout(
        title=title, paper_bgcolor="#0e1117", font_color="#e6e6e6", height=620, margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(bgcolor="rgba(30,30,30,0.6)"), uirevision="keep",
        scene=dict(aspectmode="data", bgcolor="#0e1117",
                   xaxis=dict(title="x (mm, → Right)", color="#aaa", gridcolor="#333"),
                   yaxis=dict(title="y (mm, → Anterior)", color="#aaa", gridcolor="#333"),
                   zaxis=dict(title="z (mm, → Superior)", color="#aaa", gridcolor="#333"),
                   camera=dict(eye=dict(x=1.6, y=1.6, z=0.9))),
    )
    return fig


def export_stl(meshes: dict, out_path: Path | str) -> Path:
    """Write the union of region meshes (world mm) into a single binary STL file."""
    from stl import mesh as stl_mesh
    tris = []
    for r in ("WT", "TC", "ET"):
        m = meshes.get(r)
        if m is None:
            continue
        v, f = m
        tris.append(v[f])
    if not tris:
        raise ValueError("no non-empty region mesh to export")
    allt = np.concatenate(tris)
    data = np.zeros(len(allt), dtype=stl_mesh.Mesh.dtype)
    data["vectors"] = allt
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stl_mesh.Mesh(data).save(str(out_path))
    return out_path

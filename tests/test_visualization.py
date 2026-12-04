import numpy as np

from neuroguard import visualization as viz
from tests.conftest import LPS_AFFINE


def test_display_orientation_lps():
    """A voxel at the patient's Right-Anterior-Superior corner must appear top-left (axial)."""
    shape = (10, 12, 8)
    vol = np.zeros(shape)
    # LPS storage: index 0 increases to Left, index 1 increases to Posterior -> RAS corner is (0, 0, max)
    vol[0, 0, 7] = 1
    ras = viz.to_ras(vol, LPS_AFFINE)
    assert ras[9, 11, 7] == 1  # R, A, S maximal in RAS array
    ax = viz.display_slice(ras, "axial", 7)
    assert ax[0, 0] == 1       # top = anterior, left = patient right (radiological)
    cor = viz.display_slice(ras, "coronal", 11)
    assert cor[0, 0] == 1      # top = superior, left = right
    sag = viz.display_slice(ras, "sagittal", 9)
    assert sag[0, 0] == 1      # top = superior, left = anterior
    assert viz.voxel_to_ras_index((0, 0, 7), LPS_AFFINE, shape) == [9, 11, 7]


def test_mesh_world_coordinates_and_empty():
    m = np.zeros((20, 20, 20), bool)
    m[5:10, 5:10, 5:10] = True
    v, f = viz.mask_mesh(m, LPS_AFFINE)
    # LPS affine: world x = -i, so x range must be within [-10, -4]
    assert v[:, 0].min() >= -10 and v[:, 0].max() <= -4
    assert viz.mask_mesh(np.zeros((5, 5, 5), bool), LPS_AFFINE) is None


def test_overlay_and_stl(tmp_path):
    rgb = np.zeros((4, 4, 3), np.uint8)
    seg = np.array([[0, 2, 1, 4]] * 4)
    out = viz.overlay_regions(rgb, seg, opacity=1.0)
    assert tuple(out[0, 3]) == viz.config.REGION_COLORS["ET"]
    m = np.zeros((12, 12, 12), bool)
    m[3:8, 3:8, 3:8] = True
    p = viz.export_stl({"WT": viz.mask_mesh(m, np.eye(4))}, tmp_path / "x.stl")
    assert p.stat().st_size > 84

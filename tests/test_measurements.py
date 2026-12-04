import numpy as np

from neuroguard.measurements import connected_components, measure_segmentation, voxel_volume_mm3


def test_voxel_volume_from_affine():
    aff = np.diag([0.5, -0.5, 2.0, 1.0])
    assert abs(voxel_volume_mm3(aff) - 0.5) < 1e-12
    rot = np.eye(4)
    c, s = np.cos(0.3), np.sin(0.3)
    rot[:2, :2] = [[c, -s], [s, c]]
    assert abs(voxel_volume_mm3(rot @ np.diag([2, 2, 2, 1])) - 8.0) < 1e-9


def test_nested_volumes_not_summed():
    seg = np.zeros((20, 20, 20), np.uint8)
    seg[0:10, 0:10, 0:10] = 2   # 1000
    seg[2:6, 2:6, 2:6] = 1      # 64
    seg[3:5, 3:5, 3:5] = 4      # 8
    m = measure_segmentation(seg, np.diag([1.0, 1.0, 2.0, 1.0]))
    assert m["regions"]["WT"]["voxel_count"] == 1000
    assert m["regions"]["TC"]["voxel_count"] == 64
    assert m["regions"]["ET"]["voxel_count"] == 8
    assert abs(m["regions"]["WT"]["volume_cm3"] - 2.0) < 1e-9     # 1000 voxels * 2 mm3
    sub = m["subregions_exclusive"]
    assert sub["NCR_NET"]["voxel_count"] + sub["ED"]["voxel_count"] + sub["ET"]["voxel_count"] == 1000
    assert m["regions"]["WT"]["bbox_size_mm"] == [10.0, 10.0, 20.0]
    assert abs(m["proportions"]["ET_over_TC"] - 8 / 64) < 1e-9


def test_components_and_empty():
    seg = np.zeros((10, 10, 10), np.uint8)
    seg[1, 1, 1] = 2
    seg[7:9, 7:9, 7:9] = 2
    cc = connected_components(seg > 0)
    assert cc["n_components"] == 2 and cc["component_sizes_voxels"] == [8, 1]
    m = measure_segmentation(np.zeros((5, 5, 5), np.uint8), np.eye(4))
    assert m["regions"]["WT"]["voxel_count"] == 0 and m["regions"]["WT"]["centroid_voxel"] is None
    assert m["proportions"]["TC_over_WT"] is None

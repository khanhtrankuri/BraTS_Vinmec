"""Training-overlap tooling: split reconstruction semantics and mapping join (synthetic IDs only)."""
import numpy as np
import pandas as pd
import pytest

from neuroguard.overlap import overlap_table, reconstruct_bundle_split


def _subjects():
    return [(f"Brats18_TCIA0{i % 9}_{i:03d}_1", "HGG") for i in range(210)] + [(f"Brats18_TCIA1{i % 3}_{i:03d}_1", "LGG") for i in range(75)]


def test_split_sizes_match_bundle_readme():
    split = reconstruct_bundle_split(_subjects())
    counts = pd.Series(split).value_counts().to_dict()
    assert counts == {"train": 200, "test": 43, "validation": 42}


def test_split_is_deterministic_and_input_order_invariant():
    s = _subjects()
    assert reconstruct_bundle_split(s) == reconstruct_bundle_split(list(reversed(s)))


def test_split_matches_sklearn_if_available():
    sk = pytest.importorskip("sklearn.model_selection")
    s = _subjects()
    paths = sorted(f"training/{g}/{x}" for x, g in s)
    np.random.seed(123)
    tr, other = sk.train_test_split(paths, train_size=200)
    va, te = sk.train_test_split(other, train_size=0.5)
    ours = reconstruct_bundle_split(s)
    assert all(ours[p.split("/")[-1]] == "train" for p in tr)
    assert all(ours[p.split("/")[-1]] == "validation" for p in va)
    assert all(ours[p.split("/")[-1]] == "test" for p in te)


def test_overlap_table_join():
    s = _subjects()
    m = pd.DataFrame({"Grade": [g for _, g in s], "BraTS_2018_subject_ID": [x for x, _ in s],
                      "TCGA_TCIA_subject_ID": [f"TCGA-ZZ-{i:04d}" for i in range(len(s))]})
    df, summ = overlap_table(["TCGA-ZZ-0000", "TCGA-ZZ-9999"], m)
    assert df.loc[0, "in_brats2018_training_set"] and not df.loc[1, "in_brats2018_training_set"]
    assert df.loc[0, "reconstructed_bundle_fold"] in ("train", "validation", "test")
    assert summ["fold_reconstruction_valid"] and "RECONSTRUCTED" in summ["fold_status"]

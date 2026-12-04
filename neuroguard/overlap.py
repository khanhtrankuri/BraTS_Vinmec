"""Patient-level overlap between the evaluation cohort and the model's training data.

The MONAI bundle was trained on BraTS 2018 training data (285 subjects), split by the
bundle's ``scripts/prepare_datalist.py`` into 200 train / 42 validation / 43 test after
``monai.utils.set_determinism(seed=123)``. No datalist file ships with the bundle.

Two separate questions are answered here:

1. **Is a TCGA-LGG patient in the BraTS 2018 training set?** This is *verified* from a
   BraTS ``name_mapping.csv``, which maps BraTS subject IDs to TCGA/TCIA IDs. That file
   is distributed with the BraTS 2019/2020 training data. It is not bundled here and must
   be supplied by the user.
2. **Which fold of the model's own split was it in?** This is *reconstructed*, not
   verified. The split script is replayed exactly: sorted ``training/<grade>/<subject>``
   paths, NumPy global RandomState(123), and the sklearn ``ShuffleSplit`` permutation
   semantics used by ``train_test_split``. That is only correct if the bundle authors
   ran the script unmodified on the original folder layout.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

MAPPING_COLUMNS = {"brats2018": "BraTS_2018_subject_ID", "tcga": "TCGA_TCIA_subject_ID", "grade": "Grade"}
BUNDLE_SPLIT = {"seed": 123, "train_size": 200, "val_fraction_of_rest": 0.5}


def load_name_mapping(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    missing = [v for v in MAPPING_COLUMNS.values() if v.lower() not in cols]
    if missing:
        raise ValueError(f"{path} lacks required columns {missing}; found {list(df.columns)}")
    df = df.rename(columns={cols[v.lower()]: v for v in MAPPING_COLUMNS.values()})
    return df


def _shuffle_split(n: int, n_train: int, n_test: int, rng: np.random.RandomState):
    """sklearn ShuffleSplit._iter_indices (first split): permutation, test first, then train."""
    perm = rng.permutation(n)
    return perm[n_test:n_test + n_train], perm[:n_test]


def reconstruct_bundle_split(subjects: list[tuple[str, str]], seed: int = BUNDLE_SPLIT["seed"],
                             train_size: int = BUNDLE_SPLIT["train_size"]) -> dict[str, str]:
    """Replay prepare_datalist.py. ``subjects`` = [(brats18_id, grade 'HGG'/'LGG'), ...].

    Returns {brats18_id: 'train' | 'validation' | 'test'}.
    """
    paths = sorted(f"training/{g}/{s}" for s, g in subjects)
    ids = [p.split("/")[-1] for p in paths]
    rng = np.random.RandomState(seed)  # == np.random.seed(seed) followed by use of the global RNG
    n = len(ids)
    tr, rest = _shuffle_split(n, train_size, n - train_size, rng)
    rest_ids = [ids[i] for i in rest]
    m = len(rest_ids)
    n_val = int(math.floor(BUNDLE_SPLIT["val_fraction_of_rest"] * m))
    va, te = _shuffle_split(m, n_val, m - n_val, rng)
    out = {ids[i]: "train" for i in tr}
    out.update({rest_ids[i]: "validation" for i in va})
    out.update({rest_ids[i]: "test" for i in te})
    return out


def overlap_table(case_ids: list[str], mapping: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    b, t, g = MAPPING_COLUMNS["brats2018"], MAPPING_COLUMNS["tcga"], MAPPING_COLUMNS["grade"]
    m18 = mapping[mapping[b].notna() & (mapping[b].astype(str).str.strip() != "")]
    subjects = [(str(r[b]).strip(), str(r[g]).strip()) for _, r in m18.iterrows()]
    split = reconstruct_bundle_split(subjects) if len(subjects) > BUNDLE_SPLIT["train_size"] else {}
    tcga_to_18 = {str(r[t]).strip().upper(): str(r[b]).strip() for _, r in m18.iterrows() if pd.notna(r[t])}
    rows = []
    for cid in case_ids:
        pid = cid.split("_")[0].upper()
        b18 = tcga_to_18.get(pid)
        rows.append({"case_id": cid, "in_brats2018_training_set": b18 is not None, "brats2018_subject_id": b18,
                     "reconstructed_bundle_fold": split.get(b18) if b18 else None})
    df = pd.DataFrame(rows)
    summary = {
        "n_brats2018_subjects_in_mapping": len(subjects),
        "n_cases": len(df), "n_in_brats2018_training_set": int(df["in_brats2018_training_set"].sum()),
        "reconstructed_fold_counts": df["reconstructed_bundle_fold"].value_counts(dropna=False).to_dict(),
        "fold_reconstruction_valid": len(subjects) == 285,
        "membership_status": "VERIFIED from name_mapping.csv",
        "fold_status": "RECONSTRUCTED (assumes unmodified prepare_datalist.py run; not verified against an official datalist)",
    }
    return df, summary

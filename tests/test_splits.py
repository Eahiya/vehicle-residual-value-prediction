import pandas as pd
import pytest

from vrv import config as C
from vrv.split import assign_splits, feature_groups

pytestmark = pytest.mark.skipif(not C.SPLITS_CSV.exists(), reason="splits not built")


@pytest.fixture(scope="module")
def splits():
    return pd.read_csv(C.SPLITS_CSV)


def test_four_splits_cover_all_rows(splits):
    assert set(splits.split) == {"train", "validation", "calibration", "test"}
    assert splits.split.notna().all()
    assert len(splits) == len(pd.read_csv(C.LUXURY_CLEAN))


def test_no_row_or_feature_overlap_between_splits(splits):
    g = feature_groups(splits)
    per_group = splits.assign(g=g.values).groupby("g").split.nunique()
    assert (per_group == 1).all(), "identical feature rows must sit in a single split"
    full = splits.drop(columns="split").apply(tuple, axis=1)
    for a in ["train", "validation", "calibration"]:
        for b in ["validation", "calibration", "test"]:
            if a != b:
                assert not set(full[splits.split == a]) & set(full[splits.split == b])


def test_split_is_deterministic(splits):
    again = assign_splits(splits.drop(columns="split"))
    assert (again.values == splits.split.values).all()


def test_split_sizes_reasonable(splits):
    frac = splits.split.value_counts(normalize=True)
    assert 0.5 < frac["train"] < 0.6
    for s in ["validation", "calibration", "test"]:
        assert 0.12 < frac[s] < 0.18

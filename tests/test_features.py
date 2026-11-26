from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from titanic.features import (
    AgeByTitleImputer,
    GroupSurvivalEncoder,
    build_preprocessor,
    extract_title,
    load,
    travel_groups,
)


def test_extract_title_maps_aliases_and_rare():
    names = pd.Series(
        [
            "Braund, Mr. Owen Harris",
            "Doe, Mlle. Jane",
            "Rothes, the Countess. of (Lucy)",
            "Smith, Master. Tom",
            "Byles, Rev. Thomas",
        ]
    )
    assert extract_title(names).tolist() == ["Mr", "Miss", "Rare", "Master", "Rare"]


def _frame(**cols):
    df = pd.DataFrame(cols)
    df.index = pd.RangeIndex(1, len(df) + 1, name="PassengerId")
    return df


def test_travel_groups_links_family_and_shared_ticket():
    df = pd.DataFrame(
        {
            "Name": ["Smith, Mr. A", "Smith, Mrs. B", "Jones, Miss. C", "Brown, Mr. D"],
            "Pclass": [3, 3, 3, 1],
            "Ticket": ["12341", "12342", "12342", "99"],  # consecutive family tickets; nanny shares one
            "Embarked": ["S", "S", "S", "C"],
        }
    )
    g = travel_groups(df)
    assert g[0] == g[1] == g[2]
    assert g[3] != g[0]


def test_age_imputer_uses_fit_medians_only():
    train = _frame(Title=["Master", "Master", "Mr"], Age=[2.0, 6.0, 40.0])
    test = _frame(Title=["Master", "Mr", "Rare"], Age=[np.nan, np.nan, np.nan])
    out = AgeByTitleImputer().fit(train).transform(test)
    assert out["Age"].tolist() == [4.0, 40.0, 6.0]  # Rare falls back to the global median
    assert out["IsChild"].tolist() == [1, 0, 1]


def test_group_survival_never_sees_own_label():
    X = _frame(Group=[0, 0, 0, 1], WomanOrChild=[1, 1, 0, 1])
    y = pd.Series([1, 0, 0, 1], index=X.index)
    out = GroupSurvivalEncoder().fit(X, y).transform(X)
    # Row 1 sees only row 2 (died); row 2 sees only row 1 (survived);
    # row 3 (adult man) sees both; row 4 is alone in its group.
    assert out["GroupSurvival"].tolist() == [0.0, 1.0, 0.5, 0.5]
    assert out["GroupKnown"].tolist() == [1, 1, 1, 0]


def test_group_survival_flipping_own_label_does_not_change_own_feature():
    X = _frame(Group=[0, 0, 0], WomanOrChild=[1, 1, 1])
    a = GroupSurvivalEncoder().fit(X, pd.Series([1, 1, 0], index=X.index)).transform(X)
    b = GroupSurvivalEncoder().fit(X, pd.Series([0, 1, 0], index=X.index)).transform(X)
    assert a.loc[1, "GroupSurvival"] == b.loc[1, "GroupSurvival"]


DATA = Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.fixture(scope="module")
def data():
    if not (DATA / "train.csv").exists():
        pytest.skip("Kaggle data not downloaded (run `make data`)")
    return load(str(DATA))


def test_load_shapes_and_no_target(data):
    X, y, X_test = data
    assert len(X) == len(y) == 891 and len(X_test) == 418
    assert "Survived" not in X.columns
    assert list(X.columns) == list(X_test.columns)


def test_preprocessor_output_is_complete(data):
    X, y, X_test = data
    prep = build_preprocessor().fit(X, y)
    for frame in (X, X_test):
        out = prep.transform(frame)
        assert out.shape[0] == len(frame)
        assert not np.isnan(out).any()


def test_woman_child_group_rule():
    from titanic.models import WomanChildGroupRule

    X = pd.DataFrame(
        {
            "IsMale": [0, 0, 1, 1, 1],
            "Title": ["Mrs", "Miss", "Master", "Master", "Mr"],
            "GroupKnown": [0, 1, 1, 1, 1],
            "GroupSurvival": [0.5, 0.0, 1.0, 0.5, 1.0],
        }
    )
    # woman alone lives; woman whose group died dies; boy whose group lived lives;
    # boy with mixed group dies; adult man dies regardless.
    assert WomanChildGroupRule().fit(X, None).predict(X).tolist() == [1, 0, 1, 0, 0]


def test_choose_prefers_simplest_within_one_se():
    from titanic.train import choose

    results = pd.DataFrame(
        {
            "model": ["simple", "medium", "complex"],
            "cv_mean": [0.80, 0.835, 0.84],
            "cv_se": [0.01, 0.01, 0.01],
        }
    )
    assert choose(results) == "medium"

"""Feature engineering for the Titanic dataset.

Two stages, kept separate on purpose:

1. :func:`engineer` adds row-level features that need no fitted statistics
   (titles, family size, ticket groups). Ticket group sizes are counted over
   train + test together: this uses no labels, so it does not leak the target.
   Passengers are also linked into travelling *groups* (same family or same
   ticket), again without looking at labels.
2. :func:`build_preprocessor` returns a scikit-learn transformer for everything
   that *does* learn statistics from data (age medians, scaling, one-hot
   encoding). Inside a ``Pipeline`` these are refit on each cross-validation
   fold, so validation folds never influence their own preprocessing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Survived"
ID = "PassengerId"

COMMON_TITLES = {"Mr", "Mrs", "Miss", "Master"}
TITLE_ALIASES = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}

NUMERIC = [
    "Pclass",
    "Age",
    "FamilySize",
    "TicketGroup",
    "LogFarePP",
    "IsMale",
    "HasCabin",
    "IsChild",
    "GroupSurvival",
    "GroupKnown",
]
CATEGORICAL = ["Title", "FamilyType", "Embarked"]
# Columns consumed by fitted transformers, not fed to the model directly.
HELPERS = ["Group", "WomanOrChild"]
# Created inside the pipeline (they need fitted statistics or labels).
DERIVED = ["IsChild", "GroupSurvival", "GroupKnown"]


def extract_title(names: pd.Series) -> pd.Series:
    """'Braund, Mr. Owen Harris' -> 'Mr'. Uncommon titles collapse into 'Rare'."""
    title = names.str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    title = title.replace(TITLE_ALIASES)
    return title.where(title.isin(COMMON_TITLES), "Rare")


def family_type(size: pd.Series) -> pd.Series:
    """Bucket family size into the three regimes seen in the EDA."""
    return pd.cut(size, bins=[0, 1, 4, np.inf], labels=["Alone", "Small", "Large"]).astype(str)


def travel_groups(df: pd.DataFrame) -> np.ndarray:
    """Link passengers who travelled together and return a group id per row.

    Two passengers are linked if they share a ticket number, or if they look
    like the same family: same surname, class, port and ticket number except
    the last digit (families often bought consecutive tickets). Groups are the
    connected components of those links, so a nanny on the family's ticket
    joins the family even though her surname differs.
    """
    surname = df["Name"].str.split(",").str[0].str.strip()
    family_key = (
        surname + "|" + df["Pclass"].astype(str) + "|" + df["Ticket"].str[:-1] + "|" + df["Embarked"].astype(str)
    )
    rows = np.arange(len(df))
    edges = []
    for key in (family_key, df["Ticket"]):
        first = pd.Series(rows).groupby(key.to_numpy()).transform("first").to_numpy()
        edges.append((rows, first))
    src = np.concatenate([e[0] for e in edges])
    dst = np.concatenate([e[1] for e in edges])
    graph = coo_matrix((np.ones_like(src), (src, dst)), shape=(len(df), len(df)))
    _, labels = connected_components(graph, directed=False)
    return labels


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add label-free features. Pass train and test concatenated."""
    out = df.copy()
    out["Title"] = extract_title(out["Name"])
    out["IsMale"] = (out["Sex"] == "male").astype(int)
    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
    out["FamilyType"] = family_type(out["FamilySize"])
    out["TicketGroup"] = out.groupby("Ticket")["Ticket"].transform("size")
    # Fare is the price of the whole ticket: divide by the people sharing it.
    out["LogFarePP"] = np.log1p(out["Fare"] / out["TicketGroup"])
    out["HasCabin"] = out["Cabin"].notna().astype(int)
    out["Embarked"] = out["Embarked"].fillna("S")  # 2 rows; S is by far the most common port
    out["Group"] = travel_groups(out)
    out["WomanOrChild"] = ((out["IsMale"] == 0) | (out["Title"] == "Master")).astype(int)
    return out


class AgeByTitleImputer(BaseEstimator, TransformerMixin):
    """Fill missing ages with the median age of the passenger's title.

    Also adds ``IsChild`` once ages are complete. Medians are learned in
    ``fit``, so in cross-validation they come from the training folds only.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.medians_ = X.groupby("Title")["Age"].median()
        self.global_median_ = X["Age"].median()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        fill = X["Title"].map(self.medians_).fillna(self.global_median_)
        X["Age"] = X["Age"].fillna(fill)
        X["IsChild"] = (X["Age"] <= 12).astype(int)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(input_features) + ["IsChild"], dtype=object)


class GroupSurvivalEncoder(BaseEstimator, TransformerMixin):
    """Survival rate of the *other* women and children in a passenger's group.

    "Women and children first" was applied group by group: when a family's
    women and children died, it was usually together (often in 3rd class, far
    from the boats). This turns that into two features:

    * ``GroupSurvival``: share of the passenger's *other* group members who are
      women or children, are in the training data, and survived. 0.5 when
      there are none.
    * ``GroupKnown``: 1 if at least one such member exists.

    Only labels seen in ``fit`` are used, and a passenger never counts towards
    their own rate, so the feature cannot leak a row's own label, either in
    cross-validation or on the test set.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series):
        wc = X["WomanOrChild"].to_numpy() == 1
        labels = pd.Series(np.asarray(y)[wc], index=X.index[wc])
        groups = X["Group"].to_numpy()[wc]
        self.labels_ = labels
        self.sum_ = labels.groupby(groups).sum()
        self.count_ = labels.groupby(groups).size()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        # Group totals, minus the passenger's own label if it was in the fit data.
        own = self.labels_.reindex(X.index)
        s = X["Group"].map(self.sum_).fillna(0).to_numpy(dtype=float) - own.fillna(0).to_numpy(dtype=float)
        n = X["Group"].map(self.count_).fillna(0).to_numpy(dtype=float) - own.notna().to_numpy(dtype=float)
        known = n > 0
        X["GroupSurvival"] = np.where(known, s / np.where(known, n, 1), 0.5)
        X["GroupKnown"] = known.astype(int)
        return X


def build_preprocessor(encode: bool = True) -> Pipeline:
    """Age imputation and group survival, then (if ``encode``) scaling of
    numeric and one-hot encoding of categorical columns.

    ``encode=False`` keeps a readable DataFrame, for the rule-based models.
    """
    steps = [("age", AgeByTitleImputer()), ("group", GroupSurvivalEncoder())]
    if not encode:
        return Pipeline(steps)
    columns = ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(steps + [("columns", columns)])


def load(raw_dir: str = "data/raw") -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Read the raw CSVs and return ``(X_train, y_train, X_test)`` with engineered features."""
    train = pd.read_csv(f"{raw_dir}/train.csv")
    test = pd.read_csv(f"{raw_dir}/test.csv")
    full = engineer(pd.concat([train.drop(columns=TARGET), test], ignore_index=True))
    model_cols = [ID] + [c for c in NUMERIC + CATEGORICAL if c not in DERIVED] + HELPERS
    X = full[model_cols].set_index(ID)
    n = len(train)
    return X.iloc[:n], train[TARGET].set_axis(X.index[:n]), X.iloc[n:]

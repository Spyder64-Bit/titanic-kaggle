"""Candidate models and their hyperparameter grids.

Every model is wrapped in the same preprocessing pipeline, so they are
compared on equal terms.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from titanic.features import build_preprocessor


class RuleModel(ClassifierMixin, BaseEstimator):
    """Base for hand-written rules: nothing to learn, reads named columns."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self


class GenderBaseline(RuleModel):
    """Kaggle's reference rule: every woman survives, every man dies."""

    def predict(self, X):
        return (X["IsMale"].to_numpy() == 0).astype(int)


class WomanChildGroupRule(RuleModel):
    """Gender rule, corrected by the fate of the passenger's group.

    * Women survive, unless every other woman and child in their group died.
    * Men die, except boys ("Master") whose group's women and children all survived.
    """

    def predict(self, X):
        female = X["IsMale"].to_numpy() == 0
        boy = X["Title"].to_numpy() == "Master"
        known = X["GroupKnown"].to_numpy() == 1
        rate = X["GroupSurvival"].to_numpy()
        pred = female.copy()
        pred[female & known & (rate == 0)] = False
        pred[boy & known & (rate == 1)] = True
        return pred.astype(int)


SEED = 42

# name -> (estimator, grid). Grid keys refer to the "model" step of the pipeline.
# Ordered from simplest to most complex: model selection relies on this order.
CANDIDATES = {
    "Gender baseline": (GenderBaseline(), {}),
    "Woman-child-group rule": (WomanChildGroupRule(), {}),
    "Logistic regression": (
        LogisticRegression(max_iter=2000),
        {"C": [0.03, 0.1, 0.3, 1, 3]},
    ),
    "SVM (RBF)": (
        SVC(kernel="rbf", random_state=SEED),
        {"C": [0.3, 1, 3], "gamma": ["scale", 0.03, 0.1]},
    ),
    "Random forest": (
        RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1),
        {"max_depth": [4, 6, 8], "min_samples_leaf": [1, 3]},
    ),
    "Gradient boosting": (
        HistGradientBoostingClassifier(random_state=SEED),
        {"learning_rate": [0.03, 0.1], "max_depth": [2, 3, 4], "max_iter": [100, 200]},
    ),
}


def make_pipeline(estimator) -> Pipeline:
    encode = not isinstance(estimator, RuleModel)
    return Pipeline([("prep", build_preprocessor(encode=encode)), ("model", estimator)])


def make_search(name: str, n_jobs: int = -1) -> GridSearchCV:
    """Grid search over one candidate, tuned with 5-fold stratified CV."""
    estimator, grid = CANDIDATES[name]
    return GridSearchCV(
        make_pipeline(estimator),
        param_grid={f"model__{k}": v for k, v in grid.items()},
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        scoring="accuracy",
        n_jobs=n_jobs,
    )

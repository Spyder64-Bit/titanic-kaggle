"""Evaluate all candidate models, then train the chosen one and write a submission.

Model choice uses the one-standard-error rule: the *simplest* candidate whose
mean CV accuracy is within one standard error of the best. Differences smaller
than that are noise, and simpler models generalize better.

Usage::

    python -m titanic.train              # nested CV for every model + submission
    python -m titanic.train --repeats 1  # faster, noisier estimate
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from titanic.features import ID, TARGET, load
from titanic.models import CANDIDATES, SEED, make_search

ROOT = Path(__file__).resolve().parents[2]


def evaluate(X: pd.DataFrame, y: pd.Series, repeats: int = 3) -> pd.DataFrame:
    """Nested CV: the outer loop scores, the inner GridSearchCV tunes.

    Tuning inside each outer fold means the reported accuracy is an honest
    estimate of the *whole procedure*, not of hyperparameters picked on the
    same data they are scored on.
    """
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
    rows = []
    for name in CANDIDATES:
        start = time.perf_counter()
        scores = cross_val_score(make_search(name, n_jobs=1), X, y, cv=outer, scoring="accuracy", n_jobs=-1)
        rows.append({"model": name, "cv_mean": scores.mean(), "cv_std": scores.std(),
                     "seconds": time.perf_counter() - start})
        print(f"  {name:<22} {scores.mean():.4f} ± {scores.std():.4f}")
    results = pd.DataFrame(rows)
    results["cv_se"] = results["cv_std"] / np.sqrt(outer.get_n_splits())
    return results


def choose(results: pd.DataFrame) -> str:
    """Simplest model within one standard error of the best (rows are in simplicity order)."""
    best = results.loc[results["cv_mean"].idxmax()]
    threshold = best["cv_mean"] - best["cv_se"]
    return results.loc[results["cv_mean"] >= threshold, "model"].iloc[0]


def fit_and_predict(name: str, X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame):
    search = make_search(name).fit(X, y)
    preds = pd.DataFrame({ID: X_test.index, TARGET: search.predict(X_test).astype(int)})
    return search, preds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=3, help="repeats of the outer 5-fold CV")
    parser.add_argument("--model", choices=list(CANDIDATES), help="skip evaluation and train this model")
    args = parser.parse_args()

    X, y, X_test = load(str(ROOT / "data" / "raw"))

    if args.model:
        best = args.model
    else:
        print(f"Nested cross-validation (5 folds x {args.repeats} repeats):")
        results = evaluate(X, y, args.repeats)
        out = ROOT / "reports" / "cv_results.csv"
        results.round(4).to_csv(out, index=False)
        print(f"Saved {out.relative_to(ROOT)}")
        best = choose(results)
        top = results.loc[results["cv_mean"].idxmax()]
        print(f"Highest CV: {top['model']} {top['cv_mean']:.4f} (SE {top['cv_se']:.4f}); "
              f"simplest within 1 SE: {best}")

    search, preds = fit_and_predict(best, X, y, X_test)
    print(f"\nChosen: {best}  params={search.best_params_ or 'none'}  inner-CV={search.best_score_:.4f}")

    sub_dir = ROOT / "submissions"
    sub_dir.mkdir(exist_ok=True)
    slug = "".join(c if c.isalnum() else "_" for c in best.lower()).strip("_").replace("__", "_")
    path = sub_dir / f"submission_{slug}.csv"
    preds.to_csv(path, index=False)
    print(f"Wrote {path.relative_to(ROOT)} ({len(preds)} rows, {preds[TARGET].mean():.1%} predicted survivors)")


if __name__ == "__main__":
    main()

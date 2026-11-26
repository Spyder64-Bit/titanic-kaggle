# Titanic: Machine Learning from Disaster

[![CI](https://github.com/Spyder64-Bit/titanic-kaggle/actions/workflows/ci.yml/badge.svg)](https://github.com/Spyder64-Bit/titanic-kaggle/actions/workflows/ci.yml)

My solution to the Kaggle [Titanic](https://www.kaggle.com/competitions/titanic) competition: predict which passengers survived the sinking.

**Public leaderboard: 0.80143.** Nested cross-validation: 84.1%.

📓 Short version as a Kaggle notebook: **[Titanic: Two Rules Beat a Random Forest](https://www.kaggle.com/code/giorgiocaruso/titanic-two-rules-beat-a-random-forest)**

The final model is a two-line rule built on one engineered feature. Tuned random forests and gradient boosting score the same in cross-validation but worse on the leaderboard. Finding out why was the most interesting part of the project.

![Model comparison](reports/figures/model_comparison.png)

## Approach

### 1. Exploration ([`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb))

"Women and children first" is visible everywhere in the data, and class decides how far it applied:

![Survival by sex and class](reports/figures/survival_sex_class.png)

* **Sex** is the strongest predictor (74% of women vs 19% of men survived), and **class** matters within each sex.
* The **title** in each name ("Master" = boy) separates boys from adult men and makes a good basis for filling missing ages.
* **Family size** and **shared tickets** have a hump shape: travelling alone or in large groups was worst.
* Fare, cabin and port mostly stand in for class.

### 2. Features without leakage ([`src/titanic/features.py`](src/titanic/features.py))

Everything that learns from data runs inside a scikit-learn `Pipeline`, so it is refit on every cross-validation fold:

* **Age** is imputed with the median age of the passenger's title, using training-fold medians only.
* **Travelling groups** link passengers who share a ticket or look like the same family (surname, class, port, ticket number apart from the last digit). Groups are the connected components of those links, so a nanny on the family's ticket joins the family.
* **Group survival** is the survival rate of the *other* women and children in the passenger's group. A passenger's own label is never used for their own feature, and this is unit-tested.

![Group survival](reports/figures/group_survival.png)

For women and boys the group's fate is close to decisive. These are exactly the passengers the gender rule gets wrong.

### 3. Models and selection ([`notebooks/02_modeling.ipynb`](notebooks/02_modeling.ipynb))

Six candidates were scored with **nested cross-validation** (outer 5-fold × 3 repeats; inner 5-fold grid search), so hyperparameters are never tuned on the data they are scored on.

| Model | Nested CV | Public LB |
|---|---|---|
| Gender baseline (women live, men die) | 78.7% | 76.6%¹ |
| **Woman-child-group rule** | **84.1%** | **80.1%** |
| Logistic regression | 83.9% | |
| SVM (RBF) | 84.3% | |
| Random forest | 84.4% | 78.0% |
| Gradient boosting (before group features) | 83.1% | 76.3% |

¹ Kaggle's reference `gender_submission.csv`.

The five models with group features fall within about half a point of each other, which is inside the CV noise. `train.py` therefore applies the **one-standard-error rule**: pick the *simplest* model within one standard error of the best. That is the **woman-child-group rule**:

> Women survive, unless every other woman and child in their group died.
> Men die, except boys whose group's women and children all survived.

Permutation importance shows why the flexible models generalize worse: fare, cabin and family-size features have *negative* hold-out importance, meaning the forest uses them to fit noise.

*For transparency: the one-SE rule was written into `train.py` after the leaderboard submissions. It is a standard rule, but the leaderboard gap motivated adding it.*

### 4. Where it still fails

86 of the 140 out-of-fold errors are **adult men who survived** (16% of adult men). Nothing in the data reliably identifies which men got into a lifeboat, and that is roughly the ceiling for honest Titanic scores (~78–81%).

## What I learned

* **A good feature beats a better model.** Group survival added 1–1.5 points to every model. Swapping models added nothing.
* **Cross-validation ties should go to the simpler model.** On 891 rows, differences under ~0.6 points are noise, and the simplest of the tied models did best on unseen data.
* **Leakage hides in feature engineering.** Group survival is target encoding, so it must be computed inside each fold and exclude the passenger's own label. Otherwise CV scores look far better than they are.

## Reproduce

```bash
make setup       # venv + dependencies (Python ≥ 3.11)
make data        # download data via the Kaggle API (needs a token and accepted rules)
make test        # unit tests
make lint        # ruff lint + format check
make train       # nested CV of all models, choose one, write submissions/*.csv
make notebooks   # re-execute both notebooks and regenerate figures
make submit FILE=submissions/submission_woman_child_group_rule.csv MSG="..."
```

## Project structure

```
├── data/raw/            # Kaggle CSVs (not committed, see Kaggle's rules)
├── notebooks/
│   ├── 01_eda.ipynb             # exploration
│   └── 02_modeling.ipynb        # features, model comparison, error analysis
├── src/titanic/
│   ├── features.py      # feature engineering, travel groups, leak-free encoders
│   ├── models.py        # candidate models (incl. rule models) and grids
│   ├── train.py         # nested CV, one-SE selection, submission
│   └── plotting.py      # shared chart style
├── kaggle/              # self-contained Kaggle notebook + kernel metadata
├── tests/               # unit tests (leakage checks, imputation, rules)
├── reports/
│   ├── figures/         # charts used here
│   ├── cv_results.csv   # latest nested-CV scores
│   └── leaderboard.csv  # every submission and its public score
└── submissions/         # generated predictions
```

## License

Code is released under the [MIT License](LICENSE). The Titanic data belongs to Kaggle and is not redistributed here.

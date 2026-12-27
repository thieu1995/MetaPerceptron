# Version 2.3.0

### New architectures

- Add `architecture="residual"` to gradient and Mealpy estimators for deep MLPs with skip connections and configurable block widths.
- Add `architecture="tabm"` and `architecture="tabm-mini"` to gradient estimators for numeric tabular data. Both train a shared-weight ensemble for classification or regression. TabM-mini shares all hidden-layer parameters and learns an input adapter for each member.

### Classifier API

- Both `predict_proba()` methods return probabilities in `classes_` order. Binary output changes from `(n_samples, 1)` to `(n_samples, 2)`. Use `model.predict_proba(X)[:, 1:2]` to keep the positive-class column.
- Train gradient classifiers with logits and return original class labels from `predict()`.

### Compatibility and fixes

- Require Mealpy 3.1.0 or later. CI covers Python 3.8 through 3.14.
- Make seeded fits, comparisons and randomized searches repeatable under the same runtime settings.
- Fix parallel Mealpy objective evaluation, early stopping, bounds, and Yeo–Johnson scaling.
- Update examples, documentation, CI and distribution checks.

----------------------------------------------------------------------------------------

# Version 2.2.0

+ Update latest version of dependencies `mealpy` to 3.0.2 and `permetrics` to 2.0.0
+ Update init() in `MhaMlpRegressor`, `MhaMlpClassifier`, and `MhaMlpComparator` classes.
+ Update workflows, examples, tests, documents, citations, and readme.

----------------------------------------------------------------------------------------

# Version 2.1.0

+ Fix bug name of optimizer in `MhaMlp` models
+ Fix bug encoding labels data in `Data` class
+ Add GPU support for Gradient Descent-trained MLP models
+ Rename `optim_paras` to `optim_params` in all models.
+ Fix bug in `validator` module
+ Fix bug missing loss_train in Gradient Descent-trained MLP models
+ Update examples, tests, documents, citations, and readme.

----------------------------------------------------------------------------------------

# Version 2.0.0

+ Re-structure and re-implement the MLP, Metaheuristic-trained MLP, and Gradient Descent-trained MLP.
+ Remove the dependence of Skorch library.
+ Add `MhaMlpTuner` class: It can tune the hyper-parameters of Metaheuristic-based MLP models.
+ Add `MhaMlpComparator` class: It can compare several Metaheuristic-based MLP models.
+ Update examples, tests, and documents
+ Update requirements, citations, readme.

----------------------------------------------------------------------------------------

# Version 1.1.0

+ Add `MhaMlpRegressor` and `MhaMlpClassifier` classes
+ Add docs folder and document website
+ Update examples and tests folders
+ Add zenodo DOI, CITATION.cff

----------------------------------------------------------------------------------------

# Version 1.0.1

+ Add infors (CODE_OF_CONDUCT.md, MANIFEST.in, LICENSE, requirements.txt)
+ Add helpers modules (act_util, metric_util, scaler_util, validator, preprocessor)
+ Add MlpRegressor and MlpClassifier classes (Based on Pytorch and Skorch)
+ Add publish workflow
+ Add examples and tests folders

import random

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone, is_classifier
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import cross_val_score

from metaperceptron import MhaMlpClassifier, MhaMlpComparator, MhaMlpTuner, MlpClassifier, MlpRegressor
from metaperceptron.core.base_mlp import EarlyStopper


def test_gradient_seed_restores_rng_and_repeats_fit():
    X, y = make_classification(n_samples=32, n_features=4, random_state=5)
    y = np.where(y, "yes", "no")
    estimator = MlpClassifier(hidden_layers=(8, 4), dropout_rates=0.4, epochs=4, batch_size=4,
                              valid_rate=0.25, seed=np.int64(82), verbose=False)
    state = torch.random.get_rng_state()
    estimator.fit(X, y)
    assert torch.equal(torch.random.get_rng_state(), state)
    expected_weights = estimator.network.get_weights()
    expected_loss = estimator.loss_train
    expected_probabilities = estimator.predict_proba(X)

    torch.rand(20)
    state = torch.random.get_rng_state()
    estimator.fit(X, y)
    assert torch.equal(torch.random.get_rng_state(), state)
    np.testing.assert_array_equal(estimator.network.get_weights(), expected_weights)
    np.testing.assert_array_equal(estimator.loss_train, expected_loss)
    np.testing.assert_array_equal(estimator.predict_proba(X), expected_probabilities)
    assert estimator.predict(X[:1]).shape == (1,)
    assert set(estimator.predict(X)) <= {"no", "yes"}
    assert is_classifier(estimator)
    assert np.isfinite(cross_val_score(clone(estimator), X, y, scoring="roc_auc", cv=2)).all()

    estimator.set_seed(83)
    estimator.fit(X, y)
    assert not np.array_equal(estimator.network.get_weights(), expected_weights)


def test_early_stopping_handles_plateaus_and_validation_can_be_disabled_on_refit():
    stopper = EarlyStopper(patience=2, epsilon=0.01)
    assert [stopper.early_stop(value) for value in (1, 0.995, 0.995)] == [False, False, True]

    X = np.arange(12.0).reshape(-1, 1)
    estimator = MlpRegressor(epochs=1, valid_rate=0.25, verbose=False).fit(X, X.ravel())
    assert estimator.valid_mode
    estimator.set_params(valid_rate=None).fit(X, X.ravel())
    assert not estimator.valid_mode


@pytest.mark.parametrize("mode", ["single", "thread"])
def test_mealpy_seed_repeats_optimizer_runs(mode):
    X, y = load_iris(return_X_y=True)
    estimator = MhaMlpClassifier(hidden_layers=(3,), optim="OriginalPSO", optim_params={"epoch": 3, "pop_size": 8},
                                 dropout_rates=0.5, obj_name="F1S", mode=mode, n_workers=2,
                                 seed=np.int64(11), verbose=False)
    random_state = random.getstate()
    torch_state = torch.random.get_rng_state()
    estimator.fit(X, y)
    expected_weights = estimator.network.get_weights()
    expected_loss = estimator.loss_train.copy()
    estimator.fit(X, y)
    assert random.getstate() == random_state
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    np.testing.assert_array_equal(estimator.network.get_weights(), expected_weights)
    np.testing.assert_array_equal(estimator.loss_train, expected_loss)
    assert np.isfinite(estimator.evaluate(y, estimator.predict(X))["RS"])


def test_comparator_reuses_and_records_paired_trial_seeds(tmp_path):
    X = np.arange(12.0).reshape(-1, 1)
    comparator = MhaMlpComparator(task="regression", seed=1, hidden_layers=2,
                                  optim_dict={"BaseGA": {"epoch": 2, "pop_size": 6}, "OriginalPSO": {"epoch": 2, "pop_size": 6}})
    path = tmp_path / "nested" / "results"
    first = comparator.compare_cross_val_score(X, X.ravel(), n_trials=2, cv=2, to_csv=False, saved_file_path=path)
    assert not path.parent.exists()
    second = comparator.compare_cross_val_score(X, X.ravel(), n_trials=2, cv=2, saved_file_path=path)
    assert path.with_suffix(".csv").is_file()
    pd.testing.assert_frame_equal(first, second)
    assert len(set(comparator._trial_seeds(1001))) == 1001
    assert first.groupby("trial")["seed"].nunique().tolist() == [1, 1]


def test_random_search_seed_repeats_candidates_and_results():
    X = np.arange(12.0).reshape(-1, 1)
    tuner = MhaMlpTuner(task="regression", search_method="randomsearch", scoring="MSE", cv=2, seed=31, n_iter=2,
                        param_dict={"hidden_layers": [2, 3, 4], "verbose": [False],
                                    "optim_params": [{"epoch": 2, "pop_size": 6}]})
    tuner.fit(X, X.ravel())
    candidates = tuner.searcher.cv_results_["params"]
    scores = tuner.searcher.cv_results_["mean_test_score"]
    tuner.fit(X, X.ravel())
    assert tuner.scoring == "MSE"
    assert tuner.best_estimator_.seed == 31
    assert candidates == tuner.searcher.cv_results_["params"]
    np.testing.assert_array_equal(scores, tuner.searcher.cv_results_["mean_test_score"])

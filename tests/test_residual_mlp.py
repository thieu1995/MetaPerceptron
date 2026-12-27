import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.datasets import load_iris, make_regression

from metaperceptron import MhaMlpRegressor, MlpClassifier, MlpRegressor
from metaperceptron.core.architectures import ResidualBlock


def test_projected_residual_shortcut():
    block = ResidualBlock(3, 5, torch.nn.GLU(), dropout=0.1)
    X = torch.rand(4, 3)
    with torch.no_grad():
        block.branch[-2].weight.zero_()
        block.branch[-2].bias.zero_()
    torch.testing.assert_close(block(X), block.shortcut(X))


def test_gradient_residual_classifier_supports_clone_and_probabilities():
    X, y = load_iris(return_X_y=True)
    estimator = MlpClassifier(architecture="residual", hidden_layers=(8, 8, 4), epochs=3, verbose=False)
    fitted = clone(estimator).fit(X, y)
    assert sum(isinstance(layer, ResidualBlock) for layer in fitted.network.network) == 3
    probs = fitted.predict_proba(X[:4])
    assert probs.shape == (4, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-7)
    np.testing.assert_array_equal(fitted.predict(X[:4]), probs.argmax(axis=1))
    np.testing.assert_array_equal(fitted.network.get_weights(), estimator.fit(X, y).network.get_weights())


@pytest.mark.parametrize("model", [
    MlpRegressor(architecture="residual", hidden_layers=(4, 3), epochs=2, verbose=False),
    MhaMlpRegressor(architecture="residual", hidden_layers=(4, 3), optim_params={"epoch": 2, "pop_size": 6}, verbose=False),
])
def test_residual_regression_multioutput_and_serialization(model, tmp_path):
    X, y = make_regression(n_samples=20, n_features=3, n_targets=2, random_state=3)
    fitted = clone(model).fit(X, y)
    prediction = fitted.predict(X)
    assert prediction.shape == y.shape
    assert np.isfinite(prediction).all()
    fitted.save_model(tmp_path)
    loaded = fitted.load_model(tmp_path)
    assert loaded.get_params()["architecture"] == "residual"
    np.testing.assert_array_equal(loaded.predict(X), prediction)


def test_residual_architecture_requires_a_hidden_layer():
    X, y = load_iris(return_X_y=True)
    with pytest.raises(ValueError, match="at least one hidden layer"):
        MlpClassifier(architecture="residual", hidden_layers=(), verbose=False).fit(X, y)

import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.datasets import load_iris, make_regression

from metaperceptron import MlpClassifier, MlpRegressor
from metaperceptron.core.architectures import BatchEnsembleLinear, MemberInputScaling


def test_batch_ensemble_shares_weights_and_initializes_adapters():
    first = BatchEnsembleLinear(3, 5, ensemble_size=4, first=True)
    later = BatchEnsembleLinear(3, 5, ensemble_size=4)
    X = torch.rand(2, 4, 3)
    expected = []
    for member in range(4):
        rank_one = first.output_scale[member, :, None] * first.input_scale[member, None, :]
        expected.append(torch.nn.functional.linear(X[:, member], first.weight * rank_one, first.bias[member]))
    torch.testing.assert_close(first(X), torch.stack(expected, dim=1))
    assert first.weight.shape == (5, 3)
    assert torch.all(first.input_scale.abs() == 1)
    assert torch.all(later.input_scale == 1)
    assert torch.all(later.output_scale == 1)


@pytest.mark.parametrize("binary", [True, False])
@pytest.mark.parametrize("architecture", ["tabm", "tabm-mini"])
def test_tabm_classifier_averages_member_probabilities(binary, architecture):
    X, y = load_iris(return_X_y=True)
    if binary:
        y = y == 2
    classifier = MlpClassifier(
        architecture=architecture, ensemble_size=4, hidden_layers=(8, 6), epochs=3, verbose=False,
    ).fit(X, y)
    with torch.no_grad():
        scores = classifier.network(torch.tensor(X, dtype=torch.float32))
        if binary:
            positive = scores.sigmoid()
            probabilities = torch.cat((1 - positive, positive), dim=-1)
        else:
            probabilities = scores.softmax(dim=-1)
        expected = probabilities.mean(dim=1).numpy()
    assert scores.shape == (len(X), 4, classifier.size_output)
    assert classifier.predict_proba(X).shape == (len(X), 2 if binary else 3)
    np.testing.assert_array_equal(classifier.predict_proba(X), expected)
    np.testing.assert_array_equal(classifier.predict(X), classifier.classes_[expected.argmax(axis=1)])


@pytest.mark.parametrize("architecture", ["tabm", "tabm-mini"])
def test_tabm_regressor_trains_member_losses_and_reproduces_averages(architecture):
    X, y = make_regression(n_samples=32, n_features=4, n_targets=2, random_state=4)
    estimator = MlpRegressor(architecture=architecture, ensemble_size=4, hidden_layers=(8, 6),
                             epochs=3, batch_size=8, seed=3, verbose=False)
    fitted = clone(estimator).fit(X, y)
    tensor_X, tensor_y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    with torch.no_grad():
        members = fitted.network(tensor_X)
        expected_loss = (members - tensor_y.unsqueeze(1)).square().mean()
        torch.testing.assert_close(fitted._batch_loss(tensor_X, tensor_y), expected_loss)
    assert members.shape == (len(X), 4, y.shape[1])
    np.testing.assert_array_equal(fitted.predict(X), members.mean(dim=1).numpy())
    np.testing.assert_array_equal(fitted.predict(X), estimator.fit(X, y).predict(X))


def test_tabm_rejects_nonpositive_ensemble_size():
    X, y = load_iris(return_X_y=True)
    with pytest.raises(ValueError, match="ensemble_size must be a positive integer"):
        MlpClassifier(architecture="tabm", ensemble_size=0, verbose=False).fit(X, y)


def test_tabm_mini_keeps_only_the_input_adapter():
    X, y = load_iris(return_X_y=True)
    classifier = MlpClassifier(ensemble_size=4, hidden_layers=(8, 6), epochs=1, verbose=False)
    full = clone(classifier).set_params(architecture="tabm").fit(X, y)
    mini = clone(classifier).set_params(architecture="tabm-mini").fit(X, y)
    assert sum(isinstance(layer, MemberInputScaling) for layer in mini.network.modules()) == 1
    assert not any(isinstance(layer, BatchEnsembleLinear) for layer in mini.network.modules())
    assert mini.network.get_weights_size() < full.network.get_weights_size()

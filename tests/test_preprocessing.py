import numpy as np
import pytest
from sklearn.base import clone

from metaperceptron import Data, DataTransformer


@pytest.mark.parametrize("lmbda", [None, 0, 1.5, 2])
def test_yeo_johnson_round_trip_and_transformer_cloning(lmbda):
    X = np.array([[-3.0, -0.5], [0.0, 2.0], [1.0, 5.0]])
    transformer = DataTransformer(("yeo-johnson", "standard"), [{"lmbda": lmbda}, {}])
    encoded = transformer.fit_transform(X)
    assert np.isfinite(encoded).all()
    np.testing.assert_allclose(transformer.inverse_transform(encoded), X, atol=1e-10)
    np.testing.assert_allclose(clone(transformer).fit_transform(X), encoded)


def test_scale_preserves_feature_axis_for_one_sample():
    scaled, transformer = Data.scale([[1, 2, 3]], "standard")
    assert scaled.shape == (1, 3)
    np.testing.assert_array_equal(transformer.inverse_transform(scaled), [[1, 2, 3]])

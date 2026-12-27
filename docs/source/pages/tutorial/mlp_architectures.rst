MLP architectures
=================

The default ``architecture="mlp"`` is a fully connected feed-forward network.
``hidden_layers=(64, 32, 16)`` specifies three hidden layers. All four
estimators also accept ``architecture="residual"``.

Residual MLP
------------

Each residual block adds a shortcut to a two-layer dense branch. The branch
uses layer normalization, an activation, and dropout. A learned linear
projection lets consecutive blocks have different widths. The sequence in
``hidden_layers`` gives the width of each block.

.. code-block:: python

    from metaperceptron import MlpClassifier, MhaMlpRegressor

    classifier = MlpClassifier(
        architecture="residual", hidden_layers=(64, 64, 32),
        epochs=100, seed=42, verbose=False,
    )
    regressor = MhaMlpRegressor(
        architecture="residual", hidden_layers=(8, 4),
        optim="OriginalPSO", optim_params={"epoch": 30, "pop_size": 15},
        seed=42, verbose=False,
    )

This design adapts the feed-forward residual baseline from Gorishniy et al.
to support varying widths and sample-wise layer normalization. See
`Revisiting Deep Learning Models for Tabular Data <https://arxiv.org/abs/2106.11959>`_.

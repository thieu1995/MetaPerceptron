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

TabM
----

``MlpClassifier`` and ``MlpRegressor`` support ``architecture="tabm"`` for
numeric tabular features. TabM trains several MLP members together. Hidden
layers share their dense weight matrices and learn member-specific input
scales, output scales, and biases. Each member has its own prediction head.

Training minimizes the mean loss across members on the same batch.
Validation and prediction use the mean of member probabilities for
classification or the mean of member outputs for regression. Set
``ensemble_size`` to control the number of members.

.. code-block:: python

    from metaperceptron import MlpClassifier

    classifier = MlpClassifier(
        architecture="tabm", ensemble_size=8, hidden_layers=(64, 32),
        epochs=100, seed=42, verbose=False,
    )

This implementation uses the shared-batch setting with numeric inputs
described by Gorishniy et al. See
`TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling <https://arxiv.org/abs/2410.24210>`_.

TabM-mini
---------

Set ``architecture="tabm-mini"`` to keep a single trainable feature scaling
adapter at the input and share all hidden layer parameters. The independent
prediction heads, ``ensemble_size``, and prediction aggregation work as in TabM.

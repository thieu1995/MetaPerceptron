.. _mlp-architectures:

MLP architectures
=================

Choose an architecture with the ``architecture`` parameter. Both training
methods support classification and regression.

.. list-table::
   :header-rows: 1
   :widths: 20 25 55

   * - ``architecture``
     - Training
     - Structure
   * - ``"mlp"``
     - Gradient or Mealpy
     - Fully connected feed-forward layers (default)
   * - ``"residual"``
     - Gradient or Mealpy
     - Dense blocks with skip connections
   * - ``"tabm"``
     - Gradient
     - Shared weights and member adapters in each hidden layer
   * - ``"tabm-mini"``
     - Gradient
     - One input adapter and fully shared hidden layers

``hidden_layers=(64, 32, 16)`` specifies three hidden layers for a plain MLP,
or three blocks for a residual MLP. A single integer specifies one layer or block.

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

``MlpClassifier`` and ``MlpRegressor`` accept ``architecture="tabm"``.
Provide numeric features as a two-dimensional array with one row per sample
and encode categorical features before passing them to the estimator.
TabM trains several MLP members together. Hidden
layers share their dense weight matrices and learn member-specific input
scales, output scales, and biases. Each member has its own prediction head.

Training minimizes the mean loss across members on the same batch.
Validation and prediction use the mean of member probabilities for
classification or the mean of member outputs for regression. Set
``ensemble_size`` to a positive integer to control the number of members. The default is 32.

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

Both TabM variants use the same :ref:`probability-output` as the other classifier architectures.

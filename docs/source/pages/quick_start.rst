============
Installation
============

Library name: `MetaPerceptron`, but distributed as: `metaperceptron`. Therefore, you can


* Install the `current PyPI release <https://pypi.org/project/metaperceptron/>`_.

  .. code-block:: bash

     python -m pip install metaperceptron

* Install directly from source.

  .. code-block:: bash

     git clone https://github.com/thieu1995/MetaPerceptron.git
     cd MetaPerceptron
     python -m pip install .

* Install the current development branch.

  .. code-block:: bash

     python -m pip install git+https://github.com/thieu1995/MetaPerceptron.git@dev/2.3.0

Check the installed version from Python.

.. code-block:: python

   import metaperceptron
   print(metaperceptron.__version__)

========
Tutorial
========

.. include:: tutorial/provided_classes.rst
.. include:: tutorial/data_transformer.rst
.. include:: tutorial/data.rst
.. include:: tutorial/all_model_classes.rst
.. include:: tutorial/mlp_architectures.rst
.. include:: tutorial/model_functions.rst
.. include:: tutorial/mha_mlp_tuner.rst
.. include:: tutorial/mha_mlp_comparator.rst


Reproducibility
===============

Set ``seed`` to an integer from 0 to ``2**32 - 1`` to repeat training with the same
data, settings, and runtime. For gradient training, the seed controls network
initialization, the validation split, batch order, and stochastic layers such
as dropout. For Mealpy training it controls the optimizer and the initialization
of the PyTorch network. Mealpy evaluates candidate weights in inference mode.

Set ``random_state`` separately for external scikit-learn splits and splitters.
``MhaMlpComparator`` uses the same trial seeds for each optimizer and reports
them in the ``seed`` column. ``MhaMlpTuner(seed=42)`` seeds candidate estimators
and randomized search. Explicit estimator seeds in ``param_dict`` and a search
``random_state`` override that default.

Use the same hardware, device, dependency versions, data order, optimizer mode,
and worker settings when comparing runs. CUDA kernel choices and time-based
termination can affect repeatability. See
`PyTorch's reproducibility notes <https://docs.pytorch.org/docs/stable/notes/randomness.html>`_.

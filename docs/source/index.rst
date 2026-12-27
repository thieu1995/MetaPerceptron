.. MetaPerceptron documentation master file, created by
   sphinx-quickstart on Sat May 20 16:59:33 2023.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to MetaPerceptron's documentation!
==========================================

.. only:: builder_html

   .. image:: https://img.shields.io/github/v/release/thieu1995/MetaPerceptron
      :target: https://github.com/thieu1995/MetaPerceptron/releases

   .. image:: https://img.shields.io/pypi/wheel/metaperceptron.svg
      :target: https://pypi.org/project/metaperceptron/

   .. image:: https://badge.fury.io/py/metaperceptron.svg
      :target: https://badge.fury.io/py/metaperceptron

   .. image:: https://img.shields.io/pypi/pyversions/metaperceptron.svg
      :target: https://www.python.org/

   .. image:: https://img.shields.io/pypi/status/metaperceptron.svg
      :target: https://img.shields.io/pypi/status/metaperceptron.svg

   .. image:: https://img.shields.io/pypi/dm/metaperceptron.svg
      :target: https://img.shields.io/pypi/dm/metaperceptron.svg

   .. image:: https://github.com/thieu1995/MetaPerceptron/actions/workflows/publish-package.yml/badge.svg
      :target: https://github.com/thieu1995/MetaPerceptron/actions/workflows/publish-package.yml

   .. image:: https://static.pepy.tech/badge/metaperceptron
      :target: https://pepy.tech/projects/metaperceptron

   .. image:: https://img.shields.io/github/release-date/thieu1995/metaperceptron.svg
      :target: https://img.shields.io/github/release-date/thieu1995/metaperceptron.svg

   .. image:: https://app.readthedocs.org/projects/metaperceptron/badge/?version=latest
      :target: https://metaperceptron.readthedocs.io/en/latest/

   .. image:: https://img.shields.io/badge/Chat-on%20Telegram-blue
      :target: https://t.me/+fRVCJGuGJg1mNDg1

   .. image:: https://img.shields.io/github/contributors/thieu1995/metaperceptron.svg
      :target: https://img.shields.io/github/contributors/thieu1995/metaperceptron.svg

   .. image:: https://img.shields.io/badge/PR-Welcome-%23FF8300.svg?
      :target: https://git-scm.com/book/en/v2/GitHub-Contributing-to-a-Project

   .. image:: https://img.shields.io/badge/DOI-10.5281%2Fzenodo.10251021-blue
      :target: https://doi.org/10.5281/zenodo.10251021

   .. image:: https://img.shields.io/badge/License-GPLv3-blue.svg
      :target: https://github.com/thieu1995/MetaPerceptron/blob/main/LICENSE


MetaPerceptron (Metaheuristic-optimized Multi-Layer Perceptron) is a Python library that implements variants and the
traditional version of Multi-Layer Perceptron models. These include Metaheuristic-optimized MLP models (GA, PSO, WOA, TLO, DE, ...)
and Gradient Descent-optimized MLP models (SGD, Adam, Adelta, Adagrad, ...). It provides a comprehensive list of
optimizers for training MLP models and is also compatible with the Scikit-Learn library. With MetaPerceptron,
you can perform searches and hyperparameter tuning using the features provided by the Scikit-Learn library.

* **Free software:** GNU General Public License (GPL) V3 license
* **Provided Estimator**: `MlpRegressor`, `MlpClassifier`, `MhaMlpRegressor`, `MhaMlpClassifier`
* **Provided Utility**: `MhaMlpTuner` and `MhaMlpComparator`
* **Total Metaheuristic-based MLP Regressor**: > 200 Models
* **Total Metaheuristic-based MLP Classifier**: > 200 Models
* **Gradient training:** Adam, SGD, L-BFGS, and other PyTorch optimizers
* **Supported performance metrics**: >= 67 (47 regressions and 20 classifications)
* **Supported utility functions**: GPU for Gradient-based models, Scikit-learn compatibility, and more
* **Documentation:** https://metaperceptron.readthedocs.io
* **Python versions:** 3.8+ (tested on 3.8–3.14)
* **Dependencies:** numpy, scipy, scikit-learn, PyTorch, Mealpy 3.1.0 or later, pandas, permetrics.

.. toctree::
   :maxdepth: 4
   :caption: Quick Start:

   pages/quick_start.rst

.. toctree::
   :maxdepth: 4
   :caption: Models API:

   pages/metaperceptron.rst

.. toctree::
   :maxdepth: 4
   :caption: Support:

   pages/support.rst



Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

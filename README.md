
<p align="center">
<img style="width:100%;" src="https://thieu1995.github.io/post/2023-08/metaperceptron1.png" alt="MetaPerceptron"/>
</p>


---

[![GitHub release](https://img.shields.io/github/v/release/thieu1995/MetaPerceptron)](https://github.com/thieu1995/MetaPerceptron/releases)
[![Wheel](https://img.shields.io/pypi/wheel/metaperceptron.svg)](https://pypi.org/project/metaperceptron/)
[![PyPI version](https://badge.fury.io/py/metaperceptron.svg)](https://badge.fury.io/py/metaperceptron)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/metaperceptron.svg)
![PyPI - Downloads](https://img.shields.io/pypi/dm/metaperceptron.svg)
[![Downloads](https://static.pepy.tech/badge/metaperceptron)](https://pepy.tech/projects/metaperceptron)
[![CI and release](https://github.com/thieu1995/MetaPerceptron/actions/workflows/publish-package.yml/badge.svg)](https://github.com/thieu1995/MetaPerceptron/actions/workflows/publish-package.yml)
[![Documentation Status](https://app.readthedocs.org/projects/metaperceptron/badge/?version=latest)](https://metaperceptron.readthedocs.io/en/latest/)
[![Chat](https://img.shields.io/badge/Chat-on%20Telegram-blue)](https://t.me/+fRVCJGuGJg1mNDg1)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.10251021-blue)](https://doi.org/10.5281/zenodo.10251021)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/thieu1995/MetaPerceptron/blob/main/LICENSE)


`MetaPerceptron` (Metaheuristic-optimized Multi-Layer Perceptron) is a powerful and extensible Python library that 
brings the best of both worlds: metaheuristic optimization and deep learning via Multi-Layer Perceptron (MLP). 
Whether you're working with classic Gradient Descent techniques or state-of-the-art metaheuristic algorithms 
like GA, PSO, WOA, DE, etc., `MetaPerceptron` has you covered. With `MetaPerceptron`, you can perform searches, 
feature selection, and hyperparameter tuning using the features provided by the Scikit-Learn library.

## 🚀 Features at a Glance

- 🔧 **Estimators**: `MlpRegressor`, `MlpClassifier`, `MhaMlpRegressor`, `MhaMlpClassifier`
- 📊 **Utilities**: `MhaMlpTuner`, `MhaMlpComparator`
- 🧠 **Model Zoo**:
  - 200+ Metaheuristic-trained MLP Regressors
  - 200+ Metaheuristic-trained MLP Classifiers
  - Gradient-trained MLPs with Adam, SGD, L-BFGS and other PyTorch optimizers
- 📏 **67+ Performance Metrics** (47 for regression, 20 for classification)
- ⚙️ **Support**: GPU support (for GD-based models), Scikit-learn compatible API
- 📚 **Documentation**: https://metaperceptron.readthedocs.io
- 🐍 **Python**: 3.8+ (tested on 3.8–3.14)
- 📦 **Dependencies**: NumPy, SciPy, scikit-learn, PyTorch, Mealpy 3.1.0+, pandas, Permetrics


## 📖 Citation

If MetaPerceptron supports your work, please consider citing the following:

```bibtex
@article{van2025metaperceptron,
  title={MetaPerceptron: A Standardized Framework for Metaheuristic-Driven Multi-Layer Perceptron Optimization},
  author={Van Thieu, Nguyen and Mirjalili, Seyedali and Garg, Harish and Hoang, Nguyen Thanh},
  journal={Computer Standards \& Interfaces},
  pages={103977},
  year={2025},
  publisher={Elsevier},
  doi={10.1016/j.csi.2025.103977},
  url={https://doi.org/10.1016/j.csi.2025.103977}
}

@article{van2023mealpy,
  title={MEALPY: An open-source library for latest meta-heuristic algorithms in Python},
  author={Van Thieu, Nguyen and Mirjalili, Seyedali},
  journal={Journal of Systems Architecture},
  year={2023},
  publisher={Elsevier},
  doi={10.1016/j.sysarc.2023.102871}
}

@article{van2023groundwater,
  title={Groundwater level modeling using Augmented Artificial Ecosystem Optimization},
  author={Van Thieu, Nguyen and Barma, Surajit Deb and Van Lam, To and Kisi, Ozgur and Mahesha, Amai},
  journal={Journal of Hydrology},
  volume={617},
  pages={129034},
  year={2023},
  publisher={Elsevier},
  doi={10.1016/j.jhydrol.2022.129034}
}
```


## 🧪 Quick Start

Install the latest version using pip:

```bash
pip install metaperceptron
```

After that, check the version to ensure successful installation:

```python
import metaperceptron
print(metaperceptron.__version__)
```


### ✅ Import core components

Here is how you can import all provided classes from `MetaPerceptron`

```python
from metaperceptron import DataTransformer, Data
from metaperceptron import MhaMlpRegressor, MhaMlpClassifier, MlpRegressor, MlpClassifier
from metaperceptron import MhaMlpTuner, MhaMlpComparator
```

### 🔍 Example: Training an MLP Classifier with Genetic Algorithm

In this tutorial, we will use Genetic Algorithm to train Multi-Layer Perceptron network for classification task.
For more examples, see the [examples directory](https://github.com/thieu1995/MetaPerceptron/tree/main/examples).

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from metaperceptron import DataTransformer, MhaMlpClassifier

## Load the dataset
X, y = load_iris(return_X_y=True)

## Split train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

## Scale dataset with two methods: standard and minmax
dt = DataTransformer(scaling_methods=("standard", "minmax"))
X_train_scaled = dt.fit_transform(X_train)
X_test_scaled = dt.transform(X_test)

## Define Genetic Algorithm-trained Multi-Layer Perceptron
model = MhaMlpClassifier(hidden_layers=(50, 15), act_names="Tanh", 
                         dropout_rates=None, act_output=None, 
                         optim="BaseGA", optim_params={"epoch": 100, "pop_size": 20, "name": "GA"}, 
                         obj_name="F1S", seed=42, verbose=True)
## Train the model
model.fit(X=X_train_scaled, y=y_train)

## Test the model
y_pred = model.predict(X_test_scaled)
print(y_pred)

## Print the score
print(model.score(X_test_scaled, y_test))

## Calculate some metrics
print(model.evaluate(y_true=y_test, y_pred=y_pred, list_metrics=["AS", "PS", "RS", "F2S", "CKS", "FBS"]))
```

### Choose an MLP architecture

All architectures support classification and regression. Set `hidden_layers=(64, 32, 16)`
to configure three hidden layers or residual blocks.

| `architecture` | Training | Structure |
| --- | --- | --- |
| `"mlp"` (default) | Gradient or Mealpy | Fully connected feed-forward layers |
| `"residual"` | Gradient or Mealpy | Dense residual blocks with skip connections |
| `"tabm"` | Gradient | An ensemble with shared weights and member-specific adapters |
| `"tabm-mini"` | Gradient | An ensemble with one input adapter and fully shared hidden layers |

TabM and TabM-mini take numeric features and use `ensemble_size` to set the number of members.
[Architecture guide and examples](https://metaperceptron.readthedocs.io/en/latest/pages/quick_start.html#mlp-architectures)

### Reproducibility

Set `seed=42` for repeated training and pass the same `random_state` to any external data split.
`MhaMlpComparator` records the seed for each trial, and `MhaMlpTuner(seed=42)` also seeds randomized search.
A repeatable run uses the same data, device, software versions, and optimizer mode.

### Upgrading from 2.2

Both classifiers return one column per class from `predict_proba(X)`, in `classes_` order.
For binary tasks the output now has shape `(n_samples, 2)`. Use `model.predict_proba(X)[:, 1:2]`
to select the probability of `model.classes_[1]` and retain the previous column shape.
[Probability output guide](https://metaperceptron.readthedocs.io/en/latest/pages/quick_start.html#probability-output)

## 💬 Support

- 📦 [Source Code](https://github.com/thieu1995/MetaPerceptron)
- 📖 [Documentation](https://metaperceptron.readthedocs.io/)
- ⬇️ [PyPI Releases](https://pypi.org/project/metaperceptron/)
- ❗ [Report Issues](https://github.com/thieu1995/MetaPerceptron/issues)
- 📝 [Changelog](https://github.com/thieu1995/MetaPerceptron/blob/main/ChangeLog.md)
- 💬 [Chat Group](https://t.me/+fRVCJGuGJg1mNDg1)

---

Developed by: [Thieu](mailto:nguyenthieu2102@gmail.com?Subject=MetaPerceptron_QUESTIONS) @ 2025

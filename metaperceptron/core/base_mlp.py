#!/usr/bin/env python
# Created by "Thieu" at 14:17, 26/10/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from threading import RLock
from typing import TypeVar
import inspect
import numbers
import pickle
import pprint
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import train_test_split
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_consistent_length
from mealpy import get_optimizer_by_class, Optimizer, Problem, get_all_optimizers, FloatVar
from permetrics import RegressionMetric
from metaperceptron.core.architectures import BatchEnsembleLinear, EnsembleHead, MemberInputScaling, ResidualBlock
from metaperceptron.helpers.metric_util import (
    PROBABILITY_METRICS, classification_metric, get_all_classification_metrics, get_all_regression_metrics,
)
from metaperceptron.helpers import validator

# Create a TypeVar for the base class
EstimatorType = TypeVar('EstimatorType', bound='BaseMlp')
_TORCH_RNG_LOCK = RLock()
_CLASSIFICATION_TASKS = ("classification", "binary_classification")


def _normalize_seed(seed):
    if seed is None:
        return None
    if not isinstance(seed, numbers.Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1, or None.")
    return int(seed)


@contextmanager
def _torch_rng(seed, device=None):
    """Isolate initialization and stochastic training from the caller's PyTorch RNG."""
    with _TORCH_RNG_LOCK:
        if seed is None:
            yield
            return
        devices = [device] if device is not None and device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            yield


class EarlyStopper:
    """
    A utility class for implementing early stopping in training processes to prevent overfitting.

    Attributes:
        - patience (int): Number of consecutive epochs to tolerate no improvement before stopping.
        - epsilon (float): Minimum loss improvement threshold to reset the patience counter.
        - counter (int): Tracks the number of epochs without sufficient improvement.
        - min_loss (float): Keeps track of the minimum observed loss.
    """

    def __init__(self, patience=1, epsilon=0.01):
        """
        Initialize the EarlyStopper with specified patience and epsilon.

        Parameters:
            - patience (int): Maximum number of epochs without improvement before stopping.
            - epsilon (float): Minimum loss reduction to reset the patience counter.
        """
        if not isinstance(patience, numbers.Integral) or patience < 1:
            raise ValueError("n_patience must be a positive integer.")
        if not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be nonnegative and finite.")
        self.patience = patience
        self.epsilon = epsilon
        self.counter = 0
        self.min_loss = float('inf')

    def early_stop(self, loss):
        """
        Checks if training should be stopped based on the current loss.

        Parameters:
            - loss (float): The current loss value for the epoch.

        Returns:
            - bool: True if training should stop, False otherwise.
        """
        if loss < self.min_loss - self.epsilon:
            self.min_loss = loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


class CustomMLP(nn.Module):
    """
    A customizable multi-layer perceptron (MLP) model with flexible hidden layers, activations,
    and dropout rates, suitable for various tasks such as classification and regression.

    Attributes:
        - SUPPORTED_ACTIVATIONS (list of str): A list of supported activation function names.
        - network (nn.Sequential): The constructed MLP network with layers.

    Parameters:
        - size_input (int): Number of input features.
        - size_output (int): Number of output nodes.
        - hidden_layers (list of int, tuple of int, int): Number of nodes in each hidden layer.
        - act_names (list of str, tuple of str, str): Activation functions for each hidden layer.
        - dropout_rates (list of float, tuple of float, float): Dropout rates for each hidden layer.
        - task (str): Task type, "classification", "binary_classification", or "regression".
        - act_output (str or None): Activation function for the output layer; uses default if None.
        - seed (int or None): The random seed for reproducibility
        - architecture (str): Dense MLP (``"mlp"``) or residual MLP (``"residual"``).
    """

    SUPPORTED_ARCHITECTURES = ("mlp", "residual")

    SUPPORTED_ACTIVATIONS = [
        "ReLU", "RReLU", "Hardtanh", "ReLU6",
        "Sigmoid", "Hardsigmoid", "Tanh", "SiLU", "Mish", "Hardswish", "ELU",
        "CELU", "SELU", "GLU", "GELU", "Hardshrink", "LeakyReLU",
        "LogSigmoid", "Softplus", "Softshrink", "PReLU",
        "Softsign", "Tanhshrink", "Softmin", "Softmax", "LogSoftmax", "Identity", "none",
    ]

    def __init__(self, size_input, size_output, hidden_layers, act_names, dropout_rates,
                 task="classification", act_output=None, seed=None, architecture="mlp"):
        """
        Initialize a customizable multi-layer perceptron (MLP) model.
        """
        super(CustomMLP, self).__init__()

        if isinstance(hidden_layers, numbers.Integral):
            hidden_layers = [hidden_layers]
        if not isinstance(hidden_layers, (list, tuple, np.ndarray)):
            raise TypeError("hidden_layers must be an integer or a sequence of positive integers.")
        if any(not isinstance(width, numbers.Integral) or width <= 0 for width in hidden_layers):
            raise ValueError("Each hidden layer width must be a positive integer.")
        if architecture not in self.SUPPORTED_ARCHITECTURES:
            raise ValueError(f"Unknown architecture {architecture!r}. Choose from {self.SUPPORTED_ARCHITECTURES}.")
        if architecture == "residual" and len(hidden_layers) == 0:
            raise ValueError("A residual MLP needs at least one hidden layer.")

        if isinstance(act_names, str):
            act_names = [act_names] * len(hidden_layers)
        if not isinstance(act_names, (list, tuple, np.ndarray)) or len(act_names) != len(hidden_layers):
            raise ValueError("act_names must be an activation name or contain one name per hidden layer.")

        if dropout_rates is None:
            dropout_rates = 0
        if isinstance(dropout_rates, numbers.Real):
            if not 0 <= dropout_rates <= 1:
                raise ValueError("Each dropout rate must be between 0 and 1.")
            dropout_rates = [dropout_rates] * len(hidden_layers)
        if not isinstance(dropout_rates, (list, tuple, np.ndarray)) or len(dropout_rates) != len(hidden_layers):
            raise ValueError("dropout_rates must be a number or contain one rate per hidden layer.")
        if any(not isinstance(rate, numbers.Real) or not 0 <= rate <= 1 for rate in dropout_rates):
            raise ValueError("Each dropout rate must be between 0 and 1.")

        if act_output is None:
            act_output = {"classification": "Softmax", "binary_classification": "Sigmoid"}.get(task, "none")

        with _torch_rng(_normalize_seed(seed)):
            layers = []
            in_features = size_input
            if architecture == "residual":
                in_features = hidden_layers[0]
                layers.append(nn.Linear(size_input, in_features))
            for index, (out_features, act, dropout) in enumerate(zip(hidden_layers, act_names, dropout_rates)):
                activation = self._get_act(act)
                if architecture == "residual":
                    layers.append(ResidualBlock(in_features, out_features, activation, dropout))
                else:
                    width = 2 * out_features if isinstance(activation, nn.GLU) else out_features
                    layers.extend((self._hidden_linear(in_features, width, first=index == 0), activation))
                    if dropout > 0:
                        layers.append(nn.Dropout(dropout))
                in_features = out_features

            activation = self._get_act(act_output)
            width = 2 * size_output if isinstance(activation, nn.GLU) else size_output
            layers.extend((self._output_linear(in_features, width), activation))
            self.network = nn.Sequential(*layers)

    def _hidden_linear(self, in_features, out_features, first):
        return nn.Linear(in_features, out_features)

    def _output_linear(self, in_features, out_features):
        return nn.Linear(in_features, out_features)

    def _get_act(self, act_name):
        """
        Retrieve the activation function by name.

        Parameters:
            - act_name (str): Name of the activation function.

        Returns:
            - nn.Module: The activation function module.
        """
        if act_name not in self.SUPPORTED_ACTIVATIONS:
            raise ValueError(f"Unknown activation {act_name!r}. Choose from {self.SUPPORTED_ACTIVATIONS}.")
        if act_name in ("Softmax", "LogSoftmax", "Softmin"):
            return getattr(nn, act_name)(dim=-1)
        if act_name == "none":
            return nn.Identity()
        return getattr(nn, act_name)()

    def forward(self, x):
        """
        Forward pass through the MLP model.

        Parameters:
            - x (torch.Tensor): The input tensor.

        Returns:
            - torch.Tensor: The output of the MLP model.
        """
        return self.network(x)

    def class_probabilities(self, output, binary):
        """Convert network scores to probabilities in class order."""
        activation = self.network[-1]
        if binary:
            positive = output if isinstance(activation, nn.Sigmoid) else output.sigmoid()
            return torch.cat((1 - positive, positive), dim=-1)
        if isinstance(activation, nn.Softmax):
            return output
        if isinstance(activation, nn.LogSoftmax):
            return output.exp()
        return output.softmax(dim=-1)

    def set_weights(self, solution):
        """
        Set network weights based on a given solution vector.

        Parameters:
            - solution (np.ndarray): A flat array of weights to set in the model.
        """
        solution = np.asarray(solution)
        if solution.shape != (self.get_weights_size(),):
            raise ValueError(f"Expected a flat solution with {self.get_weights_size()} weights.")
        with torch.no_grad():
            idx = 0
            for param in self.network.parameters():
                if not param.requires_grad:
                    continue
                param_size = param.numel()
                # Ensure dtype and device consistency
                param.copy_(torch.tensor(solution[idx:idx + param_size], dtype=param.dtype, device=param.device).view(param.shape))
                idx += param_size

    def get_weights(self):
        """
        Retrieve network weights as a flattened array.

        Returns:
            - np.ndarray: Flattened array of the model's weights.
        """
        return np.concatenate([param.detach().cpu().numpy().ravel() for param in self.network.parameters()
                               if param.requires_grad])

    def get_weights_size(self):
        """
        Calculate the total number of trainable parameters in the model.

        Returns:
            - int: Total number of parameters.
        """
        return sum(param.numel() for param in self.parameters() if param.requires_grad)


class TabM(CustomMLP):
    """TabM backbone with shared weights and independent prediction heads.

    The forward pass returns scores with shape (n_samples, ensemble_size, n_outputs).
    """

    def __init__(self, size_input, size_output, hidden_layers, act_names, dropout_rates,
                 task="classification", act_output=None, seed=None, ensemble_size=32):
        if not isinstance(ensemble_size, numbers.Integral) or ensemble_size < 1:
            raise ValueError("ensemble_size must be a positive integer.")
        if isinstance(hidden_layers, (list, tuple, np.ndarray)) and len(hidden_layers) == 0:
            raise ValueError("TabM needs at least one hidden layer.")
        self.ensemble_size = int(ensemble_size)
        super().__init__(size_input, size_output, hidden_layers, act_names, dropout_rates, task, act_output, seed)

    def _hidden_linear(self, in_features, out_features, first):
        return BatchEnsembleLinear(in_features, out_features, self.ensemble_size, first)

    def _output_linear(self, in_features, out_features):
        return EnsembleHead(in_features, out_features, self.ensemble_size)

    def forward(self, X):
        return self.network(X.unsqueeze(1))


class TabMMini(TabM):
    """TabM variant with an input scaling adapter and fully shared hidden layers."""

    def _hidden_linear(self, in_features, out_features, first):
        linear = nn.Linear(in_features, out_features)
        if first:
            return nn.Sequential(MemberInputScaling(in_features, self.ensemble_size), linear)
        return linear


# Custom Sklearn-compatible MLP using PyTorch
class BaseMlp(BaseEstimator):
    """
    A custom MLP model compatible with sklearn, implemented using PyTorch. This class supports
    Multi-Layer Perceptron for both classification and regression tasks, with customizable
    hidden layers, activation functions, and dropout rates.

    Parameters
    ----------
    hidden_layers : list of int, tuple of int, int
        Specifies the number of nodes in each hidden layer.

    act_names : list of str, tuple of str, str
        List of activation function names, one for each hidden layer.

    dropout_rates : list of float, tuple of float, float
        Dropout rates for each hidden layer (0 indicates no dropout).

    task : str, optional
        Task type, either "classification" or "regression". Default is "classification".

    act_output : str or None, optional
        Activation function for the output layer, default depends on the task type.

    seed: int or None, optional
        The seed value for the random number generator.

    Attributes
    ----------
    SUPPORTED_CLS_METRICS : dict
        Supported metrics for classification evaluation.
    SUPPORTED_REG_METRICS : dict
        Supported metrics for regression evaluation.
    """

    SUPPORTED_CLS_METRICS = get_all_classification_metrics()
    SUPPORTED_REG_METRICS = get_all_regression_metrics()
    SUPPORTED_ARCHITECTURES = CustomMLP.SUPPORTED_ARCHITECTURES

    def __init__(self, hidden_layers, act_names, dropout_rates, task="classification", act_output=None, seed=None,
                 architecture="mlp"):
        self.hidden_layers = hidden_layers
        self.act_names = act_names
        self.dropout_rates = dropout_rates
        self.task = task
        self.act_output = act_output
        self.seed = seed
        self.architecture = architecture
        self.network = None
        self.loss_train = None

    def __setstate__(self, state):
        state.setdefault("architecture", "mlp")
        super().__setstate__(state)

    def __repr__(self, **kwargs):
        """Pretty-print parameters like scikit-learn's Estimator."""
        param_order = list(inspect.signature(self.__init__).parameters.keys())
        param_dict = {k: getattr(self, k) for k in param_order}

        param_str = ", ".join(f"{k}={repr(v)}" for k, v in param_dict.items())
        if len(param_str) <= 80:
            return f"{self.__class__.__name__}({param_str})"
        else:
            formatted_params = ",\n  ".join(f"{k}={pprint.pformat(v)}" for k, v in param_dict.items())
            return f"{self.__class__.__name__}(\n  {formatted_params}\n)"

    @staticmethod
    def _check_method(method=None, list_supported_methods=None):
        """
        Validates if the given method is supported.

        Parameters
        ----------
        method : str
            The method to be checked.
        list_supported_methods : list of str
            A list of supported method names.

        Returns
        -------
        bool
            True if the method is supported; otherwise, raises ValueError.
        """
        if type(method) is str:
            return validator.check_str("method", method, list_supported_methods)
        else:
            raise ValueError(f"method should be a string and belong to {list_supported_methods}")

    def set_seed(self, seed):
        """
        Set the random seed for the model to ensure reproducibility.

        Parameters:
            seed (int, None): The seed value to use for random number generators within the model.

        Notes:
            - This method stores the seed value in the `self.seed` attribute.
            - Setting a seed helps achieve reproducible results, especially in
              training neural networks where randomness affects initialization and
              other stochastic operations.
        """
        self.seed = seed

    def _training_features(self, X, y):
        X = check_array(X, dtype=np.float32)
        check_consistent_length(X, y)
        self.size_input = self.n_features_in_ = X.shape[1]
        return X

    @staticmethod
    def _labels(y):
        y = np.asarray(y)
        if y.ndim == 2:
            if y.shape[1] == 1:
                y = y[:, 0]
            elif np.all((y == 0) | (y == 1)) and np.all(y.sum(axis=1) == 1):
                y = y.argmax(axis=1)
            else:
                raise ValueError("Classification targets must contain one class per sample.")
        if y.ndim != 1:
            raise ValueError("Classification targets must contain one class per sample.")
        return y

    def _classification_data(self, X, y):
        y = self._labels(y)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if classes.size < 2:
            raise ValueError("Classification requires at least two classes.")
        X = self._training_features(X, y)
        self.classes_ = classes
        self.task = "binary_classification" if classes.size == 2 else "classification"
        self.size_output = 1 if classes.size == 2 else classes.size
        return X, y

    def _regression_data(self, X, y):
        y = check_array(y, ensure_2d=False, dtype=float)
        X = self._training_features(X, y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        self.size_output = 1 if y.ndim == 1 else y.shape[1]
        self.task = "regression" if y.ndim == 1 else "multi_regression"
        return X, y

    def __sklearn_is_fitted__(self):
        return self.network is not None and self.loss_train is not None

    def _predict_output(self, X):
        if not self.__sklearn_is_fitted__():
            raise NotFittedError("Call fit before making predictions.")
        X = check_array(X, dtype=np.float32)
        if X.shape[1] != self.size_input:
            raise ValueError(f"X has {X.shape[1]} features, but {self.__class__.__name__} expects {self.size_input}.")
        X = torch.as_tensor(X, device=next(self.network.parameters()).device)
        self.network.eval()
        with torch.no_grad():
            return self.network(X)

    def _predict_probabilities(self, X):
        return self._class_probabilities(self._predict_output(X)).cpu().numpy()

    def _class_probabilities(self, output):
        probabilities = self.network.class_probabilities(output, self.task == "binary_classification")
        return probabilities.mean(dim=1) if probabilities.ndim == 3 else probabilities

    def fit(self, X, y):
        """
        Train the MLP model on the given dataset.

        Parameters
        ----------
        X : array-like or torch.Tensor
            Training features.
        y : array-like or torch.Tensor
            Target values.
        """
        pass

    def predict(self, X):
        """
        Generate predictions for input data using the trained model.

        Parameters
        ----------
        X : array-like or torch.Tensor
            Input features for prediction.

        Returns
        -------
        array-like or torch.Tensor
            Model predictions for each input sample.
        """
        pass

    def score(self, X, y):
        """
        Evaluate the model on the given dataset.

        Parameters
        ----------
        X : array-like or torch.Tensor
            Evaluation features.
        y : array-like or torch.Tensor
            True values.

        Returns
        -------
        float
            The accuracy or evaluation score.
        """
        pass

    def _evaluate_reg(self, y_true, y_pred, list_metrics=("MSE", "MAE")):
        """
        Evaluate regression performance metrics.

        Parameters
        ----------
        y_true : array-like
            True target values.
        y_pred : array-like
            Predicted values.
        list_metrics : tuple of str, list of str
            List of metrics for evaluation (e.g., "MSE" and "MAE").

        Returns
        -------
        dict
            Dictionary of calculated metric values.
        """
        rm = RegressionMetric(y_true=y_true, y_pred=y_pred)
        return rm.get_metrics_by_list_names(list_metrics)

    def _evaluate_cls(self, y_true, y_pred, list_metrics=("AS", "RS")):
        """
        Evaluate classification performance metrics.

        Parameters
        ----------
        y_true : array-like
            True target values.
        y_pred : array-like
            Predicted labels.
        list_metrics : tuple of str, list of str
            List of metrics for evaluation (e.g., "AS" and "RS").

        Returns
        -------
        dict
            Dictionary of calculated metric values.
        """
        y_true = self._labels(y_true)
        return {name: classification_metric(name, y_true, y_pred) for name in list_metrics}

    def evaluate(self, y_true, y_pred, list_metrics=None):
        """
        Evaluate the model using specified metrics.

        Parameters
        ----------
        y_true : array-like
            True target values.
        y_pred : array-like
            Model's predicted values.
        list_metrics : list of str, optional
            Names of metrics for evaluation (e.g., "MSE", "MAE").

        Returns
        -------
        dict
            Evaluation metrics and their values.
        """
        pass

    def save_training_loss(self, save_path="history", filename="loss.csv"):
        """
        Save training loss history to a CSV file.

        Parameters
        ----------
        save_path : str, optional
            Path to save the file (default: "history").
        filename : str, optional
            Filename for saving loss history (default: "loss.csv").
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if self.loss_train is None:
            print(f"{self.__class__.__name__} model doesn't have training loss!")
        else:
            data = {"epoch": list(range(1, len(self.loss_train) + 1)), "loss": self.loss_train}
            pd.DataFrame(data).to_csv(f"{save_path}/{filename}", index=False)

    def save_evaluation_metrics(self, y_true, y_pred, list_metrics=("RMSE", "MAE"), save_path="history",
                                filename="metrics.csv"):
        """
        Save evaluation metrics to a CSV file.

        Parameters
        ----------
        y_true : array-like
            Ground truth values.
        y_pred : array-like
            Model predictions.
        list_metrics : list of str, optional
            Metrics for evaluation (default: ("RMSE", "MAE")).
        save_path : str, optional
            Path to save the file (default: "history").
        filename : str, optional
            Filename for saving metrics (default: "metrics.csv").
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        results = self.evaluate(y_true, y_pred, list_metrics)
        df = pd.DataFrame.from_dict(results, orient='index').T
        df.to_csv(f"{save_path}/{filename}", index=False)

    def save_y_predicted(self, X, y_true, save_path="history", filename="y_predicted.csv"):
        """
        Save true and predicted values to a CSV file.

        Parameters
        ----------
        X : array-like or torch.Tensor
            Input features.
        y_true : array-like
            True values.
        save_path : str, optional
            Path to save the file (default: "history").
        filename : str, optional
            Filename for saving predicted values (default: "y_predicted.csv").
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        y_pred = self.predict(X)
        check_consistent_length(y_true, y_pred)
        true = np.asarray(y_true).reshape(len(y_pred), -1)
        pred = np.asarray(y_pred).reshape(len(y_pred), -1)
        if true.shape != pred.shape:
            raise ValueError("y_true must have the same number of outputs as the predictions.")
        if pred.shape[1] == 1:
            data = {"y_true": true[:, 0], "y_pred": pred[:, 0]}
        else:
            data = {f"{name}_{index + 1}": values[:, index]
                    for name, values in (("y_true", true), ("y_pred", pred))
                    for index in range(values.shape[1])}
        pd.DataFrame(data).to_csv(Path(save_path) / filename, index=False)

    def save_model(self, save_path="history", filename="model.pkl"):
        """
        Save the trained model to a pickle file.

        Parameters
        ----------
        save_path : str, optional
            Path to save the model (default: "history").
        filename : str, optional
            Filename for saving model, with ".pkl" extension (default: "model.pkl").
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if filename[-4:] != ".pkl":
            filename += ".pkl"
        with (Path(save_path) / filename).open("wb") as file:
            pickle.dump(self, file)

    @staticmethod
    def load_model(load_path="history", filename="model.pkl") -> EstimatorType:
        """
        Load a model from a pickle file.

        Parameters
        ----------
        load_path : str, optional
            Path to load the model from (default: "history").
        filename : str, optional
            Filename of the saved model (default: "model.pkl").

        Returns
        -------
        BaseMlp
            The loaded model.
        """
        if filename[-4:] != ".pkl":
            filename += ".pkl"
        with (Path(load_path) / filename).open("rb") as file:
            return pickle.load(file)


class BaseStandardMlp(BaseMlp):
    """
    A custom standard MLP (Multi-Layer Perceptron) class that extends the BaseMlp class with
    additional features such as early stopping, validation, and various supported optimizers.

    Attributes
    ----------
    SUPPORTED_OPTIMIZERS : list
        A list of optimizer names supported by the class.


    Parameters
    ----------
    hidden_layers : tuple, list, int
        Number of neurons in each hidden layer.

    act_names : tuple, list, str
        Activation function(s) for each hidden layer.

    dropout_rates : tuple, list, float
        Dropout rate to prevent overfitting.

    act_output : str
        Activation function for the output layer.

    epochs : int
        Number of training epochs.

    batch_size : int
        Size of each training batch.

    optim : str
        Name of the optimizer to use from SUPPORTED_OPTIMIZERS.

    optim_params : dict, optional
        Additional parameters for the optimizer.

    early_stopping : bool
        Flag to enable early stopping.

    n_patience : int
        Number of epochs to wait before stopping if no improvement.

    epsilon : float
        Minimum change to qualify as improvement.

    valid_rate : float
        Proportion of data to use for validation.

    seed : int
        Random seed for reproducibility.

    verbose : bool
        If True, outputs training progress.

    device : str
        Device to run the model on (e.g., "cpu" or "gpu").
    """

    _ENSEMBLES = {"tabm": TabM, "tabm-mini": TabMMini}
    SUPPORTED_ARCHITECTURES = (*BaseMlp.SUPPORTED_ARCHITECTURES, *_ENSEMBLES)
    SUPPORTED_OPTIMIZERS = [name for name in (
        "Adafactor", "Adadelta", "Adagrad", "Adam",
        "Adamax", "AdamW", "ASGD", "LBFGS", "NAdam",
        "RAdam", "RMSprop", "Rprop", "SGD",
    ) if hasattr(torch.optim, name)]

    def __init__(self, hidden_layers=(100,), act_names="ReLU", dropout_rates=0.2, act_output=None,
                 epochs=1000, batch_size=16, optim="Adam", optim_params=None,
                 early_stopping=True, n_patience=10, epsilon=0.001, valid_rate=0.1,
                 seed=42, verbose=True, device=None, architecture="mlp", ensemble_size=32):
        """
        Initialize the MLP with user-defined architecture, training parameters, and optimization settings.
        """
        super().__init__(hidden_layers, act_names, dropout_rates, "classification", act_output, seed, architecture)
        self.epochs = epochs
        self.batch_size = batch_size
        self.optim = optim
        self.optim_params = optim_params
        self.early_stopping = early_stopping
        self.n_patience = n_patience
        self.epsilon = epsilon
        self.valid_rate = valid_rate
        self.verbose = verbose
        self.device = device
        self.ensemble_size = ensemble_size

        # Internal attributes for model, optimizer, and early stopping
        self.size_input = None
        self.size_output = None
        self.network = None
        self.optimizer = None
        self.criterion = None
        self.patience_count = None
        self.valid_mode = False
        self.early_stopper = None

    def __setstate__(self, state):
        state.setdefault("ensemble_size", 32)
        super().__setstate__(state)

    def _training_device(self):
        device = torch.device("cuda" if self.device == "gpu" else self.device or "cpu")
        if device.type not in ("cpu", "cuda"):
            raise ValueError("device must be a CPU or CUDA device.")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use device='cpu'.")
        return device

    def build_model(self):
        """
        Build and initialize the MLP model, optimizer, and criterion based on user specifications.

        This function sets up the model structure, optimizer type and parameters,
        and loss criterion depending on the task type (classification or regression).
        """
        self.early_stopper = EarlyStopper(self.n_patience, self.epsilon) if self.early_stopping else None
        if self.optim not in self.SUPPORTED_OPTIMIZERS:
            raise ValueError(f"Unsupported optimizer {self.optim!r}. Choose from {self.SUPPORTED_OPTIMIZERS}.")
        act_output = self.act_output

        if self.task == "classification":
            self.criterion = nn.CrossEntropyLoss()
            if act_output in (None, "Softmax", "LogSoftmax"):
                act_output = "none"
        elif self.task == "binary_classification":
            self.criterion = nn.BCEWithLogitsLoss()
            if act_output in (None, "Sigmoid"):
                act_output = "none"
        else:
            self.criterion = nn.MSELoss()
        network_args = (self.size_input, self.size_output, self.hidden_layers, self.act_names,
                        self.dropout_rates, self.task, act_output, self.seed)
        if self.architecture in self._ENSEMBLES:
            network = self._ENSEMBLES[self.architecture](*network_args, ensemble_size=self.ensemble_size)
        else:
            network = CustomMLP(*network_args, architecture=self.architecture)
        self.network = network.to(self._training_device())
        self.optimizer = getattr(torch.optim, self.optim)(self.network.parameters(), **(self.optim_params or {}))

    def _process_data(self, X, y, **kwargs):
        """Create a seeded training loader and optional validation tensors."""
        seed = _normalize_seed(self.seed)
        self.valid_mode = self.valid_rate is not None
        device = self._training_device()
        target_dtype = torch.long if self.task == "classification" else torch.float32

        def as_tensors(features, targets):
            targets = torch.as_tensor(targets, dtype=target_dtype, device=device)
            if target_dtype == torch.float32 and targets.ndim == 1:
                targets = targets.unsqueeze(1)
            return torch.as_tensor(features, dtype=torch.float32, device=device), targets

        X_valid_tensor, y_valid_tensor = None, None
        if self.valid_mode:
            if not 0 < self.valid_rate < 1:
                raise ValueError("valid_rate must be between 0 and 1, or None.")
            stratify = y if self.task in _CLASSIFICATION_TASKS else None
            X, X_valid, y, y_valid = train_test_split(X, y, test_size=self.valid_rate, random_state=seed, stratify=stratify)
            X_valid_tensor, y_valid_tensor = as_tensors(X_valid, y_valid)

        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        loader = DataLoader(TensorDataset(*as_tensors(X, y)), batch_size=self.batch_size, shuffle=True, generator=generator)
        return loader, X_valid_tensor, y_valid_tensor

    def _train(self, X, y, **kwargs):
        if not isinstance(self.epochs, numbers.Integral) or self.epochs < 1:
            raise ValueError("epochs must be a positive integer.")
        data = self._process_data(X, y, **kwargs)
        self.build_model()
        with _torch_rng(_normalize_seed(self.seed), self._training_device()):
            self._fit(data, **kwargs)

    def _batch_loss(self, X, y):
        output = self.network(X)
        if output.ndim == 3:
            target_shape = (len(y), output.shape[1], *y.shape[1:])
            y = y.unsqueeze(1).expand(target_shape).flatten(0, 1)
            output = output.flatten(0, 1)
        return self.criterion(output, y)

    def _validation_loss(self, X, y):
        output = self.network(X)
        if output.ndim != 3:
            return self.criterion(output, y)
        if self.task in _CLASSIFICATION_TASKS:
            probabilities = self._class_probabilities(output)
            log_probabilities = probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log()
            return nn.functional.nll_loss(log_probabilities, y.reshape(-1).long())
        return self.criterion(output.mean(dim=1), y)

    def _fit(self, data, **kwargs):
        """
        Train the MLP model on the provided data.

        Parameters
        ----------
        data : tuple
            A tuple containing (train_loader, X_valid_tensor, y_valid_tensor) for training and validation.
        **kwargs : additional keyword arguments
            Additional parameters for training, if needed.
        """
        train_loader, X_valid_tensor, y_valid_tensor = data
        best_loss = float("inf")
        best_state = None
        self.loss_train = []
        for epoch in range(self.epochs):
            self.network.train()
            total_loss = 0.0
            for batch_X, batch_y in train_loader:
                def closure():
                    self.optimizer.zero_grad()
                    loss = self._batch_loss(batch_X, batch_y)
                    loss.backward()
                    return loss

                loss = self.optimizer.step(closure)
                total_loss += loss.item() * len(batch_y)

            avg_loss = total_loss / len(train_loader.dataset)
            self.loss_train.append(avg_loss)

            monitored_loss = avg_loss
            message = f"Epoch: {epoch + 1}, Train Loss: {avg_loss:.4f}"
            if self.valid_mode:
                self.network.eval()
                with torch.no_grad():
                    monitored_loss = self._validation_loss(X_valid_tensor, y_valid_tensor).item()
                message += f", Validation Loss: {monitored_loss:.4f}"
            if self.verbose:
                print(message)
            if self.early_stopper is not None:
                if monitored_loss < best_loss:
                    best_loss = monitored_loss
                    best_state = deepcopy(self.network.state_dict())
                if not self.early_stopper.early_stop(monitored_loss):
                    continue
                if self.verbose:
                    print(f"Early stopping at epoch {epoch + 1}")
                break

        if best_state is not None:
            self.network.load_state_dict(best_state)
        self.network.eval()


class BaseMhaMlp(BaseMlp):
    """
    Base class for Metaheuristic-based MLP models that inherit from BaseMlp.

    Attributes
    ----------
    SUPPORTED_OPTIMIZERS : list
        List of supported optimizer names.
    SUPPORTED_CLS_OBJECTIVES : dict
        Supported objectives for classification tasks.
    SUPPORTED_REG_OBJECTIVES : dict
        Supported objectives for regression tasks.
    SUPPORTED_CLS_METRICS : dict
        Supported metrics for classification evaluation.
    SUPPORTED_REG_METRICS : dict
        Supported metrics for regression evaluation.

    Parameters
    ----------
    hidden_layers : tuple, list, int
        The number of neurons in each hidden layer.

    act_names : tuple, list, str
        The name of the activation function to be used.

    dropout_rates : tuple, list, float
        The dropout rate for regularization.

    act_output : any, optional
        Activation function for output layer (default is None).

    optim : str
        Name of the optimization algorithm to be used.

    optim_params : dict, optional
        Parameters for the optimizer (default is None).

    obj_name : str
        Objective name for the model evaluation (default is None).

    seed : int
        Random seed for reproducibility (default is 42).

    verbose : bool
        Whether to print verbose output during training (default is True).

    lb : int, float, tuple, list, np.ndarray, optional
        Lower bounds for weights and biases in network.

    ub : int, float, tuple, list, np.ndarray, optional
        Upper bounds for weights and biases in network.

    mode : str, optional
        Mode for optimization (default is 'single').

    n_workers : int, optional
        Number of workers for parallel processing (default is None).

    termination : any, optional
        Termination criteria for optimization (default is None).

    Methods
    -------
    __init__(hidden_layers, act_names, dropout_rates, act_output, optim, optim_params, obj_name, seed, verbose, lb, ub, mode, n_workers, termination):
        Initializes the model parameters and configuration.

    _set_optimizer(optim, optim_params):
        Sets the optimizer based on the provided name or instance.

    build_model():
        Builds the model architecture and sets the optimizer and loss function.

    _set_lb_ub(lb, ub, n_dims):
        Validates and sets the lower and upper bounds for optimization.

    objective_function(solution):
        Evaluates the fitness function for the given solution.

    _fit(X, y):
        Fits the model to the provided data using the optimizer.
    """

    SUPPORTED_OPTIMIZERS = list(get_all_optimizers(verbose=False).keys())
    SUPPORTED_CLS_OBJECTIVES = get_all_classification_metrics()
    SUPPORTED_REG_OBJECTIVES = get_all_regression_metrics()

    def __init__(self, hidden_layers=(100,), act_names="ELU", dropout_rates=0.2, act_output=None,
                 optim="BaseGA", optim_params=None, obj_name=None, seed=42, verbose=True,
                 lb=None, ub=None, mode='single', n_workers=None, termination=None, architecture="mlp"):
        """
        Initializes the BaseMhaMlp class.
        """
        super().__init__(hidden_layers, act_names, dropout_rates, "classification", act_output, seed, architecture)
        self.optim = optim
        self.optim_params = optim_params
        self.verbose = verbose
        self.lb = lb
        self.ub = ub
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination

        # Initialize model parameters
        self.size_input = None
        self.size_output = None
        self.network = None
        self.optimizer = None
        self.obj_name = obj_name
        self.metric_class = None

    def set_optim_and_paras(self, optim=None, optim_params=None):
        """
        Sets the `optim` and `optim_params` parameters for this class.

        Parameters
        ----------
        optim : str
            The optimizer name to be set.
        optim_params : dict
            Parameters to configure the optimizer.
        """
        self.optim = optim
        self.optim_params = optim_params

    def _set_optimizer(self, optim=None, optim_params=None):
        """
        Validates the real optimizer based on the provided `optim` and `optim_pras`.

        Parameters
        ----------
        optim : str or Optimizer
            The optimizer name or instance to be set.
        optim_params : dict, optional
            Parameters to configure the optimizer.

        Returns
        -------
        Optimizer
            An instance of the selected optimizer.

        Raises
        ------
        TypeError
            If the provided optimizer is neither a string nor an instance of Optimizer.
        """
        if isinstance(optim, str):
            if optim not in self.SUPPORTED_OPTIMIZERS:
                raise ValueError(f"Unknown Mealpy optimizer {optim!r}.")
            opt_class = get_optimizer_by_class(optim)
            if isinstance(optim_params, dict):
                return opt_class(**optim_params)
            if optim_params is None:
                return opt_class(epoch=300, pop_size=30)
        if isinstance(optim, Optimizer):
            optimizer = deepcopy(optim)
            parameters = dict(optim_params or {})
            if "name" in parameters:
                optimizer.name = parameters.pop("name")
            if parameters:
                optimizer.set_parameters(parameters)
            return optimizer
        raise TypeError("optim must be a Mealpy optimizer name or instance, with optional optim_params as a dictionary.")

    def get_name(self):
        """
        Generate a descriptive name for the MLP model based on the optimizer.

        Returns:
            str: A string representing the name of the model, including details
            about the optimizer used. If `self.optim` is a string, the name
            will be formatted as "<self.optim_params>-MLP". Otherwise, it will
            return "<self.optimizer.name>-MLP", assuming `self.optimizer` is an
            object with a `name` attribute.

        Notes:
            - This method relies on the presence of `self.optim`, `self.optim_params`,
              and `self.optimizer.name` attributes within the model instance.
            - It is intended to provide a consistent naming scheme for model instances
              based on the optimizer configuration.
        """
        optimizer = self.optimizer or self.optim
        return f"{getattr(optimizer, 'name', optimizer)}-MLP-{self.optim_params}"

    def build_model(self):
        """
        Builds the model architecture and sets the optimizer and loss function based on the task.

        Raises
        ------
        ValueError
            If the task is not recognized.
        """
        self.network = CustomMLP(self.size_input, self.size_output, self.hidden_layers, self.act_names,
                                 self.dropout_rates, self.task, self.act_output, self.seed,
                                 architecture=self.architecture).eval()

        self.optimizer = self._set_optimizer(self.optim, self.optim_params)

    def _set_lb_ub(self, lb=None, ub=None, n_dims=None):
        """
        Validates and sets the lower and upper bounds for optimization.

        Parameters
        ----------
        lb : list, tuple, np.ndarray, int, or float, optional
            The lower bounds for weights and biases in network.
        ub : list, tuple, np.ndarray, int, or float, optional
            The upper bounds for weights and biases in network.
        n_dims : int
            The number of dimensions.

        Returns
        -------
        tuple
            A tuple containing validated lower and upper bounds.

        Raises
        ------
        ValueError
            If the bounds are not valid.
        """
        def expand(bound, default):
            bound = np.asarray(default if bound is None else bound, dtype=float).ravel()
            if bound.size == 1:
                return np.full(n_dims, bound[0])
            if bound.size != n_dims:
                raise ValueError(f"lb and ub must each contain one value or {n_dims} values.")
            return bound

        lb, ub = expand(lb, -1.0), expand(ub, 1.0)
        if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub)) and np.all(lb <= ub)):
            raise ValueError("Bounds must be finite and each lb must be less than or equal to ub.")
        return lb, ub

    def objective_function(self, solution=None):
        """
        Evaluates the fitness function for classification metrics based on the provided solution.

        Parameters
        ----------
        solution : np.ndarray, default=None
            The proposed solution to evaluate.

        Returns
        -------
        result : float
            The fitness value, representing the loss for the current solution.
        """
        X_train, y_train = self.data
        # Every thread must evaluate its own weights. Process workers already receive a copy.
        network = deepcopy(self.network) if self.mode == "thread" else self.network
        network.set_weights(solution)
        with torch.no_grad():
            output = network(X_train)
            if self.task in _CLASSIFICATION_TASKS:
                probabilities = network.class_probabilities(output, self.task == "binary_classification")
                if self.obj_name in PROBABILITY_METRICS:
                    return classification_metric(self.obj_name, y_train, probabilities.cpu().numpy())
                return classification_metric(self.obj_name, y_train, probabilities.argmax(dim=-1).cpu().numpy())
        loss = self.metric_class(y_train, output.cpu().numpy()).get_metric_by_name(self.obj_name)[self.obj_name]
        return np.mean(loss)

    def _fit(self, X, y):
        """
        Fits the model to the provided data using the specified optimizer.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
        y : array-like, shape (n_samples,)
            Target values.

        Returns
        -------
        self : MhaMlpClassifier
            Returns the instance of the fitted model.
        """
        n_dims = self.network.get_weights_size()
        lb, ub = self._set_lb_ub(self.lb, self.ub, n_dims)
        self.data = (X, y)

        log_to = "console" if self.verbose else "None"
        objectives = self.SUPPORTED_CLS_OBJECTIVES if self.task in _CLASSIFICATION_TASKS else self.SUPPORTED_REG_OBJECTIVES
        if self.obj_name not in objectives:
            raise ValueError(f"Unsupported objective {self.obj_name!r} for {self.task}. Choose from {list(objectives)}.")
        seed = _normalize_seed(self.seed)
        problem = Problem(obj_func=self.objective_function, bounds=FloatVar(lb=lb, ub=ub),
                          minmax=objectives[self.obj_name], log_to=log_to, seed=seed)
        # Mealpy infers the objective shape lazily. Do this before workers share the problem.
        _ = problem.n_objs
        self.optimizer.solve(problem, mode=self.mode, n_workers=self.n_workers, termination=deepcopy(self.termination), seed=seed)
        self.network.set_weights(self.optimizer.g_best.solution)
        self.loss_train = np.array(self.optimizer.history.list_global_best_fit)
        return self

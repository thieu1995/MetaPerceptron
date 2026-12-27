#!/usr/bin/env python
# Created by "Thieu" at 09:52, 17/08/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from sklearn.metrics import accuracy_score, r2_score
from sklearn.base import ClassifierMixin, RegressorMixin
from metaperceptron.core.base_mlp import BaseStandardMlp


class MlpClassifier(ClassifierMixin, BaseStandardMlp):
    """
    Multi-layer Perceptron (MLP) Classifier that inherits from BaseStandardMlp and ClassifierMixin.

    Parameters
    ----------
    hidden_layers : tuple, default=(100,)
        Defines the number of hidden layers and the units per layer in the network.

    act_names : str or list of str, default="ReLU"
        Activation function(s) for each layer. Can be a single activation name for all layers or a list of names.

    dropout_rates : float or list of float, default=0.2
        Dropout rates for each hidden layer to prevent overfitting. If a single float, the same rate is applied to all layers.

    act_output : str, default=None
        Activation function for the output layer.

    epochs : int, default=1000
        Number of training epochs.

    batch_size : int, default=16
        Batch size used in training.

    optim : str, default="Adam"
        Optimizer to use, selected from the supported optimizers.

    optim_params : dict, default=None
        Parameters for the optimizer, such as learning rate, beta values, etc.

    early_stopping : bool, default=True
        If True, training will stop early if validation loss does not improve.

    n_patience : int, default=10
        Number of epochs to wait for an improvement in validation loss before stopping.

    epsilon : float, default=0.001
        Minimum improvement in validation loss to continue training.

    valid_rate : float, default=0.1
        Fraction of data to use for validation.

    seed : int, default=42
        Seed for random number generation.

    verbose : bool, default=True
        If True, prints training progress and validation loss during training.

    device : str, default=None
        Device to use for training (e.g., "cpu" or "gpu"). If None, uses the default device.

    architecture : str, default="mlp"
        Use "residual" for skip connections or "tabm" and "tabm-mini" for shared-weight ensembles.

    ensemble_size : int, default=32
        Number of members for TabM architectures.
    """

    def __init__(self, hidden_layers=(100,), act_names="ReLU", dropout_rates=0.2, act_output=None,
                 epochs=1000, batch_size=16, optim="Adam", optim_params=None,
                 early_stopping=True, n_patience=10, epsilon=0.001, valid_rate=0.1,
                 seed=42, verbose=True, device=None, architecture="mlp", ensemble_size=32):
        # Call superclass initializer with the specified parameters.
        super().__init__(hidden_layers, act_names, dropout_rates, act_output,
                         epochs, batch_size, optim, optim_params,
                         early_stopping, n_patience, epsilon, valid_rate,
                         seed, verbose, device, architecture, ensemble_size)
        self.classes_ = None

    def fit(self, X, y, **kwargs):
        """
        Trains the MLP model on the provided data.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.

        y : array-like, shape (n_samples,)
            Target values.

        Returns
        -------
        self : object
            Fitted classifier.
        """
        X, y = self._classification_data(X, y)
        self._train(X, y, **kwargs)
        return self

    def predict(self, X):
        """
        Predicts the class labels for the given input data.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Input data.

        Returns
        -------
        numpy.ndarray
            Predicted class labels for each sample.
        """
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def score(self, X, y):
        """
        Computes the accuracy score for the classifier.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Input data.

        y : array-like, shape (n_samples,)
            True class labels.

        Returns
        -------
        float
            Accuracy score of the classifier.
        """
        y_pred = self.predict(X)
        return accuracy_score(self._labels(y), y_pred)

    def predict_proba(self, X):
        """Return a probability column for each label in ``classes_``."""
        return self._predict_probabilities(X)

    def evaluate(self, y_true, y_pred, list_metrics=("AS", "RS")):
        """
        Returns performance metrics for the model on the provided test data.

        Parameters
        ----------
        y_true : array-like of shape (n_samples,)
            True class labels.

        y_pred : array-like of shape (n_samples,)
            Predicted class labels.

        list_metrics : list, default=("AS", "RS")
            List of performance metrics to calculate. Refer to Permetrics (https://github.com/thieu1995/permetrics) library for available metrics.

        Returns
        -------
        dict
            Dictionary with results for the specified metrics.
        """
        return self._evaluate_cls(y_true=y_true, y_pred=y_pred, list_metrics=list_metrics)


class MlpRegressor(RegressorMixin, BaseStandardMlp):
    """
    Multi-Layer Perceptron (MLP) Regressor for predicting continuous values.

    Parameters
    ----------
    hidden_layers : tuple, optional
        A tuple indicating the number of neurons in each hidden layer (default is (100,)).
    act_names : str or list of str, optional
        Activation function(s) for hidden layers (default is "ELU").
    dropout_rates : float or list of float, optional
        Dropout rate(s) for regularization (default is 0.2).
    act_output : str, optional
        Activation function for the output layer (default is None).
    epochs : int, optional
        Number of epochs for training (default is 1000).
    batch_size : int, optional
        Size of the mini-batch during training (default is 16).
    optim : str, optional
        Optimization algorithm (default is "Adam").
    optim_params : dict, optional
        Additional parameters for the optimizer (default is None).
    early_stopping : bool, optional
        Flag to enable early stopping during training (default is True).
    n_patience : int, optional
        Number of epochs to wait for improvement before stopping (default is 10).
    epsilon : float, optional
        Tolerance for improvement (default is 0.001).
    valid_rate : float, optional
        Proportion of data to use for validation (default is 0.1).
    seed : int, optional
        Random seed for reproducibility (default is 42).
    verbose : bool, optional
        Flag to enable verbose output during training (default is True).
    device : str, optional
        Device to use for training (default is None, which uses the default device).
    architecture : str, default="mlp"
        Use "residual" for skip connections or "tabm" and "tabm-mini" for shared-weight ensembles.
    ensemble_size : int, default=32
        Number of members for TabM architectures.
    """

    def __init__(self, hidden_layers=(100,), act_names="ELU", dropout_rates=0.2, act_output=None,
                 epochs=1000, batch_size=16, optim="Adam", optim_params=None,
                 early_stopping=True, n_patience=10, epsilon=0.001, valid_rate=0.1,
                 seed=42, verbose=True, device=None, architecture="mlp", ensemble_size=32):
        super().__init__(hidden_layers, act_names, dropout_rates, act_output,
                         epochs, batch_size, optim, optim_params,
                         early_stopping, n_patience, epsilon, valid_rate,
                         seed, verbose, device, architecture, ensemble_size)

        self.task = "regression"

    def fit(self, X, y, **kwargs):
        """
        Fits the MLP model to the provided training data.

        Parameters
        ----------
        X : array-like
            Input features for training.
        y : array-like
            Target values for training.

        Returns
        -------
        self : MlpRegressor
            Returns the instance of the fitted model.
        """
        X, y = self._regression_data(X, y)
        self._train(X, y, **kwargs)
        return self

    def predict(self, X):
        """
        Predicts the target values for the given input features.

        Parameters
        ----------
        X : array-like
            Input features for prediction.

        Returns
        -------
        numpy.ndarray
            Predicted values for the input features.
        """
        output = self._predict_output(X)
        if output.ndim == 3:
            output = output.mean(dim=1)
        return output.cpu().numpy()

    def score(self, X, y):
        """
        Computes the R2 score of the predictions.

        Parameters
        ----------
        X : array-like
            Input features for scoring.
        y : array-like
            True target values for the input features.

        Returns
        -------
        float
            R2 score indicating the model's performance.
        """
        y_pred = self.predict(X)  # Obtain predictions
        return r2_score(y, y_pred)  # Calculate and return R^2 score

    def evaluate(self, y_true, y_pred, list_metrics=("MSE", "MAE")):
        """
        Returns a list of performance metrics for the predictions.

        Parameters
        ----------
        y_true : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True values for the input features.
        y_pred : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Predicted values for the input features.
        list_metrics : list, default=("MSE", "MAE")
            List of metrics to evaluate (can be from Permetrics library: https://github.com/thieu1995/permetrics).

        Returns
        -------
        results : dict
            A dictionary containing the results of the specified metrics.
        """
        return self._evaluate_reg(y_true, y_pred, list_metrics)  # Call the evaluation method

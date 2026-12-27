#!/usr/bin/env python
# Created by "Thieu" at 18:32, 16/08/2024 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from metaperceptron.core.base_mlp import _normalize_seed
from metaperceptron.helpers.metric_util import get_metric_sklearn
from metaperceptron.core.metaheuristic_mlp import MhaMlpRegressor, MhaMlpClassifier


class MhaMlpTuner:
    """
    Automated hyperparameter tuner for MhaMlp models.

    Performs hyperparameter tuning for MhaMlp models using either GridSearchCV or RandomizedSearchCV.
    Provides an interface for fitting and predicting using the best found model.

    Attributes:
        model_class (class): The MhaMlp model class (MhaMlpRegressor or MhaMlpClassifier).
        param_grid (dict): The parameter grid for hyperparameter tuning.
        search_method (str): The optimization method ('gridsearch' or 'randomsearch').
        kwargs (dict): Additional keyword arguments for the search method.
        searcher (GridSearchCV or RandomizedSearchCV): The searcher
        best_estimator_ (sklearn.base.BaseEstimator): The best estimator found during tuning.
        best_params_ (dict): The best hyperparameters found during tuning.

    Methods:
        fit(X, y): Fits the tuner to the data and tunes hyperparameters.
        predict(X): Predicts using the best estimator.
    """

    def __init__(self, task="classification", param_dict=None, search_method="gridsearch", scoring=None, cv=3, seed=None, **kwargs):
        """
        Initializes the tuner

        Args:
            task (str): The task to be tuned (e.g., classification or regression).
            param_dict (dict): The parameter grid or distributions for hyperparameter tuning.
            search_method (str): The method for tuning (e.g., 'gridsearch', 'randomsearch').
            seed (int, optional): Seed for randomized search and the candidate estimators.
            **kwargs: Additional arguments for tuning methods like n_iter, random_state, etc.
        """
        self.task = task
        if task not in ("classification", "regression"):
            raise ValueError(f"Invalid task type: {task}. Supported tasks are 'classification' and 'regression'.")
        self.model_class = MhaMlpClassifier if task == "classification" else MhaMlpRegressor
        self.param_dict = param_dict
        self.search_method = search_method.lower()
        self.scoring = scoring
        self.cv = cv
        self.seed = seed
        self.kwargs = kwargs
        self.searcher = None
        self.best_estimator_ = None
        self.best_params_ = None

    def _get_search_object(self):
        """
        Returns an instance of GridSearchCV or RandomizedSearchCV based on the chosen search method.

        Raises:
            ValueError: If an unsupported search method is specified or if a parameter grid is missing for RandomizedSearchCV.
        """
        if not self.param_dict:
            raise ValueError("Searching hyper-parameter requires a param_dict as a dictionary.")
        if not self.scoring:
            raise ValueError("Searching hyper-parameter requires a scoring method.")
        scoring = self.scoring
        if isinstance(scoring, str):
            scoring = get_metric_sklearn(task=self.task, metric_names=[scoring])[scoring]
        seed = _normalize_seed(getattr(self, "seed", None))
        estimator = self.model_class() if seed is None else self.model_class(seed=seed)
        if self.search_method == "gridsearch":
            return GridSearchCV(estimator=estimator, param_grid=self.param_dict, scoring=scoring, cv=self.cv, **self.kwargs)
        if self.search_method == "randomsearch":
            kwargs = dict(self.kwargs)
            kwargs.setdefault("random_state", seed)
            return RandomizedSearchCV(estimator=estimator, param_distributions=self.param_dict, scoring=scoring, cv=self.cv, **kwargs)
        raise ValueError(f"Unsupported searching method: {self.search_method}")

    def fit(self, X, y):
        """
        Fits the tuner to the data and tunes the hyperparameters.

        Args:
            X (array-like): Training features.
            y (array-like): Training target values.

        Returns:
            self: Fitted tuner object.
        """
        searcher = self._get_search_object()
        searcher.fit(X, y)
        self.searcher = searcher
        self.best_estimator_ = getattr(searcher, "best_estimator_", None)
        self.best_params_ = getattr(searcher, "best_params_", None)
        return self

    def predict(self, X):
        """
        Predicts using the best estimator found during tuning.

        Args:
            X (array-like): Data to predict.

        Returns:
            array-like: Predicted values.
        """
        if self.best_estimator_ is None:
            raise NotFittedError("This MhaMlpTuner instance is not fitted yet. Call 'fit' before using this estimator.")

        return self.best_estimator_.predict(X)

#!/usr/bin/env python
# Created by "Thieu" at 10:42, 17/08/2024 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from numbers import Integral
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, cross_validate
from metaperceptron.core.base_mlp import _normalize_seed
from metaperceptron.core.metaheuristic_mlp import MhaMlpRegressor, MhaMlpClassifier
from metaperceptron.helpers.metric_util import PROBABILITY_METRICS, get_metric_sklearn


class MhaMlpComparator:
    """
    Automated compare different MhaMlp models based on provided optimizer configurations.

    This class facilitates the comparison of multiple MhaMlp models with varying optimizer
    configurations. It provides methods for cross-validation and train-test split evaluation.

    Args:
        optim_dict (dict, optional): A dictionary of optimizer names and parameters.
        task (str, optional): The task type (classification or regression). Defaults to 'classification'.
        hidden_layers (int, list, tuple, optional): The number of nodes in each hidden layer. Defaults is (10, ).
        act_names (str, optional): The activation function name. Defaults to 'ELU'.
        obj_name (str, optional): The objective function name. Defaults to F1S or MSE for the selected task.
        verbose (bool, optional): Whether to print verbose output. Defaults to False.
        seed (int, optional): Random seed for reproducibility. Defaults to None.
        architecture (str, optional): MLP architecture shared by all compared models.
    """

    def __init__(self, optim_dict=None, task="classification", hidden_layers=(10, ), act_names="ELU",
                 dropout_rates=None, act_output=None, obj_name=None, verbose=False, seed=None,
                 lb=None, ub=None, mode='single', n_workers=None, termination=None, architecture="mlp"):
        self.optim_dict = self._set_optimizer_dict(optim_dict)
        self.hidden_layers = hidden_layers
        self.act_names = act_names
        self.dropout_rates = dropout_rates
        self.act_output = act_output
        if task not in ("classification", "regression"):
            raise ValueError(f"Unknown task {task!r}. Choose 'classification' or 'regression'.")
        self.obj_name = obj_name if obj_name is not None else ("F1S" if task == "classification" else "MSE")
        self.verbose = verbose
        self.lb = lb
        self.ub = ub
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination
        self.seed = seed
        self.architecture = architecture
        self.task = task
        model_class = MhaMlpClassifier if task == "classification" else MhaMlpRegressor
        self.models = [
            model_class(hidden_layers=hidden_layers, act_names=act_names, dropout_rates=dropout_rates,
                        act_output=act_output, obj_name=self.obj_name, verbose=verbose, seed=seed,
                        lb=lb, ub=ub, mode=mode, n_workers=n_workers, termination=termination, architecture=architecture)
            for _ in self.optim_dict
        ]
        self.best_estimator_ = None
        self.best_params_ = None
        self.result_cross_val_scores_ = None
        self.result_train_test_ = None

    def _set_optimizer_dict(self, opt_dict):
        """Validates the optimizer dictionary."""
        if type(opt_dict) is not dict:
            raise TypeError(f"Support optim_dict hyper-parameter as dict only: {type(opt_dict)}")
        return opt_dict

    def _filter_metric_results(self, results, metric_names=None, return_train_score=False):
        """Filters and formats metric results."""
        list_metrics = []
        for metric in metric_names:
            list_metrics.append(f"test_{metric}")
            if return_train_score:
                list_metrics.append(f"train_{metric}")
        final_results = {}
        for metric in list_metrics:
            final_results[f"mean_{metric}"] = np.mean(results[metric])
            final_results[f"std_{metric}"] = np.std(results[metric])
        return final_results

    def _rename_metrics(self, results: dict, suffix="train"):
        """Renames metric keys with a specified suffix."""
        res = {}
        for metric_name, metric_value in results.items():
            res[f"{metric_name}_{suffix}"] = metric_value
        return res

    def _results_to_csv(self, to_csv=False, results=None, saved_file_path="history/results.csv"):
        """Saves results to a CSV file."""
        df = pd.DataFrame(results)
        if to_csv:
            path = Path(saved_file_path)
            if path.suffix.lower() != ".csv":
                path = path.with_name(path.name + ".csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False)
        return df

    def _trial_seeds(self, n_trials):
        if not isinstance(n_trials, Integral) or not 1 <= n_trials <= 2**32:
            raise ValueError("n_trials must be a positive integer no greater than 2**32.")
        rng = np.random.default_rng(_normalize_seed(getattr(self, "seed", None)))
        return [int(seed) for seed in rng.choice(2**32, size=n_trials, replace=False)]

    def compare_cross_validate(self, X, y, metrics=None, cv=5, return_train_score=True, n_trials=10,
                               to_csv=True, saved_file_path="history/results_cross_validate.csv", **kwargs):
        """Performs cross-validation for model comparison.

        Compares different MhaMlp models using cross-validation.

        Args:
            X (array-like): The feature matrix.
            y (array-like): The target vector.
            metrics (list, optional): A list of metric names. Defaults to None.
            cv (int, optional): The number of cross-validation folds. Defaults to 5.
            return_train_score (bool, optional): Whether to return train scores. Defaults to True.
            n_trials (int, optional): The number of trials. Defaults to 10.
            to_csv (bool, optional): Whether to save results to a CSV file. Defaults to True.
            saved_file_path (str, optional): The path to save the CSV file. Defaults to 'history/results_cross_validate.csv'.
            **kwargs: Additional keyword arguments for cross_validate.

        Returns:
            pandas.DataFrame: The comparison results.
        """
        list_seeds = self._trial_seeds(n_trials)
        scoring = get_metric_sklearn(task=self.task, metric_names=metrics)
        results = []
        for idx, (opt_name, opt_paras) in enumerate(self.optim_dict.items()):
            self.models[idx].set_optim_and_paras(opt_name, opt_paras)
            for trial, seed in enumerate(list_seeds):
                self.models[idx].set_seed(seed)
                res = cross_validate(self.models[idx], X, y, scoring=scoring, cv=cv, return_train_score=return_train_score, **kwargs)
                final_res = self._filter_metric_results(res, list(scoring.keys()), return_train_score)
                temp = {"model_name": f"{opt_name}-{opt_paras}", "trial": trial, "seed": seed, **final_res}
                results.append(temp)
        return self._results_to_csv(to_csv, results=results, saved_file_path=saved_file_path)

    def compare_cross_val_score(self, X, y, metric=None, cv=5, n_trials=10, to_csv=True,
                                saved_file_path="history/results_cross_val_score.csv", **kwargs):
        """Performs cross-validation with a single metric.

        Compares different MhaMlp models using cross-validation with a single metric.

        Args:
            X (array-like): The feature matrix.
            y (array-like): The target vector.
            metric (str, optional): The metric to evaluate. Defaults to None.
            cv (int, optional): The number of cross-validation folds. Defaults to 5.
            n_trials (int, optional): The number of trials. Defaults to 10.
            to_csv (bool, optional): Whether to save results to a CSV file. Defaults to True.
            saved_file_path (str, optional): The path to save the CSV file. Defaults to 'history/results_cross_val_score.csv'.
            **kwargs: Additional keyword arguments for cross_val_score.

        Returns:
            pandas.DataFrame: The comparison results.
        """
        list_seeds = self._trial_seeds(n_trials)
        if metric is None:
            metric = "AS" if self.task == "classification" else "R2"
        scoring = get_metric_sklearn(task=self.task, metric_names=[metric])[metric]
        results = []
        for idx, (opt_name, opt_paras) in enumerate(self.optim_dict.items()):
            self.models[idx].set_optim_and_paras(opt_name, opt_paras)
            for trial, seed in enumerate(list_seeds):
                self.models[idx].set_seed(seed)
                res = cross_val_score(self.models[idx], X, y, scoring=scoring, cv=cv, **kwargs)
                final_res = {"model_name": f"{opt_name}-{opt_paras}", "trial": trial, "seed": seed,
                             f"mean_{metric}": np.mean(res), f"std_{metric}": np.std(res)}
                results.append(final_res)
        return self._results_to_csv(to_csv, results=results, saved_file_path=saved_file_path)

    def compare_train_test(self, X_train, y_train, X_test, y_test, metrics=None, n_trials=10,
                           to_csv=True, saved_file_path="history/results_train_test.csv"):
        """Compares models using train-test split.

        Compares different MhaMlp models using train-test split evaluation.

        Args:
            X_train (array-like): The training feature matrix.
            y_train (array-like): The training target vector.
            X_test (array-like): The testing feature matrix.
            y_test (array-like): The testing target vector.
            metrics (list, optional): A list of metric names. Defaults to None.
            n_trials (int, optional): The number of trials. Defaults to 10.
            to_csv (bool, optional): Whether to save results to a CSV file. Defaults to True.
            saved_file_path (str, optional): The path to save the CSV file. Defaults to 'history/results_train_test.csv'.

        Returns:
            pandas.DataFrame: The comparison results.
        """
        list_seeds = self._trial_seeds(n_trials)
        if metrics is None:
            metrics = ("AS", "RS") if self.task == "classification" else ("MSE", "MAE")
        if isinstance(metrics, str):
            metrics = (metrics,)
        for idx, (opt_name, opt_paras) in enumerate(self.optim_dict.items()):
            self.models[idx].set_optim_and_paras(opt_name, opt_paras)
        results = []
        for model in self.models:
            for trial, seed in enumerate(list_seeds):
                model.set_seed(seed)
                model.fit(X_train, y_train)
                model_name = model.get_name()
                res1 = self._evaluate_split(model, X_train, y_train, metrics)
                res2 = self._evaluate_split(model, X_test, y_test, metrics)
                res1 = self._rename_metrics(res1, suffix="train")
                res2 = self._rename_metrics(res2, suffix="test")
                if self.verbose:
                    temp = {**res1, **res2}
                    print(f"{model_name} model is trained and evaluated with score: {temp}")
                results.append({"model": model_name, "trial": trial, "seed": seed, **res1, **res2})
        return self._results_to_csv(to_csv, results=results, saved_file_path=saved_file_path)

    def _evaluate_split(self, model, X, y, metrics):
        probabilities = [name for name in metrics if self.task == "classification" and name.upper() in PROBABILITY_METRICS]
        labels = [name for name in metrics if name not in probabilities]
        result = model.evaluate(y, model.predict(X), labels) if labels else {}
        if probabilities:
            result.update(model.evaluate(y, model.predict_proba(X), probabilities))
        return result

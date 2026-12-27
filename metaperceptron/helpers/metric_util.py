#!/usr/bin/env python
# Created by "Thieu" at 06:52, 10/08/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from functools import partial
import numpy as np
from sklearn.metrics import get_scorer, make_scorer
from permetrics.regression import RegressionMetric
from permetrics.classification import ClassificationMetric


PROBABILITY_METRICS = {"TKAS", "APS", "ECE", "MCE", "ROC-AUC", "ROC", "AUC", "GINI", "CEL", "HGL", "KLDL", "BSL"}
_LABEL_AVERAGES = {"PS", "NPV", "RS", "SS", "F1S", "F2S", "FBS", "MCC", "CKS", "JSI", "JSS", "GMS", "LS"}


def classification_metric(name, y_true, y_pred):
    """Evaluate one classification metric using the appropriate class averaging."""
    metric = name.upper()
    evaluator = ClassificationMetric(y_true, y_pred)
    if metric == "ROC-AUC":
        metric = "ROC"
    parameters = {}
    if metric in _LABEL_AVERAGES:
        labels = np.unique(y_true)
        if labels.size == 2:
            parameters["pos_label"] = labels[-1]
        else:
            parameters["average"] = "weighted"
    return evaluator.get_metric_by_name(metric, parameters)[metric]


def get_metrics(problem, y_true, y_pred, metrics=None, testcase="test"):
    """
    Calculates metrics for regression or classification tasks.

    This function takes the true labels (y_true), predicted labels (y_pred), problem type
    (regression or classification), a dictionary or list of metrics to calculate, and an
    optional test case name. It returns a dictionary containing the calculated metrics with
    descriptive names.

    Args:
        problem (str): The type of problem, either "regression" or "classification".
        y_true (array-like): The true labels.
        y_pred (array-like): The predicted labels.
        metrics (dict or list, optional): A dictionary or list of metrics to calculate. Defaults to None.
        testcase (str, optional): An optional test case name to prepend to the metric names. Defaults to "test".

    Returns:
        dict: A dictionary containing the calculated metrics with descriptive names.

    Raises:
        ValueError: If the `metrics` parameter is not a list or dictionary.
    """
    if not isinstance(metrics, (dict, tuple, list)):
        raise ValueError("metrics parameter should be a list, tuple or dict")
    if problem == "regression":
        evaluator = RegressionMetric(y_true, y_pred)
        paras = [{}, ] * len(metrics)   # Create empty parameter lists for metrics
    else:
        evaluator = ClassificationMetric(y_true, y_pred)
        paras = [{"average": "weighted"}, ] * len(metrics)  # Set default parameters for classification metrics
    if type(metrics) is dict:
        result = evaluator.get_metrics_by_dict(metrics)     # Calculate metrics using a dictionary
    else:
        result = evaluator.get_metrics_by_list_names(metrics, paras)    # Calculate metrics using a list of names and parameters
    final_result = {}
    for key, value in result.items():
        if testcase is None or testcase == "":
            final_result[f"{key}"] = value              # Add metric name without test case prefix if not provided
        else:
            final_result[f"{key}_{testcase}"] = value   # Add metric name with test case prefix
    return final_result


def get_all_regression_metrics():
    """
    Gets a dictionary of all supported regression metrics.

    This function returns a dictionary where keys are metric names and values are their optimization types ("min" or "max").

    Returns:
        dict: A dictionary containing all supported regression metrics.
    """
    UNUSED_METRICS = ("RE", "RB", "AE", "SE", "SLE")        # List of unused metrics
    dict_results = {}
    for key, value in RegressionMetric.SUPPORT.items():
        if (key not in UNUSED_METRICS) and (value["type"] in ("min", "max")):
            dict_results[key] = value["type"]
    return dict_results


def get_all_classification_metrics():
    """
    Gets a dictionary of all supported classification metrics.

    This function returns a dictionary where keys are metric names and values are their optimization types ("min" or "max").

    Returns:
        dict: A dictionary containing all supported classification metrics.
    """
    dict_results = {}
    for key, value in ClassificationMetric.SUPPORT.items():
        if value["type"] in ("min", "max"):
            dict_results[key] = value["type"]   # Add supported metrics and their optimization types
    return dict_results


def _score_classification(estimator, X, y, metric, sign):
    y_pred = estimator.predict_proba(X) if metric in PROBABILITY_METRICS else estimator.predict(X)
    return sign * classification_metric(metric, y, y_pred)


def _score_regression(y_true, y_pred, metric):
    return np.mean(RegressionMetric(y_true, y_pred).get_metric_by_name(metric)[metric])


def get_metric_sklearn(task="classification", metric_names=None):
    """Build scikit-learn scorers from Permetrics names or scikit-learn scoring strings."""
    classification = task == "classification"
    supported = get_all_classification_metrics() if classification else get_all_regression_metrics()
    if metric_names is None:
        metric_names = ("AS",) if classification else ("R2",)
    if isinstance(metric_names, str):
        metric_names = (metric_names,)
    scorers = {}
    for name in metric_names:
        metric = name.upper()
        if metric not in supported:
            scorers[name] = get_scorer(name)
        elif classification:
            sign = -1 if supported[metric] == "min" else 1
            scorers[name] = partial(_score_classification, metric=metric, sign=sign)
        else:
            scorers[name] = make_scorer(_score_regression, metric=metric, greater_is_better=supported[metric] == "max")
    return scorers

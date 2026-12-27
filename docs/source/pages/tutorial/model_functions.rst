Function in model object
========================

After you define model, here are several functions you can call in model object.

.. code-block:: python

    from metaperceptron import MhaMlpRegressor, Data
    from sklearn.datasets import load_diabetes

    X, y = load_diabetes(return_X_y=True)
    data = Data(X, y)
    data.split_train_test(random_state=42)

    model = MhaMlpRegressor(hidden_layers=(8,), optim_params={"epoch": 10, "pop_size": 10},
                            lb=-200, ub=200, seed=42, verbose=False)

    ## Train the model
    model.fit(data.X_train, data.y_train)

    ## Predicting a new result
    y_pred = model.predict(data.X_test)

    ## Calculate metrics using score or scores functions.
    print(model.score(data.X_test, data.y_test))

    ## Calculate metrics using evaluate function
    print(model.evaluate(data.y_test, y_pred, list_metrics=("MAPE", "NNSE", "KGE", "MASE", "R2", "R", "R2S")))

    ## Save performance metrics to csv file
    model.save_evaluation_metrics(data.y_test, y_pred, list_metrics=("RMSE", "MAE"), save_path="history", filename="metrics.csv")

    ## Save training loss to csv file
    model.save_training_loss(save_path="history", filename="loss.csv")

    ## Save predicted label
    model.save_y_predicted(X=data.X_test, y_true=data.y_test, save_path="history", filename="y_predicted.csv")

    ## Save model
    model.save_model(save_path="history", filename="traditional_mlp.pkl")

    ## Load model
    trained_model = MhaMlpRegressor.load_model(load_path="history", filename="traditional_mlp.pkl")

.. _probability-output:

Classifier probability output
-----------------------------

Starting in 2.3, ``MlpClassifier`` and ``MhaMlpClassifier`` return an array with
shape ``(n_samples, n_classes)`` from ``predict_proba(X)``. Column ``i`` gives
the probability of label ``model.classes_[i]``. For two classes, the output
has two columns and each row sums to one.

Use the second column if your code expects the probability of ``classes_[1]``.
The slice retains the ``(n_samples, 1)`` shape used in version 2.2.

.. code-block:: python

    import numpy as np
    from metaperceptron import MlpClassifier

    X = [[-2.0], [-1.0], [1.0], [2.0]]
    y = ["cold", "cold", "warm", "warm"]
    model = MlpClassifier(epochs=5, valid_rate=None, seed=42, verbose=False).fit(X, y)

    probabilities = model.predict_proba(X)
    assert model.classes_.tolist() == ["cold", "warm"]
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    warm_probability = probabilities[:, 1:2]
    predicted_labels = model.predict(X)

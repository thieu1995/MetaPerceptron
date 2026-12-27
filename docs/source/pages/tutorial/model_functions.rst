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

Both classifiers return one probability column per label in ``classes_`` order.
For binary classification, use ``model.predict_proba(X)[:, 1:2]`` to select the
positive-class column with the same shape as in version 2.2.

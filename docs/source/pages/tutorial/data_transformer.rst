DataTransformer class
=====================

We provide many scaler classes that you can select and make a combination of transforming your data via DataTransformer class. For example:

* You want to scale data by `Loge` and then `Sqrt` and then `MinMax`.

.. code-block:: python

    from metaperceptron import DataTransformer
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    X, y = load_iris(return_X_y=True)
    X = X + 1  # log(X) must be nonnegative for the square-root step.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    dt = DataTransformer(scaling_methods=("loge", "sqrt", "minmax"))
    X_train_scaled = dt.fit_transform(X_train)
    X_test_scaled = dt.transform(X_test)


* I want to scale data by `YeoJohnson` and then `Standard`.

.. code-block:: python

    from metaperceptron import DataTransformer
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    dt = DataTransformer(scaling_methods=("yeo-johnson", "standard"))
    X_train_scaled = dt.fit_transform(X_train)
    X_test_scaled = dt.transform(X_test)

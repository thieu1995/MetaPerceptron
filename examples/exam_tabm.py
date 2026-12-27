from sklearn.compose import TransformedTargetRegressor
from sklearn.datasets import load_diabetes, load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metaperceptron import MlpClassifier, MlpRegressor


def main():
    architectures = ("tabm", "tabm-mini")
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, stratify=y)
    for architecture in architectures:
        classifier = make_pipeline(
            StandardScaler(),
            MlpClassifier(architecture=architecture, ensemble_size=8, hidden_layers=(32, 16), epochs=25, seed=42, verbose=False),
        )
        classifier.fit(X_train, y_train)
        print(f"{architecture} classification accuracy: {classifier.score(X_test, y_test):.3f}")

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    for architecture in architectures:
        regressor = TransformedTargetRegressor(
            regressor=make_pipeline(
                StandardScaler(),
                MlpRegressor(architecture=architecture, ensemble_size=8, hidden_layers=(32, 16), epochs=25, seed=42, verbose=False),
            ),
            transformer=StandardScaler(),
        )
        regressor.fit(X_train, y_train)
        print(f"{architecture} regression R²: {regressor.score(X_test, y_test):.3f}")


if __name__ == "__main__":
    main()

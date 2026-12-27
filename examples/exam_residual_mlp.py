from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metaperceptron import MhaMlpClassifier, MlpClassifier


def main():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, stratify=y)

    gradient = MlpClassifier(architecture="residual", hidden_layers=(32, 32, 16), epochs=30, seed=42, verbose=False)
    mealpy = MhaMlpClassifier(architecture="residual", hidden_layers=(8, 4), optim="OriginalPSO",
                              optim_params={"epoch": 15, "pop_size": 12}, seed=42, verbose=False)
    for estimator in (gradient, mealpy):
        pipeline = make_pipeline(StandardScaler(), estimator)
        pipeline.fit(X_train, y_train)
        print(f"{estimator.__class__.__name__} accuracy: {pipeline.score(X_test, y_test):.3f}")


if __name__ == "__main__":
    main()

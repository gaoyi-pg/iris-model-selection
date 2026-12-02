"""Compare three Iris classifiers and evaluate the selected pipeline on a fixed holdout."""

import argparse
import json
from pathlib import Path

import joblib
import sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 22


def search(training_x, training_y):
    pipeline = Pipeline([("scale", StandardScaler()), ("model", KNeighborsClassifier())])
    grid = [
        {"model": [KNeighborsClassifier()], "model__n_neighbors": [1, 3, 5, 7, 9]},
        {"model": [LogisticRegression(max_iter=1000)], "model__C": [0.1, 1.0, 10.0]},
        {"model": [SVC(kernel="rbf")], "model__C": [0.1, 1.0, 10.0], "model__gamma": ["scale", 0.1, 1.0]},
    ]
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    experiment = GridSearchCV(
        pipeline,
        grid,
        cv=folds,
        scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
        refit="macro_f1",
        n_jobs=1,
    )
    return experiment.fit(training_x, training_y)


def best_by_family(experiment):
    results = {}
    table = experiment.cv_results_
    for i, config in enumerate(table["params"]):
        family = type(config["model"]).__name__
        metric = float(table["mean_test_macro_f1"][i])
        if family in results and metric <= results[family]["mean_cv_macro_f1"]:
            continue
        results[family] = {
            "params": {key.removeprefix("model__"): value for key, value in config.items() if key != "model"},
            "mean_cv_macro_f1": metric,
            "std_cv_macro_f1": float(table["std_test_macro_f1"][i]),
            "mean_cv_accuracy": float(table["mean_test_accuracy"][i]),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    data = load_iris()
    idx = list(range(len(data.target)))
    training, holdout = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=data.target)
    experiment = search(data.data[training], data.target[training])

    # Select the model and all hyperparameters before evaluating the holdout labels.
    best = experiment.best_estimator_
    path = args.output / "pipeline.joblib"
    joblib.dump(best, path)
    selected = joblib.load(path)
    prediction = selected.predict(data.data[holdout])
    actual = data.target[holdout]
    assert (prediction == best.predict(data.data[holdout])).all()
    results = {
        "seed": SEED,
        "sklearn": sklearn.__version__,
        "training_size": len(training),
        "holdout_size": len(holdout),
        "class_names": data.target_names.tolist(),
        "features": data.feature_names,
        "cv_splits": experiment.n_splits_,
        "parameter_configs": len(experiment.cv_results_["params"]),
        "best_by_family": best_by_family(experiment),
        "selected_family": type(selected.named_steps["model"]).__name__,
        "holdout": {
            "correct": int((prediction == actual).sum()),
            "total": len(actual),
            "accuracy": accuracy_score(actual, prediction),
            "macro_f1": f1_score(actual, prediction, average="macro"),
            "confusion_matrix": confusion_matrix(actual, prediction, labels=[0, 1, 2]).tolist(),
            "errors": [
                {"row": row, "actual": str(data.target_names[y]), "prediction": str(data.target_names[guess])}
                for row, y, guess in zip(holdout, actual, prediction, strict=True) if y != guess
            ],
        },
    }
    with (args.output / "metrics.json").open("x", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Run the original five-fold KNN exercise on the same 120/30 stratified split."""

from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    x, y = load_iris(return_X_y=True)
    train_x, test_x, train_y, test_y = train_test_split(
        x, y, test_size=0.2, random_state=22, stratify=y
    )
    estimator = make_pipeline(StandardScaler(), KNeighborsClassifier())
    search = GridSearchCV(estimator, {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9]},
                          scoring="accuracy", cv=5)
    search.fit(train_x, train_y)
    correct = int((search.predict(test_x) == test_y).sum())
    print(f"k={search.best_params_['kneighborsclassifier__n_neighbors']}, "
          f"mean CV accuracy={search.best_score_:.4f}, holdout={correct}/{len(test_y)}")


if __name__ == "__main__":
    main()

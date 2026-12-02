# Iris model selection

A scikit-learn study of how model selection changes when a five-fold KNN exercise is extended to three classifier families and repeated stratified validation. The full experiment runs on CPU using the dataset bundled with scikit-learn.

## Run

Use Python 3.11 or 3.12 in an activated virtual environment.

```sh
python -m pip install -r requirements.txt
python baseline.py
python compare_iris.py --output runs/comparison-01
```

The first command replays the original KNN grid. The second creates a fresh directory containing `metrics.json` and a locally trained `pipeline.joblib`. It reloads that pipeline and verifies that its predictions match before reporting the holdout score.

## Results

| Model family | Best parameters | Mean CV macro F1 | Mean CV accuracy |
| --- | --- | ---: | ---: |
| K-nearest neighbors | k = 9 | 0.9610 | 96.11% |
| Logistic regression | C = 10 | 0.9748 | 97.50% |
| RBF support-vector classifier | C = 10, gamma = 0.1 | 0.9607 | 96.11% |

The repeated-CV selection chose logistic regression. On the 30-example holdout it classified **28/30 correctly (93.33%, macro F1 0.9333)**. It confused one versicolor with virginica and one virginica with versicolor. The earlier KNN exercise selected k = 7 and classified 29/30 correctly on the same holdout. Each holdout example represents 3.33 percentage points, so neither run establishes a general advantage. Full metrics and the two error indices appear in [the recorded run](results/metrics.json).

## How the experiment evolved

1. The baseline standardizes four numeric measurements, tries five neighbor counts, and selects by five-fold training accuracy. It retains the scaling pipeline and seed from the original exercise.
2. The comparison holds out 30 of 150 rows using stratification and seed 22. On the remaining 120 rows, it compares 17 configurations across KNN, logistic regression, and an RBF SVM using five stratified folds repeated three times.
3. Each fold fits its scaler on that fold's training rows. Mean validation macro F1 determines the chosen model. The script refits it on all 120 training rows and saves the holdout confusion matrix.

The same holdout was used in both stages of this learning project. Model-family scores in the table are cross-validation estimates on the training portion. The small holdout and repeated use limit conclusions about performance on new samples.

## Attribution

The code is available under the [MIT license](LICENSE). The dataset is provided by [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html) and documented by the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris). This repository does not redistribute the dataset.

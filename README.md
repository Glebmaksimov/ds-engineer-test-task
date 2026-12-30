# DS Engineer test task

| Task | Folder |
|---|---|
| 1. Counting islands (classical algorithms) | [`task1_islands/`](task1_islands/) |
| 2. Regression on tabular data (general ML) | [`task2_regression/`](task2_regression/) |
| 3. MNIST classifier (OOP) | [`task3_mnist/`](task3_mnist/) |

## Setup

Requires Python 3.12+ (tested with 3.14). All commands run from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 1. Counting islands

Task: [`task1_islands/TASK.md`](task1_islands/TASK.md).

Input in the task's format (`M N`, then the matrix) is read from stdin:

```bash
printf "3 3\n0 1 0\n0 0 0\n0 1 1\n" | python task1_islands/islands.py   # prints 2
```

Without piped input, the script runs the three test cases from the task and prints OK/FAIL:

```bash
python task1_islands/islands.py
```

- Islands are connected only horizontally and vertically. Test case 2 shows that
  diagonal neighbors are separate islands.
- Each cell is scanned once. An unvisited `1` starts a new island, and an iterative BFS
  marks all of its cells. Time is O(M·N), which is optimal because every cell must be
  read. Extra memory is O(M·N). Recursion is avoided because of Python's recursion limit.

---

## 2. Regression on tabular data

Task: [`task2_regression/TASK.md`](task2_regression/TASK.md).
Put `train.csv` and `hidden_test.csv` into `task2_regression/data/`.

```bash
cd task2_regression
python train.py     # prints validation RMSE, saves models/model.joblib
python predict.py   # writes predictions.csv
```

- EDA: [`task2_regression/eda.ipynb`](task2_regression/eda.ipynb).
- Predictions for `hidden_test.csv`: [`task2_regression/predictions.csv`](task2_regression/predictions.csv),
  one `target` column in the test file's row order.
- Finding: the data has no missing values. The target is deterministic,
  `target = feature_6 ** 2 + feature_7`, and the other 51 features are noise.
- Model: linear regression on `[feature_6 ** 2, feature_7]`. Validation RMSE is about 1e-13
  (floating-point error). A LightGBM baseline on all raw features reaches about 0.011.

---

## 3. MNIST classifier

Task: [`task3_mnist/TASK.md`](task3_mnist/TASK.md).

```bash
python task3_mnist/digit_classifier.py
```

Prints the prediction of each algorithm for a random 28x28x1 image.

- `DigitClassificationInterface` defines `preprocess(image)`, which converts the 28x28x1
  image into the model's input, and `predict(x)`, which returns an `int`.
- Models: `CNNModel` (PyTorch, tensor 28x28x1), `RandomForestModel` (scikit-learn,
  1-d array of 784) and `RandomModel` (10x10 center crop, random digit).
- `DigitClassifier(algorithm)` with `cnn`, `rf` or `rand` has the same input and output
  for every algorithm. `train()` raises `NotImplementedError`.
- To add a model, implement the interface and register it in `DigitClassifier.MODELS`.
- Training is out of scope: the CNN has random weights and the random forest is fitted on
  random placeholder data, so the predictions are not meaningful.

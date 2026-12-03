# dinobyte (Deep learning Intelligence for Nuclear reactiOns Byte)

A deep learning toolkit for nuclear reactions, built on top of **Keras 3 / TensorFlow**.

`dinobyte` wraps model creation, training, **hyperparameter optimisation**
([KerasTuner](https://keras.io/keras_tuner/)), data handling, evaluation,
persistence and plotting into a few small classes, so a typical
train → tune → evaluate workflow fits in a handful of lines.

## Features

- **Data handling** — load a `pandas.DataFrame`, validate its columns, and split
  it into train/test sets in one call (`DataHandler`).
- **Keras 3 models** — describe your network with a plain Python dict (layers,
  training configuration, metrics) and let `ModelHandler` build, compile and
  train it (`Sequential` MLPs with `Dense`/`Dropout` layers).
- **Hyperparameter optimisation** — declare a search space with the KerasTuner
  syntax (`Int`, `Float`, `Choice`, `Fixed`, `Boolean`) and run an automatic
  `RandomSearch`; then rebuild the model with the best hyperparameters and find
  the optimal number of epochs.
- **Persistence & inference** — save/reload Keras models (`.keras`), export a
  SavedModel for inference, and apply an already-saved model to new data
  without instantiating a handler.
- **Analysis & plotting** — confusion matrix, training-history curves and
  scikit-learn classification reports out of the box.
- **Diagnostics** — lightweight coloured console logging (`DEBUG`, `INFO`,
  `WARNING`, `ERROR`, `FATAL`).

## Requirements

- Python **>= 3.11** (pandas 3.0 and TensorFlow 2.21 no longer support older
  versions)
- TensorFlow / Keras 3 backend (GPU optional — memory growth is enabled
  automatically when a GPU is available)
- Installable on Linux and macOS (`tensorflow-macos` is selected automatically
  on Darwin)

## Installation

Create a virtual environment, then install the package:

```bash
pip install -e .            # runtime dependencies only
pip install -e ".[dev]"     # + pytest, pytest-cov, ruff (for development)
```

## Quick start

A complete train/evaluate workflow on the iris data set:

```python
import keras
import pandas as pd
from sklearn.datasets import load_iris
from keras import utils as keras_utils

from dinobyte.data_handler import DataHandler
from dinobyte.model_handler import ModelHandler

# 1. Prepare the data
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target
n_classes = df["species"].nunique()

# 2. Split into train / test (returns [x_train, x_test, y_train, y_test])
handler = DataHandler(df, label="species")
x_train, x_test, y_train, y_test = handler.get_train_test_data(
    test_size=0.3, random_state=42
)
y_train = keras_utils.to_categorical(y_train, n_classes)
y_test = keras_utils.to_categorical(y_test, n_classes)

# 3. Describe the model with plain hyperparameter values
hyperpars = {
    "layers": {
        "Dense_1": {"units": 64, "activation": "relu"},
        "Dropout_2": {"rate": 0.3},
        "Dense_3": {"units": n_classes, "activation": "softmax"},  # output layer
    },
    "training": {"optimizer": "adam", "loss": "categorical_crossentropy"},
    "metrics": ["accuracy"],
}

model = ModelHandler(hyperpars, handler.feature_names)
model.build_model()
model.set_early_stopping(monitor="val_loss", patience=3)

# 4. Train, then evaluate
fit_res, ypred = model.train_test_model(
    [x_train, x_test, y_train, y_test],
    return_prediction=True,
    epochs=25,
    batch_size=8,
    verbose=0,
)
print(model.evaluate(x_test, y_test, verbose=0))  # {'loss': ..., 'accuracy': ...}
```

> `train_test_model` expects the data in the exact order produced by
> `get_train_test_data`: `[x_train, x_test, y_train, y_test]`. Set
> `return_prediction=True` to also get the test-set predictions.

## Hyperparameter optimisation

Instead of plain values, describe a **search space** by wrapping each
hyperparameter in a dict with a `"type"` (`Int`, `Float`, `Choice`, `Fixed`,
`Boolean`) and its KerasTuner arguments:

```python
hyperpars_opt = {
    "layers": {
        "Dense_1": {
            "units": {"type": "Int", "min_value": 32, "max_value": 128,
                      "step": 32, "default": 64},
            "activation": {"type": "Fixed", "value": "relu"},
        },
        "Dropout_2": {"rate": {"type": "Fixed", "value": 0.3}},
        "Dense_3": {"units": {"type": "Fixed", "value": n_classes},
                    "activation": {"type": "Fixed", "value": "softmax"}},
    },
    "training": {
        "optimizer": {"type": "Fixed", "value": "adam"},
        "loss": {"type": "Fixed", "value": "categorical_crossentropy"},
    },
    "metrics": ["accuracy"],
}

model = ModelHandler(hyperpars_opt, handler.feature_names)

# Run the RandomSearch (results are stored in directory/name_project)
model.set_hyperpar_tuner(
    objective="val_loss",
    max_trials=5,
    directory="dino_hp_tuning",
    name_project="iris",
    overwrite=True,          # False resumes an existing tuning project
)
best_hp = model.optimise_hyperpars(x_train, y_train, epochs=20, verbose=0)

# Rebuild the model with the best hyperparameters and train it
model.build_optimised_model()
model.summary()
fit_res, _ = model.train_test_model(
    [x_train, x_test, y_train, y_test], epochs=50, batch_size=8, verbose=0
)

# How many epochs were actually useful?
print(model.get_optimal_epochs(metric="val_accuracy", direction="max"))
```

Tuning logs are written to `directory/name_project` (see `.gitignore`). The
search-space and plain-value formats are detected automatically from the
configuration dict; never mix them in the same `hyperpars`.

## Persistence and inference

```python
# Save / reload a model (native Keras .keras format)
model.save("my_model.keras")
reloaded = model.load_saved_model("my_model.keras")

# Re-apply an already-saved model to new data without building a handler
ypred = ModelHandler.apply_exported_model("my_model.keras", x_test)

# Export a SavedModel directory for inference-only deployments
model.export("exported_model/")
```

`apply_exported_model` accepts either a `.keras` file or an exported
**SavedModel** directory.

## Analysis and plotting

```python
import numpy as np
from dinobyte.analysis_utils import classification_metrics_report, summary_metrics
from dinobyte.plot_utils import plot_confusion_matrix, plot_history

y_true_class = np.argmax(y_test, axis=1)
y_pred_class = np.argmax(ypred, axis=1)

report = classification_metrics_report(y_true_class, y_pred_class)  # dict
summary = summary_metrics(y_true_class, y_pred_class)               # cm + accuracy

plot_history(fit_res.history, show=True)   # accuracy/loss curves (+ val_*)
fig, ax = plot_confusion_matrix(
    y_true_class, y_pred_class, labels=[str(c) for c in range(n_classes)]
)
```

## API reference

### `dinobyte.data_handler.DataHandler`

Handles storage, validation and train/test splitting of a `DataFrame`.

| Method / attribute | Description |
| --- | --- |
| `DataHandler(df, label, training_columns=None)` | `df` is a `pandas.DataFrame`, `label` the target column name, `training_columns` an optional list of input columns (defaults to all non-label columns). Raises `ValueError` if the label is missing, a training column is unknown, or the label leaks into the training columns. Exposes `feature_names`, `x` and `y`. |
| `get_train_test_data(test_size=0.3, random_state=42, shuffle=True)` | Splits the data (scikit-learn) and returns a **list** of 4 arrays: `[x_train, x_test, y_train, y_test]`. |
| `get_x()` / `get_y()` | All input data / all labels (`np.ndarray`). |
| `get_x_train()` / `get_x_test()` | Train / test inputs (requires a split). |
| `get_y_train()` / `get_y_test()` | Train / test labels (requires a split). |

### `dinobyte.model_handler.ModelHandler`

Wraps Keras 3 model creation, training, tuning, persistence and inference.

| Method | Description |
| --- | --- |
| `ModelHandler(hyperpars, name_training_variables)` | `hyperpars` is the configuration dict (`layers`, `training`, `metrics`); `name_training_variables` is the list of input feature names (defines the input shape). |
| `apply_exported_model(file_model, data)` *(classmethod)* | Applies a previously saved/exported model (`.keras` or SavedModel dir) to `data` and returns the predictions. |
| `build_model()` | Builds the `Sequential` model and compiles it (plain-values config only). |
| `build_optimised_model()` | Builds the model with the best hyperparameters found by the tuner. |
| `set_early_stopping(monitor="loss", patience=5, **kwargs)` | Enables Keras `EarlyStopping`. |
| `set_hyperpar_tuner(objective="val_loss", max_trials=3, directory="dino_hp_tuning", name_project="my_project", overwrite=False)` | Configures the `kt.RandomSearch` tuner. `overwrite=True` starts a fresh run; `False` resumes the stored project if present. |
| `optimise_hyperpars(x_train, y_train, epochs=5, validation_split=0.2, verbose=0)` | Runs the search and returns the best `kt.HyperParameters`. |
| `get_optimal_epochs(metric="val_accuracy", direction="max")` | Returns the epoch index that maximises (`max`) or minimises (`min`) the given metric over the last training run. |
| `train_test_model(data, return_prediction=False, **kwargs)` | Fits on `[x_train, x_test, y_train, y_test]` and returns `(history, predictions_or_None)`. Extra `**kwargs` (epochs, batch_size, verbose, …) are forwarded to `fit`. |
| `evaluate(x, y, **kwargs)` | Returns a dict of loss + compiled metrics. |
| `predict(x)` | Model predictions on `x`. |
| `save(filepath)` / `load_saved_model(file_model)` | Saves to / loads from a `.keras` file. |
| `export(filepath)` | Exports a SavedModel directory (inference only). |
| `summary()` / `get_model()` / `get_fit_res()` | Convenience accessors. |

### `dinobyte.plot_utils`

- `plot_history(history, metrics=None, figsize=(8, 6), show=True)` — plots
  training curves (defaults to `Accuracy`/`Loss` including their `val_*`
  counterparts); returns a list of `(fig, ax)`.
- `plot_confusion_matrix(y_true, y_pred, labels=None, **kwargs)` — confusion
  matrix heatmap with optional class names; returns `(fig, ax)`.
- `plot_data(...)` — experimental data points (with error bars) overlaid with
  model curves; returns `(fig, ax)`.

### `dinobyte.analysis_utils`

- `classification_metrics_report(y_true, y_pred, target_names=None)` →
  per-class precision/recall/f1/support as a dict (scikit-learn `output_dict`).
- `summary_metrics(y_true, y_pred)` → `{"confusion_matrix", "accuracy", "n_classes"}`.

### `dinobyte.log_utils.Logger`

Coloured console logging used internally: `LOG(text, level)` with levels
`DEBUG`, `INFO`, `WARNING`, `ERROR`, `RESULT`; `FATAL` prints and then raises a
`RuntimeError`.

## Running the tests

The test suite exercises the whole library on the iris data set (no network
access required — the data is loaded through scikit-learn):

```bash
pytest tests/
```

A standalone demo pipeline is also provided for a quick manual run:

```bash
python3 tests/test_iris.py
```

Package version:

```python
import dinobyte
dinobyte.__version__
```

## Generate requirements.txt

To regenerate `requirements.txt` from the source tree (it mirrors the
dependency floors declared in `pyproject.toml`):

```bash
pipreqs ${DINO}/src/ --savepath ${DINO}/requirements.txt --force
```

where `${DINO}` stands for the path to the working directory of this repo.

## Documentation

TODO: create automatic documentation and put link

## License

[MIT](LICENSE)

## Authors

- Levana Gesson — lgesson@lpsc.in2p3.fr
- Alexandre Bigot — alexandre.bigot@iphc.cnrs.fr

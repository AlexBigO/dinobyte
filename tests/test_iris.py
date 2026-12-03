"""
file: test_iris.py
brief: Test suite exercising the dinobyte library end-to-end on the iris data set.
usage:
  - run the tests:          python3 -m pytest tests/
  - run the demo pipeline:  python3 tests/test_iris.py
author: Alexandre BIGOT, alexandre.bigot@iphc.cnrs.fr
"""

import matplotlib

matplotlib.use("Agg", force=True)  # headless backend, must be set before pyplot imports

import numpy as np
import pandas as pd
import pytest
import keras
from keras import utils as keras_utils
from sklearn.datasets import load_iris

from dinobyte.analysis_utils import classification_metrics_report, summary_metrics
from dinobyte.data_handler import DataHandler
from dinobyte.model_handler import ModelHandler
from dinobyte.plot_utils import plot_confusion_matrix, plot_history

N_CLASSES = 3


@pytest.fixture(scope="module")
def iris_df() -> pd.DataFrame:
    """Iris data set as a DataFrame with an integer target column."""
    data = load_iris()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["species"] = data.target
    return df


@pytest.fixture(autouse=True, scope="session")
def _gpu_setup() -> None:
    """Enable GPU memory growth when a GPU is available (Keras 3 API)."""
    try:
        devices = keras.config.list_physical_devices("GPU")
        if devices:
            keras.config.set_memory_growth(devices[0], True)
            print(f"GPU memory growth enabled on: {devices[0]}")
    except Exception as exc:  # not all builds expose the GPU config
        print(f"GPU configuration skipped ({type(exc).__name__}): {exc}")


def _hyperpars() -> dict:
    """Plain (non-optimised) hyperparameter configuration."""
    return {
        "layers": {
            "Dense_1": {"units": 64, "activation": "relu"},
            "Dropout_2": {"rate": 0.3},
            "Dense_3": {"units": N_CLASSES, "activation": "softmax"},
        },
        "training": {"optimizer": "adam", "loss": "categorical_crossentropy"},
        "metrics": ["accuracy"],
    }


def _hyperpars_search_space() -> dict:
    """Optimisable hyperparameter configuration (search-space dicts)."""
    return {
        "layers": {
            "Dense_1": {
                "units": {
                    "type": "Int",
                    "min_value": 32,
                    "max_value": 128,
                    "step": 32,
                    "default": 64,
                },
                "activation": {"type": "Fixed", "value": "relu"},
            },
            "Dropout_2": {"rate": {"type": "Fixed", "value": 0.3}},
            "Dense_3": {
                "units": {"type": "Fixed", "value": N_CLASSES},
                "activation": {"type": "Fixed", "value": "softmax"},
            },
        },
        "training": {
            "optimizer": {"type": "Fixed", "value": "adam"},
            "loss": {"type": "Fixed", "value": "categorical_crossentropy"},
        },
        "metrics": ["accuracy"],
    }


def _one_hot(y: np.ndarray) -> np.ndarray:
    """One-hot encode integer labels (hub-style call through the keras namespace)."""
    return keras_utils.to_categorical(y, num_classes=N_CLASSES)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_data_handler_split_and_validation(iris_df):
    handler = DataHandler(iris_df, "species")
    assert handler.feature_names == [c for c in iris_df.columns if c != "species"]
    assert handler.x.shape == (iris_df.shape[0], iris_df.shape[1] - 1)

    # train_test_split returns a list of 4 arrays
    x_train, x_test, y_train, y_test = handler.get_train_test_data(
        test_size=0.3, random_state=42
    )
    assert x_train.shape[0] == y_train.shape[0]
    assert x_test.shape[0] == y_test.shape[0]
    assert x_train.shape[0] + x_test.shape[0] == iris_df.shape[0]

    # Invalid configurations must raise informative errors
    with pytest.raises(ValueError, match="not found"):
        DataHandler(iris_df, "not_a_label")
    with pytest.raises(ValueError, match="training columns"):
        DataHandler(iris_df, "species", training_columns=["species"])
    with pytest.raises(ValueError, match="not found"):
        DataHandler(iris_df, "species", training_columns=["not_a_column"])


def test_train_evaluate_and_export(iris_df, tmp_path):
    handler = DataHandler(iris_df, "species")
    x_train, x_test, y_train, y_test = handler.get_train_test_data(random_state=42)
    y_train = _one_hot(y_train)
    y_test = _one_hot(y_test)

    model = ModelHandler(_hyperpars(), handler.feature_names)
    model.build_model()
    model.set_early_stopping(monitor="val_loss", patience=3)
    fit_res, ypred = model.train_test_model(
        [x_train, x_test, y_train, y_test],
        return_prediction=True,
        epochs=25,
        batch_size=8,
        verbose=0,
    )
    assert "loss" in fit_res.history and "val_loss" in fit_res.history
    assert ypred.shape == (y_test.shape[0], N_CLASSES)

    res = model.evaluate(x_test, y_test, verbose=0)
    assert "loss" in res and "accuracy" in res

    # save / reload a '.keras' model and re-apply it to new data
    model_path = tmp_path / "iris_model.keras"
    model.save(str(model_path))
    reloaded = model.load_saved_model(str(model_path))
    assert reloaded.input_shape is not None

    applied = ModelHandler.apply_exported_model(str(model_path), x_test[:4])
    assert applied.shape == (4, N_CLASSES)


def test_optimal_epochs(iris_df):
    handler = DataHandler(iris_df, "species")
    x_train, x_test, y_train, y_test = handler.get_train_test_data(random_state=0)
    y_train = _one_hot(y_train)
    y_test = _one_hot(y_test)

    model = ModelHandler(_hyperpars(), handler.feature_names)
    model.build_model()
    model.train_test_model(
        [x_train, x_test, y_train, y_test], epochs=10, batch_size=16, verbose=0
    )
    best = model.get_optimal_epochs("val_accuracy", "max")
    assert 1 <= best <= 10

    # unknown metrics and bad directions are rejected (FATAL logs raise)
    with pytest.raises(RuntimeError, match="not found"):
        model.get_optimal_epochs("does_not_exist", "max")
    with pytest.raises(RuntimeError, match="direction"):
        model.get_optimal_epochs("val_accuracy", "sideways")


def test_hyperparameter_optimisation(iris_df, tmp_path):
    handler = DataHandler(iris_df, "species")
    x_train, x_test, y_train, y_test = handler.get_train_test_data(random_state=1)
    y_train = _one_hot(y_train)

    model = ModelHandler(_hyperpars_search_space(), handler.feature_names)
    model.set_hyperpar_tuner(
        max_trials=1,
        overwrite=True,
        directory=str(tmp_path / "hp_tuning"),
        name_project="iris",
    )
    best_hp = model.optimise_hyperpars(x_train, y_train, epochs=5, verbose=0)
    assert best_hp.get("units_Dense_1") is not None

    model.build_optimised_model()
    assert len(model.model.layers) >= 2
    model.summary()


def test_classification_report(iris_df):
    handler = DataHandler(iris_df, "species")
    x_train, x_test, y_train, y_test = handler.get_train_test_data(random_state=2)
    y_train = _one_hot(y_train)

    model = ModelHandler(_hyperpars(), handler.feature_names)
    model.build_model()
    fit_res, ypred = model.train_test_model(
        [x_train, x_test, y_train, y_test],
        return_prediction=True,
        epochs=15,
        batch_size=8,
        verbose=0,
    )
    y_true_class = np.argmax(y_test, axis=1)
    y_pred_class = np.argmax(ypred, axis=1)

    report = classification_metrics_report(y_true_class, y_pred_class)
    metrics = summary_metrics(y_true_class, y_pred_class)
    assert metrics["accuracy"] == report["accuracy"] > 0.0

    fig, ax = plot_confusion_matrix(y_true_class, y_pred_class, labels=iris_df["species"].unique().astype(str).tolist())
    assert fig is not None
    plot_history(fit_res.history, show=False)


# --------------------------------------------------------------------------- #
# Demo entry point (python3 tests/test_iris.py)
# --------------------------------------------------------------------------- #


def main() -> None:
    """Minimal end-to-end demo of the library."""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = iris.target

    handler = DataHandler(df, "species")
    x_train, x_test, y_train, y_test = handler.get_train_test_data(random_state=42)
    y_train = _one_hot(y_train)
    y_test = _one_hot(y_test)

    model = ModelHandler(_hyperpars(), handler.feature_names)
    model.build_model()
    model.summary()
    fit_res, ypred = model.train_test_model(
        [x_train, x_test, y_train, y_test],
        return_prediction=True,
        epochs=20,
        batch_size=8,
        verbose=1,
    )
    print(
        "Optimal epochs (val_accuracy, max):",
        model.get_optimal_epochs("val_accuracy", "max"),
    )
    print(classification_metrics_report(np.argmax(y_test, axis=1), np.argmax(ypred, axis=1)))
    plot_history(fit_res.history, show=True)


if __name__ == "__main__":
    main()

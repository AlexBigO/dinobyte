"""
Module containing the class used for model manipulations (creation, training, testing, ...)
"""

import numpy as np
import tensorflow as tf
import keras
import keras_tuner as kt
from keras import Sequential, callbacks, layers

from dinobyte.log_utils import Logger as LOG

ID_X_TRAIN = 0
ID_X_TEST = 1
ID_Y_TRAIN = 2
ID_Y_TEST = 3

# Hyperparameter 'type' strings accepted in the configuration dicts, mapped to
# the keras_tuner HyperParameters sampling methods of the same name.
_HP_SAMPLING_METHODS = ("Int", "Float", "Choice", "Fixed", "Boolean")


# pylint:disable=too-many-instance-attributes
class ModelHandler:
    """
    Class used for wrapping models from Tensorflow-Keras
    """

    def __init__(self, hyperpars: dict, name_training_variables: list) -> None:
        """
        Init method of the class

        Args:
            hyperpars (dict): Hyperparameters configuration
                (the structure depends on whether regularisation will be used or not)
            name_training_variables (list): List of training variables names
        """

        self.name_training_variables = list(name_training_variables)
        self.shape = (len(name_training_variables),)
        # create a Sequential model
        self.model: keras.Model = Sequential()

        self.hyperpars = hyperpars
        self.do_hyperpar_optimisation: bool = self._uses_search_space()

        self.hyperpar_tuner = None
        self.early_stopping = None
        self.optim_hyperpars = None
        self.fit_res: keras.callbacks.History | None = None

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _uses_search_space(self) -> bool:
        """
        Return True if any layer or training hyperparameter is declared as an
        optimisable search space (i.e. formatted as {"type": ...}).
        """
        for block_name in ("layers", "training"):
            block = self.hyperpars.get(block_name, {})
            for _, hyperpar in block.items():
                for _, cfg in hyperpar.items():
                    if isinstance(cfg, dict):
                        return True
        return False

    def _sample_hyperparameter(
        self, hp: kt.HyperParameters, name: str, cfg: dict
    ) -> kt.HyperParameter:
        """
        Sample one hyperparameter from the keras_tuner search space.

        Args:
            hp (kt.HyperParameters): keras_tuner hyperparameters object
            name (str): Name of the hyperparameter
            cfg (dict): Search-space definition, e.g. {"type": "Int", "min_value": 1, ...}
        """
        hp_type = cfg.get("type")
        if hp_type not in _HP_SAMPLING_METHODS:
            raise ValueError(
                f"The hyperparameter 'type' of '{name}' must be one of "
                f"{sorted(_HP_SAMPLING_METHODS)} (got '{hp_type}')"
            )
        cfg_copy = dict(cfg)
        cfg_copy.pop("type", None)
        cfg_copy["name"] = name
        return getattr(hp, hp_type)(**cfg_copy)

    def _instantiate_layer(
        self,
        key: str,
        hyperpars: dict,
        hp: kt.HyperParameters | None = None,
    ) -> keras.Layer:
        """
        Build a single layer from its configuration, either with plain values or
        with hyperparameters sampled from a keras_tuner search space.

        Args:
            key (str): Layer name (must contain 'Dense' or 'Dropout')
            hyperpars (dict): Layer hyperparameters (plain values or search-space dicts)
            hp (kt.HyperParameters, optional): keras_tuner hyperparameters if the
                model is built for optimisation

        Returns:
            keras.Layer: The configured layer
        """
        if "Dense" in key:
            constructor = layers.Dense
        elif "Dropout" in key:
            constructor = layers.Dropout
        else:
            raise ValueError(f"Layer type of '{key}' must be 'Dense' or 'Dropout'")

        layer_cfg = {}
        for hyperpar, value in hyperpars.items():
            if hp is None:
                layer_cfg[hyperpar] = value
            else:
                layer_cfg[hyperpar] = self._sample_hyperparameter(
                    hp, name=f"{hyperpar}_{key}", cfg=value
                )
        return constructor(name=key, **layer_cfg)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    @classmethod
    def apply_exported_model(cls, file_model: str, data: np.ndarray) -> np.ndarray:
        """
        Constructor of ModelHandler when one simply needs
        to import a model exported in a file a priori

        Args:
            file_model (str): Path to a saved '.keras' model or to an exported
                SavedModel directory
            data (np.ndarray): Input data

        Returns:
            np.ndarray: Output of the model
        """
        if file_model.endswith(".keras"):
            return np.asarray(keras.saving.load_model(file_model).predict(data))
        imported_model = tf.saved_model.load(file_model)
        return np.asarray(imported_model(data))

    def build_model(self) -> None:
        """
        Method to build the model (without hyperparameter optimisation)
        """
        if self.do_hyperpar_optimisation:
            LOG(
                "The hyperparameters configuration set in the constructor"
                " is formatted for hyperparameter optimisation."
                " Please use 'set_hyperpar_tuner' instead.",
                "FATAL",
            )
        self.model = Sequential()
        self.model.add(layers.Input(shape=self.shape))

        for key, hyperpars in self.hyperpars["layers"].items():
            self.model.add(self._instantiate_layer(key, hyperpars))

        training_cfg = dict(self.hyperpars["training"])
        training_cfg["metrics"] = self.hyperpars["metrics"]
        self.model.compile(**training_cfg)

    def __build_model(self, hp: kt.HyperParameters) -> keras.Model:
        """
        Method to build model for hyperparameter optimisation purposes

        Args:
            hp (kt.HyperParameters): Hyperparameters

        Returns:
            keras.Model: Model configured with hyperparameters configuration for optimisation
        """
        model: keras.Model = Sequential()
        model.add(layers.Input(shape=self.shape))

        for key, hyperpars in self.hyperpars["layers"].items():
            model.add(self._instantiate_layer(key, hyperpars, hp))

        training_cfg = {
            hyperpar: self._sample_hyperparameter(hp, name=hyperpar, cfg=cfg)
            for hyperpar, cfg in self.hyperpars["training"].items()
        }
        training_cfg["metrics"] = self.hyperpars["metrics"]
        model.compile(**training_cfg)

        return model

    def set_early_stopping(self, monitor: str = "loss", patience: int = 5, **kwargs) -> None:
        """
        Method to set early stopping

        Args:
            monitor (str, optional): Metric monitored for early stopping.
                Defaults to "loss".
            patience (int, optional): Number of epochs with no improvement before
                stopping. Defaults to 5.
        """
        self.early_stopping = callbacks.EarlyStopping(monitor=monitor, patience=patience, **kwargs)

    # pylint: disable=too-many-arguments, too-many-positional-arguments
    def set_hyperpar_tuner(
        self,
        objective: str = "val_loss",
        max_trials: int = 3,
        directory: str = "dino_hp_tuning",
        name_project: str = "my_project",
        overwrite: bool = False,
    ) -> None:
        """
        Method to set the keras-tuner instance

        Args:
            objective (str, optional): Reference metric for the tuning. Defaults to "val_loss".
            max_trials (int, optional): Maximum number of trials. Defaults to 3.
            directory (str, optional): Name of the directory to store the project.
                Defaults to "dino_hp_tuning".
            name_project (str, optional): Name of the folder containing the tuner
                output within directory. Defaults to "my_project".
            overwrite (bool, optional): If True, start a new tuning run from scratch
                (deleting any previously stored project). If False, resume the
                project stored in 'directory/name_project' when it exists.
                Defaults to False.
        """
        if not self.do_hyperpar_optimisation:
            LOG(
                "The hyperparameters configuration set in the constructor"
                " is not formatted for hyperparameter optimisation."
                " Please use the regular workflow instead.",
                "FATAL",
            )
        self.hyperpar_tuner = kt.RandomSearch(
            self.__build_model,
            objective=objective,
            max_trials=max_trials,
            executions_per_trial=1,
            directory=directory,
            project_name=name_project,
            overwrite=overwrite,
        )

    # pylint: disable=too-many-arguments, too-many-positional-arguments
    def optimise_hyperpars(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 5,
        validation_split: float = 0.2,
        verbose: int = 0,
    ) -> kt.HyperParameters:
        """
        Method to run the hyperparameter optimisation on training data set
        and obtain the optimal set of hyperparameters

        Args:
            x_train (np.ndarray): Training data
            y_train (np.ndarray): Labels of training data
            epochs (int, optional): Number of epochs. Defaults to 5.
            validation_split (float, optional): Fraction of data set dedicated
                to cross-validation. Defaults to 0.2.
            verbose (int, optional): Verbosity level. Defaults to 0.

        Returns:
            kt.HyperParameters: Optimal set of hyperparameters
        """
        if self.hyperpar_tuner is None:
            LOG("'set_hyperpar_tuner' must be called before calling this method.", "FATAL")
        kwargs = {"epochs": epochs, "validation_split": validation_split, "verbose": verbose}
        if self.early_stopping is not None:
            kwargs["callbacks"] = [self.early_stopping]
        self.hyperpar_tuner.search(x_train, y_train, **kwargs)

        self.optim_hyperpars = self.hyperpar_tuner.get_best_hyperparameters(num_trials=1)[0]
        return self.optim_hyperpars

    def build_optimised_model(self) -> None:
        """
        Method to build the model with optimal set of hyperparameters obtain a priori
        """
        if not self.do_hyperpar_optimisation:
            LOG(
                "Hyperparameter optimisation needs to be performed"
                "before calling 'build_optimised_model' method",
                "FATAL",
            )
        self.model = self.hyperpar_tuner.hypermodel.build(self.optim_hyperpars)

    def get_optimal_epochs(
        self, metric: str = "val_accuracy", direction: str = "max"
    ) -> int | None:
        """
        Method to get the optimal number of epochs for training

        Args:
            metric (str, optional): Metric of reference. Defaults to "val_accuracy".
            direction (str, optional): Direction ('min' or 'max'). Defaults to "max".

        Returns:
            int: Number of epochs to optimise the metric
        """
        if self.fit_res is None:
            LOG("'train_test_model' must be run before calling 'get_optimal_epochs'.", "FATAL")
        if direction not in ("min", "max"):
            LOG(f"'direction' must be 'min' or 'max' (got '{direction}').", "FATAL")
        history = self.fit_res.history
        if metric not in history:
            LOG(f"Metric '{metric}' not found in training history: {sorted(history)}.", "FATAL")
        values = np.asarray(history[metric])
        best_epoch = np.argmin(values) if direction == "min" else np.argmax(values)
        return int(best_epoch) + 1

    def summary(self) -> None:
        """
        Method to print a summary of the model
        """
        self.model.summary()

    def __fit(self, data: list[np.ndarray], **kwargs) -> keras.callbacks.History:
        """
        Helper method to fit the model

        Args:
            data (list[np.ndarray]): Data set for training and testing

        Returns:
            keras.callbacks.History: History of the fitted model
        """
        kwds = {"validation_data": (data[ID_X_TEST], data[ID_Y_TEST])}
        if self.early_stopping is not None:
            kwds["callbacks"] = [self.early_stopping]
        kwds.update(kwargs)
        return self.model.fit(data[ID_X_TRAIN], data[ID_Y_TRAIN], **kwds)

    def train_test_model(
        self,
        data: list[np.ndarray],
        return_prediction: bool = False,
        **kwargs,
    ) -> tuple[keras.callbacks.History, np.ndarray | None]:
        """
        Method to train and test the model.

        Args:
            data (list[np.ndarray]): Data set for training and testing
            return_prediction (bool, optional): Returns the predictions
                for the test data if enabled. Defaults to False.

        Returns:
            tuple: (fit history, predictions for the test data if option enabled else None)
        """
        if len(self.model.layers) <= 1:
            LOG(
                "The model has not been built. "
                "Call 'build_model' or 'build_optimised_model' before 'train_test_model'.",
                "FATAL",
            )
        self.fit_res = self.__fit(data, **kwargs)
        ypred = None
        if return_prediction:
            ypred = self.model.predict(data[ID_X_TEST])
        return self.fit_res, ypred

    # TODO add method to dump history into another file

    def save(self, filepath: str) -> None:
        """
        Method to save the model

        Args:
            filepath (str): Path to the output file
        """
        self.model.save(filepath)

    def export(self, filepath: str) -> None:
        """
        Method to export the model (for inference purpose only)

        Args:
            filepath (str): Path to the output directory
        """
        self.model.export(filepath)

    def load_saved_model(self, file_model: str) -> keras.Model:
        """
        Method to load a model that was saved

        Args:
            file_model (str): Path to input file

        Returns:
            keras.Model: Loaded model
        """
        self.model = keras.saving.load_model(file_model)
        return self.model

    def evaluate(self, x: np.ndarray, y: np.ndarray, **kwargs) -> dict:
        """
        Method to evaluate the trained model on a given dataset

        Args:
            x (np.ndarray): Input data
            y (np.ndarray): Target data

        Returns:
            dict: Loss and other metrics set in compile parameters of the model
        """
        return self.model.evaluate(x, y, return_dict=True, **kwargs)

    def get_fit_res(self) -> keras.callbacks.History | None:
        """
        Method to get the output of the model fit (i.e. training)

        Returns:
            keras.callbacks.History: Output of model fit
        """
        return self.fit_res

    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Method to pass data through the (trained) model

        Args:
            x (np.ndarray): Input data

        Returns:
            np.ndarray: Model predictions
        """
        return self.model.predict(x)

    def get_model(self) -> keras.Model:
        """
        Method to get the model

        Returns:
            keras.Model: the model
        """
        return self.model

"""
Module containing the class used to import data, convert them in the right format
and split data sets for training and testing of ML model
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


class DataHandler:
    """
    Class handling the data: storage, validation and train/test splitting.
    """

    def __init__(
        self, df: pd.DataFrame, label: str, training_columns: list[str] | None = None
    ) -> None:
        """
        Args:
            df (pd.DataFrame): Input data table
            label (str): Name of the label (target) column
            training_columns (list[str], optional): Names of the columns to use as
                inputs. Defaults to None (all columns except 'label').
        """
        if label not in df.columns:
            raise ValueError(
                f"Label column '{label}' not found in DataFrame "
                f"(available columns: {list(df.columns)})."
            )

        if training_columns is None:
            training_columns = [c for c in df.columns if c != label]
        else:
            missing = [c for c in training_columns if c not in df.columns]
            if missing:
                raise ValueError(f"Training columns not found in DataFrame: {missing}.")
            if label in training_columns:
                raise ValueError(
                    f"Label column '{label}' must not be part of the training columns."
                )

        self.feature_names: list[str] = list(training_columns)
        # convert pd.DataFrame to numpy arrays
        self.x: np.ndarray = df[training_columns].to_numpy()  # values
        self.y: np.ndarray = df[label].to_numpy()  # values

        self.train_test_data: list[np.ndarray] | None = None

    def get_train_test_data(
        self, test_size: float = 0.3, random_state: int = 42, shuffle: bool = True
    ) -> list[np.ndarray]:
        """
        Split the data into training and test sets.

        Args:
            test_size (float, optional): Fraction of data in the test set. Defaults to 0.3.
            random_state (int, optional): Random state for the split. Defaults to 42.
            shuffle (bool, optional): Shuffle the data before splitting. Defaults to True.

        Returns:
            list[np.ndarray]: List of 4 arrays (x_train, x_test, y_train, y_test).
                Note: 'train_test_split' from scikit-learn returns a list.
        """
        self.train_test_data = train_test_split(
            self.x,
            self.y,
            test_size=test_size,
            random_state=random_state,
            shuffle=shuffle,
        )
        return self.train_test_data

    def get_x(self) -> np.ndarray:
        """
        Returns all the input data

        Returns:
            np.ndarray: Input data
        """
        return self.x

    def _check_split(self) -> None:
        """
        Check that a train/test split has been performed

        Raises:
            RuntimeError: If 'get_train_test_data' has not been called
        """
        if self.train_test_data is None:
            raise RuntimeError("'get_train_test_data' must be called first")

    def get_x_train(self) -> np.ndarray:
        """
        Returns the training input data

        Returns:
            np.ndarray: Input data of the training set
        """
        self._check_split()
        return self.train_test_data[0]

    def get_x_test(self) -> np.ndarray:
        """
        Returns the test input data

        Returns:
            np.ndarray: Input data of the test set
        """
        self._check_split()
        return self.train_test_data[1]

    def get_y(self) -> np.ndarray:
        """
        Returns all the labels

        Returns:
            np.ndarray: Labels
        """
        return self.y

    def get_y_train(self) -> np.ndarray:
        """
        Returns the training labels

        Returns:
            np.ndarray: Labels of the training set
        """
        self._check_split()
        return self.train_test_data[2]

    def get_y_test(self) -> np.ndarray:
        """
        Returns the test labels

        Returns:
            np.ndarray: Labels of the test set
        """
        self._check_split()
        return self.train_test_data[3]

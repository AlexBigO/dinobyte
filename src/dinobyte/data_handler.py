"""
Module containing the class used to import data, convert them in the right format
and split data sets for training and testing of ML model
"""

from sklearn.model_selection import train_test_split
import numpy as np


class DataHandler:
    """
    Class ...
    """

    # TODO: add name_file argument and convert it to pd df
    # according to its type
    def __init__(self, df, label, training_columns=None):
        """Helper init"""
        # remove label column from data if training_columns is None
        df_x = df.drop(label, axis=1) if training_columns is None else df[training_columns]
        df_y = df[label]

        # convert pd.DataFrame to numpy arrays
        self.x = df_x.to_numpy()  # values
        self.y = df_y.to_numpy()  # values

        self.train_test_data = None

    def get_train_test_data(self, test_size: float = 0.3, random_state: int = 42):
        """
        Split the data into training and test sets

        Args:
            test_size (float, optional): Fraction of data in the test set. Defaults to 0.3.
            random_state (int, optional): Random state for the split. Defaults to 42.

        Returns:
            tuple[4]: (x_train, x_test, y_train, y_test)
        """
        self.train_test_data = train_test_split(
            self.x, self.y, test_size=test_size, random_state=random_state
        )
        return self.train_test_data

    def get_x(self):
        """
        Returns all the input data

        Returns:
            np.array: Input data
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

    def get_x_train(self):
        """
        Returns the training input data

        Returns:
            np.array: Input data of the training set
        """
        self._check_split()
        return self.train_test_data[0]

    def get_x_test(self):
        """
        Returns the test input data

        Returns:
            np.array: Input data of the test set
        """
        self._check_split()
        return self.train_test_data[1]

    def get_y(self):
        """
        Returns all the labels

        Returns:
            np.array: Labels
        """
        return self.y

    def get_y_train(self):
        """
        Returns the training labels

        Returns:
            np.array: Labels of the training set
        """
        self._check_split()
        return self.train_test_data[2]

    def get_y_test(self):
        """
        Returns the test labels

        Returns:
            np.array: Labels of the test set
        """
        self._check_split()
        return self.train_test_data[3]

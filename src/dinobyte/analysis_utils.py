"""
Module containing the analysis utils.

Small helpers to summarise classifier outputs without writing boilerplate
(scikit-learn based).
"""

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def classification_metrics_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str] | None = None,
) -> dict:
    """
    Per-class precision / recall / f1-score / support as a dictionary.

    Args:
        y_true (np.ndarray): Ground-truth labels
        y_pred (np.ndarray): Predicted labels
        target_names (list[str], optional): Names of the classes

    Returns:
        dict: sklearn output_dict (contains per-class metrics and 'accuracy')
    """
    return classification_report(
        y_true, y_pred, target_names=target_names, output_dict=True
    )


def summary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compact classification summary: confusion matrix, global accuracy and number
    of classes.

    Args:
        y_true (np.ndarray): Ground-truth labels
        y_pred (np.ndarray): Predicted labels

    Returns:
        dict: {'confusion_matrix': np.ndarray, 'accuracy': float, 'n_classes': int}
    """
    cm = confusion_matrix(y_true, y_pred)
    accuracy = float(cm.diagonal().sum() / cm.sum()) if cm.sum() > 0 else 0.0
    return {"confusion_matrix": cm, "accuracy": accuracy, "n_classes": cm.shape[0]}

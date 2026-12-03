"""Module containing plot utils"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# Metric names treated as "loss-like" when choosing the curve colour
LOSS_LIKE_METRICS = ("loss", "mse", "mae")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str] | None = None,
    **kwargs,
):
    """
    Plot the confusion matrix of the predictions

    Args:
        y_true (np.ndarray): Ground-truth labels
        y_pred (np.ndarray): Predicted labels
        labels (list[str], optional): Names of the classes used as tick labels

    Returns:
        tuple: (fig, ax) of the plotted confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    if labels is not None and len(labels) != cm.shape[0]:
        raise ValueError(
            f"'labels' has length {len(labels)} but the confusion matrix has "
            f"{cm.shape[0]} classes."
        )
    fig, ax = plt.subplots(figsize=(6, 6), dpi=100, tight_layout=True)
    im = ax.imshow(cm, cmap="Blues", **kwargs)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ticks = range(cm.shape[0])
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    if labels is not None:
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.colorbar(im, ax=ax)
    return fig, ax


def plot_data(
    x_data,
    y_data: list,
    yerr_data: list,
    labels_data: list,
    x_model,
    y_model: list,
    labels_model: list,
    xlabel: str,
    ylabel: str,
    figsize: tuple = (8, 10),
):
    """
    Plot experimental data points (with error bars) and model curves on the same figure.

    Returns:
        tuple: (fig, ax) of the plotted figure
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=100, tight_layout=True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for y, yerr, label in zip(y_data, yerr_data, labels_data):
        ax.errorbar(x_data, y, yerr=yerr, fmt=".", label=label, ecolor="black")
    for y, label in zip(y_model, labels_model):
        ax.plot(x_model, y, label=label)
    ax.legend(loc="best")

    return fig, ax


def plot_history(
    history: dict,
    metrics: dict | None = None,
    figsize: tuple = (8, 6),
    show: bool = True,
) -> list:
    """
    Plot the training curves stored in a fit history.

    Args:
        history (dict): Training history (e.g. 'fit_res.history')
        metrics (dict, optional): Mapping {title: [metric names]}. Defaults to
            accuracy and loss curves with their validation counterparts.
        figsize (tuple, optional): Size of each figure. Defaults to (8, 6).
        show (bool, optional): Display the figures with 'plt.show()'. Defaults to True.

    Returns:
        list: List of (fig, ax) tuples, one per metric group
    """
    if metrics is None:
        metrics = {
            "Accuracy": ["accuracy", "val_accuracy"],
            "Loss": ["loss", "val_loss"],
        }
    figures = []
    for title, curves in metrics.items():
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_title(title)
        ax.set_ylabel(title)
        ax.set_xlabel("Epoch")
        for c in curves:
            if any(key in c for key in LOSS_LIKE_METRICS):
                color = "darkcyan"
            else:
                color = "darksalmon"
            ax.plot(history[c], color=color, label=c)
        ax.legend(loc="best")
        figures.append((fig, ax))
    if show:
        plt.show()
    return figures

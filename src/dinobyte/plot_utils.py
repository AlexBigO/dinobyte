"""Module containing plot utils"""

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(y_true, y_pred, **kwargs):
    """
    Plot the confusion matrix of the predictions

    Args:
        y_true: Ground-truth labels
        y_pred: Predicted labels

    Returns:
        tuple: (fig, ax) of the plotted confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 6), dpi=100, tight_layout=True)
    im = ax.imshow(cm, cmap="Blues", **kwargs)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ticks = range(cm.shape[0])
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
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
    metrics={"Accuracy": ["accuracy", "val_accuracy"], "Loss": ["loss", "val_loss"]},
    figsize=(8, 6),
):

    for title, curves in metrics.items():
        plt.figure(figsize=figsize)
        plt.title(title)
        plt.ylabel(title)
        plt.xlabel("Epoch")
        for c in curves:
            if c == "loss" or c == "mse" or c == "mae":
                color = "darkcyan"
            else:
                color = "darksalmon"
            plt.plot(history[c], color=color)
        plt.legend(curves, loc="best")
        # plt.savefig(f"history_{curves}.pdf")
        plt.show()

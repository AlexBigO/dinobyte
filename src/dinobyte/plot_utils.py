"""
Module containing plot utils.

Provides matplotlib helpers for common machine-learning diagnostics
(confusion matrix, ROC / precision-recall / calibration curves, training
history, predictions-vs-truth) as well as plots specific to our nuclear
reaction analyses (data vs model comparison with ratio and pull panels).
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

# Metric names treated as "loss-like" when choosing the curve colour
LOSS_LIKE_METRICS = ("loss", "mse", "mae")


# --------------------------------------------------------------------------- #
# Style helpers
# --------------------------------------------------------------------------- #

def set_plot_style(style: str = "dinobyte") -> None:
    """
    Apply a consistent matplotlib style to all dinobyte plots.

    Args:
        style (str, optional): 'dinobyte' applies the default dinobyte style;
            any other value is passed to 'plt.style.use' (e.g. 'seaborn-v0_8').
    """
    if style == "dinobyte":
        plt.rcParams.update(
            {
                "figure.dpi": 100,
                "savefig.dpi": 150,
                "font.size": 11,
                "axes.titlesize": 12,
                "axes.labelsize": 11,
                "legend.fontsize": 9,
                "legend.framealpha": 0.5,
                "axes.grid": True,
                "grid.alpha": 0.3,
                "lines.linewidth": 1.6,
            }
        )
    else:
        plt.style.use(style)


set_plot_style()


# --------------------------------------------------------------------------- #
# Private helpers
# --------------------------------------------------------------------------- #

def _finalize(fig, show: bool = True, savefig: str | None = None) -> None:
    """Optionally save and/or display a figure."""
    if savefig is not None:
        path = str(savefig)
        if not path.endswith((".png", ".pdf", ".svg", ".jpg", ".jpeg")):
            path = f"{path}.png"
        fig.savefig(path)
    if show:
        plt.show()


def _class_indices(y: np.ndarray) -> np.ndarray:
    """
    Convert labels to integer class indices (supports one-hot or float labels).
    """
    y = np.asarray(y)
    if y.ndim > 1:
        y = np.argmax(y, axis=1)
    if np.issubdtype(y.dtype, np.floating) and np.all(np.mod(y, 1) == 0):
        y = y.astype(int)
    return y


def _one_hot_labels(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Return a one-hot encoding of the (integer) labels."""
    return np.eye(n_classes)[_class_indices(y)]


def _squeeze_probabilities(y_prob: np.ndarray):
    """Return (probabilities, n_classes) handling 1-d or (n, 1) inputs."""
    y_prob = np.asarray(y_prob)
    if y_prob.ndim == 1:
        return y_prob, 1
    if y_prob.shape[1] == 1:
        return y_prob[:, 0], 1
    return y_prob, y_prob.shape[1]


# --------------------------------------------------------------------------- #
# Common machine-learning plots
# --------------------------------------------------------------------------- #

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str] | None = None,
    normalize: str | None = None,
    show: bool = True,
    savefig: str | None = None,
    **kwargs,
):
    """
    Plot the confusion matrix of the predictions.

    Args:
        y_true (np.ndarray): Ground-truth labels
        y_pred (np.ndarray): Predicted labels
        labels (list[str], optional): Names of the classes used as tick labels
        normalize (str, optional): One of None, 'true', 'pred' or 'all' to
            normalise the matrix by rows, columns or globally.
        show (bool, optional): Display the figure. Defaults to True.
        savefig (str, optional): Path prefix where the figure is saved
            (suffix .png added if no image extension). Defaults to None.

    Returns:
        tuple: (fig, ax) of the plotted confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    if labels is not None and len(labels) != cm.shape[0]:
        raise ValueError(
            f"'labels' has length {len(labels)} but the confusion matrix has "
            f"{cm.shape[0]} classes."
        )
    normalize = None if normalize is None else str(normalize)
    if normalize not in (None, "true", "pred", "all"):
        raise ValueError("'normalize' must be None, 'true', 'pred' or 'all'.")

    display_cm = cm
    if normalize is not None:
        display_cm = cm.astype(float)
        axis = {"true": 1, "pred": 0}.get(normalize)
        if axis is not None:
            display_cm = display_cm / display_cm.sum(axis=axis, keepdims=True)
        else:  # 'all'
            display_cm = display_cm / display_cm.sum()

    fig, ax = plt.subplots(figsize=(6, 6), dpi=100, tight_layout=True)
    im = ax.imshow(display_cm, cmap="Blues", **kwargs)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ticks = range(display_cm.shape[0])
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    if labels is not None:
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
    fmt = ".3f" if normalize is not None else "d"
    for i in range(display_cm.shape[0]):
        for j in range(display_cm.shape[1]):
            ax.text(j, i, format(display_cm[i, j], fmt), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    _finalize(fig, show=show, savefig=savefig)
    return fig, ax


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    labels: list[str] | None = None,
    show: bool = True,
    savefig: str | None = None,
    figsize: tuple = (6, 6),
    **kwargs,
):
    """
    Plot ROC curves (binary, or one-vs-rest for multiclass) with AUC in the legend.

    Args:
        y_true (np.ndarray): Ground-truth labels (integer indices or one-hot)
        y_prob (np.ndarray): Predicted probabilities: 1-d scores, (n, 1) or
            (n, n_classes) probability matrix
        labels (list[str], optional): Names of the classes used in the legend
        show (bool, optional): Display the figure. Defaults to True.
        savefig (str, optional): Path prefix where the figure is saved.
            Defaults to None.

    Returns:
        tuple: (fig, ax) of the plotted ROC curves
    """
    y_true = _class_indices(y_true)
    y_prob, n_classes = _squeeze_probabilities(y_prob)

    fig, ax = plt.subplots(figsize=figsize, tight_layout=True)
    ax.plot([0, 1], [0, 1], ls="--", color="gray", label="chance level")

    if n_classes == 1 or (n_classes == 2 and y_prob.ndim == 1):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, label=f"ROC (AUC = {auc(fpr, tpr):.3f})", **kwargs)
    elif n_classes == 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
        ax.plot(fpr, tpr, label=f"ROC (AUC = {auc(fpr, tpr):.3f})", **kwargs)
    else:
        y_hot = _one_hot_labels(y_true, n_classes)
        for i in range(n_classes):
            name = labels[i] if labels is not None else f"class {i}"
            fpr, tpr, _ = roc_curve(y_hot[:, i], y_prob[:, i])
            ax.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.3f})", **kwargs)

    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    _finalize(fig, show=show, savefig=savefig)
    return fig, ax


def plot_pr_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    labels: list[str] | None = None,
    show: bool = True,
    savefig: str | None = None,
    figsize: tuple = (6, 6),
    **kwargs,
):
    """
    Plot precision-recall curves (per-class one-vs-rest plus micro average)
    with the average precision in the legend.

    Args:
        y_true (np.ndarray): Ground-truth labels (integer indices or one-hot)
        y_prob (np.ndarray): Predicted probabilities: 1-d scores, (n, 1) or
            (n, n_classes) probability matrix
        labels (list[str], optional): Names of the classes used in the legend
        show (bool, optional): Display the figure. Defaults to True.
        savefig (str, optional): Path prefix where the figure is saved.
            Defaults to None.

    Returns:
        tuple: (fig, ax) of the plotted precision-recall curves
    """
    y_true = _class_indices(y_true)
    y_prob, n_classes = _squeeze_probabilities(y_prob)

    fig, ax = plt.subplots(figsize=figsize, tight_layout=True)

    if n_classes == 1 or (n_classes == 2 and y_prob.ndim == 1):
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        ax.plot(recall, precision, label=f"PR (AP = {ap:.3f})", **kwargs)
    elif n_classes == 2:
        precision, recall, _ = precision_recall_curve(y_true, y_prob[:, 1])
        ap = average_precision_score(y_true, y_prob[:, 1])
        ax.plot(recall, precision, label=f"PR (AP = {ap:.3f})", **kwargs)
    else:
        y_hot = _one_hot_labels(y_true, n_classes)
        for i in range(n_classes):
            name = labels[i] if labels is not None else f"class {i}"
            precision, recall, _ = precision_recall_curve(y_hot[:, i], y_prob[:, i])
            ap = average_precision_score(y_hot[:, i], y_prob[:, i])
            ax.plot(recall, precision, label=f"{name} (AP = {ap:.3f})", **kwargs)
        precision, recall, _ = precision_recall_curve(y_hot.ravel(), y_prob.ravel())
        ap = average_precision_score(y_hot, y_prob, average="micro")
        ax.plot(recall, precision, ls="--", label=f"micro (AP = {ap:.3f})", **kwargs)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="best")
    _finalize(fig, show=show, savefig=savefig)
    return fig, ax


def plot_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    labels: list[str] | None = None,
    n_bins: int = 10,
    class_index: int | None = None,
    show: bool = True,
    savefig: str | None = None,
    figsize: tuple = (6, 6),
):
    """
    Plot a reliability (calibration) diagram.

    Behaviour:
        - binary: the positive-class probability is used;
        - multiclass with 'class_index': reliability of that class;
        - multiclass without 'class_index': reliability of the
          predicted-class confidence (argmax).

    Args:
        y_true (np.ndarray): Ground-truth labels (integer indices or one-hot)
        y_prob (np.ndarray): Predicted probabilities
        labels (list[str], optional): Unused for naming, kept for API homogeneity
        n_bins (int, optional): Number of bins. Defaults to 10.
        class_index (int, optional): Class to calibrate in the multiclass case.
        show (bool, optional): Display the figure. Defaults to True.
        savefig (str, optional): Path prefix where the figure is saved.
            Defaults to None.

    Returns:
        tuple: (fig, ax) of the reliability diagram
    """
    y_true = _class_indices(y_true)
    y_prob, n_classes = _squeeze_probabilities(y_prob)

    if n_classes == 1 or (n_classes == 2 and y_prob.ndim == 1):
        probs, targets, name = y_prob, y_true, "Calibration"
    elif n_classes == 2:
        probs, targets, name = y_prob[:, 1], y_true, "Calibration (positive class)"
    elif class_index is not None:
        probs = y_prob[:, class_index]
        targets = (y_true == class_index).astype(int)
        name = labels[class_index] if labels is not None and class_index < len(labels) else f"class {class_index}"
    else:
        probs = np.max(y_prob, axis=1)
        targets = (np.argmax(y_prob, axis=1) == y_true).astype(int)
        name = "Calibration (predicted-class confidence)"

    frac_pos, mean_pred = calibration_curve(targets, probs, n_bins=n_bins)

    fig, ax = plt.subplots(figsize=figsize, tight_layout=True)
    ax.plot([0, 1], [0, 1], ls="--", color="gray", label="perfectly calibrated")
    ax.plot(mean_pred, frac_pos, marker="o", label=name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="best")
    _finalize(fig, show=show, savefig=savefig)
    return fig, ax


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    residual: bool = True,
    show: bool = True,
    savefig: str | None = None,
    figsize: tuple = (6, 5.5),
):
    """
    Plot predicted vs measured values with an identity line and an optional
    residual panel (predicted - measured).

    Args:
        y_true (np.ndarray): Measured values
        y_pred (np.ndarray): Model predictions
        residual (bool, optional): Add a residual subpanel. Defaults to True.
        show (bool, optional): Display the figure. Defaults to True.
        savefig (str, optional): Path prefix where the figure is saved.
            Defaults to None.

    Returns:
        tuple: (fig, axes) where axes is a single Axes or a tuple of Axes
            (top, residual) when 'residual' is True
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"'y_true' and 'y_pred' must have the same length "
                         f"(got {y_true.shape} and {y_pred.shape}).")

    if residual:
        fig, (ax_top, ax_res) = plt.subplots(
            2, 1, sharex=True, figsize=figsize, tight_layout=True,
            height_ratios=(3, 1), gridspec_kw={"hspace": 0.08},
        )
        axes = (ax_top, ax_res)
    else:
        fig, ax_top = plt.subplots(figsize=figsize, tight_layout=True)
        axes = (ax_top,)

    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    ax_top.scatter(y_true, y_pred, s=14, alpha=0.7, label="predictions")
    ax_top.plot([lo, hi], [lo, hi], ls="--", color="gray", label="identity")
    ax_top.set_xlabel("Measured value")
    ax_top.set_ylabel("Predicted value")
    ax_top.legend(loc="best")

    if residual:
        res = y_pred - y_true
        ax_res.scatter(y_true, res, s=14, alpha=0.7)
        ax_res.axhline(0.0, color="gray", ls="--")
        ax_res.set_xlabel("Measured value")
        ax_res.set_ylabel("Residual")

    _finalize(fig, show=show, savefig=savefig)
    return fig, axes


def plot_history(
    history: dict,
    metrics: dict | None = None,
    figsize: tuple = (8, 6),
    show: bool = True,
    savefig: str | None = None,
) -> list:
    """
    Plot the training curves stored in a fit history.

    Args:
        history (dict): Training history (e.g. 'fit_res.history')
        metrics (dict, optional): Mapping {title: [metric names]}. Defaults to
            accuracy and loss curves with their validation counterparts.
        figsize (tuple, optional): Size of each figure. Defaults to (8, 6).
        show (bool, optional): Display the figures with 'plt.show()'. Defaults to True.
        savefig (str, optional): Path prefix where the figures are saved
            ('_<title>' is appended). Defaults to None.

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
        if savefig is not None:
            fig.savefig(f"{savefig}_{title}")
    if show:
        plt.show()
    return figures


# --------------------------------------------------------------------------- #
# Analysis-specific plots (nuclear reactions)
# --------------------------------------------------------------------------- #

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
    show: bool = True,
    savefig: str | None = None,
):
    """
    Plot experimental data points (with error bars) and model curves on the
    same figure.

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
    _finalize(fig, show=show, savefig=savefig)
    return fig, ax


def plot_observable_comparison(
    x_data: np.ndarray,
    y_data: np.ndarray,
    yerr_data: np.ndarray,
    y_model: np.ndarray,
    labels_data: list[str] | None = None,
    labels_model: list[str] | None = None,
    x_model: np.ndarray | None = None,
    xlabel: str = "",
    ylabel: str = "",
    ratio: bool = True,
    pulls: bool = True,
    figsize: tuple = (8, 10),
    show: bool = True,
    savefig: str | None = None,
):
    """
    Multi-panel data vs model comparison, specific to our analyses:

        - top panel: experimental data (with error bars) overlaid with the
          model curve(s) as a function of a kinematic variable;
        - middle panel (if 'ratio'): data / model ratio with propagated
          relative uncertainties;
        - bottom panel (if 'pulls'): (data - model) / sigma pulls.

    'y_data' / 'yerr_data' may be 1-d (single data set) or 2-d (one row per
    data set); 'y_model' may be 1-d (single curve) or 2-d (one row per curve)
    evaluated on 'x_model' (defaults to 'x_data').

    Args:
        x_data (np.ndarray): Kinematic variable of the data points
        y_data (np.ndarray): Measured observable
        yerr_data (np.ndarray): Uncertainties on the measured observable
        y_model (np.ndarray): Model prediction(s), evaluated at 'x_model'
        labels_data (list[str], optional): Legend labels for the data sets
        labels_model (list[str], optional): Legend labels for the model curves
        x_model (np.ndarray, optional): Points where the model is evaluated.
            Defaults to 'x_data'.
        xlabel (str, optional): Horizontal axis label
        ylabel (str, optional): Vertical axis label of the top panel
        ratio (bool, optional): Include the data/model ratio panel.
            Defaults to True.
        pulls (bool, optional): Include the pull panel. Defaults to True.
        show (bool, optional): Display the figure. Defaults to True.
        savefig (str, optional): Path prefix where the figure is saved.
            Defaults to None.

    Returns:
        tuple: (fig, axes) where axes is a tuple/array of Axes, one per panel
    """
    x_data = np.asarray(x_data).ravel()
    y_data = np.atleast_2d(np.asarray(y_data))
    yerr_data = np.atleast_2d(np.asarray(yerr_data))
    y_model = np.atleast_2d(np.asarray(y_model))
    x_model = x_data if x_model is None else np.asarray(x_model).ravel()

    if labels_data is None:
        labels_data = [None] * y_data.shape[0]
    if labels_model is None:
        labels_model = [f"model {i}" for i in range(y_model.shape[0])]

    n_panels = 1 + int(bool(ratio)) + int(bool(pulls))
    fig, axes = plt.subplots(
        n_panels, 1, sharex=True, figsize=figsize, tight_layout=True,
        gridspec_kw={"hspace": 0.05},
    )
    axes = np.atleast_1d(axes)

    # ---- top panel: data + model curves
    ax_top = axes[0]
    for y, yerr, label in zip(y_data, yerr_data, labels_data):
        ax_top.errorbar(x_data, y, yerr=yerr, fmt=".", label=label, ecolor="black")
    for y, label in zip(y_model, labels_model):
        ax_top.plot(x_model, y, label=label)
    ax_top.legend(loc="best")

    # ---- ratio and pull panels are computed against the first model curve
    model_at_data = np.interp(x_data, x_model, y_model[0])

    axis_index = 1
    if ratio:
        ax_ratio = axes[axis_index]
        axis_index += 1
        for y, yerr, label in zip(y_data, yerr_data, labels_data):
            ratio_vals = y / model_at_data
            ratio_errs = yerr / np.abs(model_at_data)
            ax_ratio.errorbar(
                x_data, ratio_vals, yerr=ratio_errs, fmt=".", label=label, ecolor="black"
            )
        ax_ratio.axhline(1.0, color="gray", ls="--")
        ax_ratio.set_ylabel("data / model")

    if pulls:
        ax_pulls = axes[axis_index]
        for y, yerr, label in zip(y_data, yerr_data, labels_data):
            sigma = np.where(yerr == 0, 1.0, yerr)
            pull_vals = (y - model_at_data) / sigma
            ax_pulls.errorbar(x_data, pull_vals, yerr=1.0, fmt=".", label=label, ecolor="black")
        ax_pulls.axhline(0.0, color="gray", ls="--")
        ax_pulls.set_ylabel("(data - model) / \u03c3")

    axes[0].set_ylabel(ylabel)
    axes[-1].set_xlabel(xlabel)
    _finalize(fig, show=show, savefig=savefig)
    return fig, axes

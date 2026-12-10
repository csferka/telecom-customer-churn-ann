"""Metrics, plots and permutation importance for the churn models."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from . import config


def classification_metrics(y_true, y_prob, threshold: float = config.CLASSIFICATION_THRESHOLD) -> dict:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold": threshold,
        "n": int(len(y_true)),
    }


def metrics_table(results: dict[str, dict]) -> pd.DataFrame:
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    return pd.DataFrame({name: {k: m[k] for k in keys} for name, m in results.items()}).T.round(4)


# ----------------------------------------------------------------------------
# Plots (each returns the Figure so notebooks can display it)
# ----------------------------------------------------------------------------
def plot_history(history: dict, save_to: Path | None = None):
    metrics = [m for m in ("loss", "auc", "accuracy") if m in history]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 3.6))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, metrics):
        ax.plot(history[m], label="train", color="#1f2937")
        if f"val_{m}" in history:
            ax.plot(history[f"val_{m}"], label="validation", color="#2563eb")
        ax.set_title(m)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=130, bbox_inches="tight")
    return fig


def plot_confusion(cm: dict, title: str, save_to: Path | None = None):
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(matrix, cmap="Blues")
    labels = ["Stays (0)", "Churns (1)"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, matrix[i, j], ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "#111827", fontsize=13)
    ax.set_title(title)
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=130, bbox_inches="tight")
    return fig


def plot_roc(curves: dict[str, tuple], save_to: Path | None = None):
    """curves: name -> (y_true, y_prob)"""
    fig, ax = plt.subplots(figsize=(4.6, 4))
    colors = ["#2563eb", "#9ca3af", "#16a34a"]
    for (name, (y_true, y_prob)), color in zip(curves.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_true, y_prob):.3f})", color=color)
    ax.plot([0, 1], [0, 1], "--", color="#d1d5db", label="random guess")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=130, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------------
# Permutation importance (a real, model-agnostic explanation method)
# ----------------------------------------------------------------------------
def permutation_importance(
    predict_proba: Callable[[pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    y: np.ndarray,
    n_repeats: int = 5,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Shuffle one ORIGINAL column at a time (before preprocessing) and measure
    how much ROC-AUC drops. A big drop means the model relies on that column.

    This is a *global* explanation for the whole test set; it does not explain
    an individual customer's prediction.
    """
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, predict_proba(X))
    rows = []
    for col in config.FEATURE_COLUMNS:
        drops = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[col] = rng.permutation(X_perm[col].to_numpy())
            drops.append(base - roc_auc_score(y, predict_proba(X_perm)))
        rows.append({"feature": col, "auc_drop_mean": float(np.mean(drops)), "auc_drop_std": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("auc_drop_mean", ascending=False).reset_index(drop=True)

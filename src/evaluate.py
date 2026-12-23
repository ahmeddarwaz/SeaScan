"""Evaluation metrics, trivial baseline comparison, visualizations, and error analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from .data_preprocessing import CLASS_NAMES, ShipsNetDataset


def predict_proba(
    model: nn.Module,
    dataloader: DataLoader,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference on a DataLoader and return (y_true, y_prob) numpy arrays."""
    dev = torch.device(device)
    model.to(dev)
    model.eval()

    y_true_list: List[np.ndarray] = []
    y_prob_list: List[np.ndarray] = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(dev)
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            y_prob_list.append(probs)
            y_true_list.append(labels.numpy().astype(np.int64))

    return np.concatenate(y_true_list), np.concatenate(y_prob_list)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    """Compute binary classification metrics with positive class = 1 (navire)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": cm,
    }


def trivial_baseline_metrics(y_true: np.ndarray) -> Dict[str, object]:
    """Compute metrics for the trivial classifier predicting 'non-navire' (0) for every image."""
    y_pred_trivial = np.zeros_like(y_true, dtype=np.int64)
    return compute_metrics(y_true, y_pred_trivial)


def format_comparison_table(
    results_by_model: Dict[str, Dict[str, object]],
) -> str:
    """Format a Markdown-style comparison table of evaluation metrics."""
    header = f"{'Modèle':<32} | {'Accuracy':>8} | {'Précision':>9} | {'Rappel':>8} | {'F1-score':>8}"
    sep = "-" * len(header)
    lines = [header, sep]
    for name, metrics in results_by_model.items():
        lines.append(
            f"{name:<32} | "
            f"{metrics['accuracy']:>8.4f} | "
            f"{metrics['precision']:>9.4f} | "
            f"{metrics['recall']:>8.4f} | "
            f"{metrics['f1']:>8.4f}"
        )
    return "\n".join(lines)


def plot_training_curves(
    history: Dict[str, object],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot training and validation loss curves across epochs."""
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]
    epochs = range(1, len(train_loss) + 1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, train_loss, marker="o", label="Perte d'entraînement")
    ax.plot(epochs, val_loss, marker="s", label="Perte de validation")
    ax.set_title("Courbes de perte (apprentissage / validation)")
    ax.set_xlabel("Époque")
    ax.set_ylabel("Binary Cross-Entropy")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()

    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)

    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str = "Matrice de confusion (jeu de test)",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot an annotated 2x2 confusion matrix."""
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    labels = [CLASS_NAMES[0], CLASS_NAMES[1]]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Classe prédite",
        ylabel="Classe réelle",
        title=title,
    )

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)

    return fig


def plot_error_examples(
    dataset: ShipsNetDataset,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    max_errors: int = 8,
    save_path: Optional[Union[str, Path]] = None,
) -> Tuple[Optional[plt.Figure], List[int]]:
    """Display misclassified test images (balanced between FP and FN when possible)."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    fp_idx = np.where((y_true == 0) & (y_pred == 1))[0]
    fn_idx = np.where((y_true == 1) & (y_pred == 0))[0]

    # Sort by confidence of the mistake so the most informative errors appear first
    fp_sorted = fp_idx[np.argsort(-y_prob[fp_idx])]
    fn_sorted = fn_idx[np.argsort(y_prob[fn_idx])]

    half = max_errors // 2
    selected: List[int] = list(fp_sorted[:half]) + list(fn_sorted[:half])
    remaining = [
        int(i)
        for i in np.concatenate([fp_sorted[half:], fn_sorted[half:]])
        if int(i) not in selected
    ]
    selected.extend(remaining[: max(0, max_errors - len(selected))])

    if not selected:
        return None, []

    n_cols = min(4, len(selected))
    n_rows = int(np.ceil(len(selected) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.4 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, idx in zip(axes_flat, selected):
        img = dataset.get_pil_image(int(idx))
        ax.imshow(img)
        err_type = "FP" if y_true[idx] == 0 else "FN"
        ax.set_title(
            f"{err_type} | Réel: {CLASS_NAMES[int(y_true[idx])]}\n"
            f"Prédit: {CLASS_NAMES[int(y_pred[idx])]} (p={y_prob[idx]:.2f})",
            fontsize=9,
        )
        ax.axis("off")

    for ax in axes_flat[len(selected) :]:
        ax.axis("off")

    fig.suptitle("Exemples d'erreurs du CNN sur le jeu de test", fontsize=12)
    fig.tight_layout()

    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)

    return fig, selected

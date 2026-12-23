from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class LightShipCNN(nn.Module):
    """Compact 3-convolution CNN for 80x80 RGB ship classification on CPU.

    Architecture (Projet_DL.pdf, Figure 2):
        Input:  (B, 3, 80, 80)
        Block1: Conv(3->16, 3x3, pad=1) + ReLU + MaxPool(2) -> (B, 16, 40, 40)
        Block2: Conv(16->32, 3x3, pad=1) + ReLU + MaxPool(2) -> (B, 32, 20, 20)
        Block3: Conv(32->32, 3x3, pad=1) + ReLU + MaxPool(2) -> (B, 32, 10, 10)
        Head:   Flatten(3200) -> Linear(3200->32) + ReLU -> Linear(32->1)
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 10 * 10, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (B,)."""
        x = self.features(x)
        logits = self.classifier(x)
        return logits.squeeze(1)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _evaluate_loss(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
    return total_loss / max(total_samples, 1)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 12,
    lr: float = 1e-3,
    pos_weight: Optional[float] = 3.0,
    patience: int = 3,
    device: Union[str, torch.device] = "cpu",
    save_path: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """Train the CNN with Adam, (weighted) BCEWithLogitsLoss, and early stopping.

    Restores the model weights corresponding to the lowest validation loss.
    """
    dev = torch.device(device)
    model.to(dev)

    if pos_weight is not None:
        weight_tensor = torch.tensor([float(pos_weight)], dtype=torch.float32, device=dev)
        criterion = nn.BCEWithLogitsLoss(pos_weight=weight_tensor)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for images, labels in train_loader:
            images = images.to(dev)
            labels = labels.to(dev)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size

        train_loss = running_loss / max(total_samples, 1)
        val_loss = _evaluate_loss(model, val_loader, criterion, dev)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if verbose:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f}"
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                if verbose:
                    print(
                        f"Early stopping triggered at epoch {epoch} "
                        f"(best epoch: {best_epoch}, best val_loss: {best_val_loss:.4f})."
                    )
                break

    model.load_state_dict(best_state)

    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)

    return {
        "train_loss": history["train_loss"],
        "val_loss": history["val_loss"],
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
    }

import os
from typing import Optional, Tuple, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch import nn


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(gpu_id: Optional[int] = None) -> str:
    if torch.cuda.is_available():
        if gpu_id is not None:
            return f"cuda:{gpu_id}"
        return "cuda"
    return "cpu"


def _accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> Tuple[int, int]:
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    total = targets.size(0)
    return correct, total


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
) -> Tuple[float, float]:
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * xb.size(0)
        correct, count = _accuracy_from_logits(logits, yb)
        total_correct += correct
        total += count

    avg_loss = total_loss / total if total else 0.0
    avg_acc = total_correct / total if total else 0.0
    return avg_loss, avg_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: str,
) -> Tuple[float, float]:
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)

        total_loss += loss.item() * xb.size(0)
        correct, count = _accuracy_from_logits(logits, yb)
        total_correct += correct
        total += count

    avg_loss = total_loss / total if total else 0.0
    avg_acc = total_correct / total if total else 0.0
    return avg_loss, avg_acc


def save_checkpoint(path: str, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, **extra) -> None:
    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: str, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None, map_location=None) -> dict:
    checkpoint = torch.load(path, map_location=map_location)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint


@torch.no_grad()
def collect_preds(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_preds: List[int] = []
    all_targets: List[int] = []
    for xb, yb in loader:
        xb = xb.to(device)
        logits = model(xb)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(yb.numpy())
    return np.concatenate(all_targets), np.concatenate(all_preds)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], path: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    plt.tight_layout()
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path)
    plt.close(fig)


def plot_learning_curves(history: Dict[str, list], path: str) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history.get("train_loss", []), label="train")
    ax[0].plot(history.get("val_loss", []), label="val")
    ax[0].set_title("Loss")
    ax[0].legend()
    ax[1].plot(history.get("train_acc", []), label="train")
    ax[1].plot(history.get("val_acc", []), label="val")
    ax[1].set_title("Accuracy")
    ax[1].legend()
    for a in ax:
        a.set_xlabel("Epoch")
    plt.tight_layout()
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path)
    plt.close(fig)


def train_and_report(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    device: str,
    epochs: int,
    save_path: str,
    name: str,
    class_names: Optional[List[str]] = None,
) -> None:
    """
    Generic training loop with history tracking, checkpointing, learning curves, and confusion matrix.
    Expects model to return logits for CrossEntropyLoss-compatible targets.
    """
    if class_names is None:
        class_names = [str(i) for i in range(10)]

    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"{name} Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}%")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(save_path, model, optimizer, epoch, val_acc=val_acc)
            print(f"  --> New best {name} saved! (Val Acc: {val_acc*100:.2f}%)")

    curves_path = os.path.splitext(save_path)[0] + f"_{name}_curves.png"
    plot_learning_curves(history, curves_path)

    y_true, y_pred = collect_preds(model, val_loader, device)
    cm_path = os.path.splitext(save_path)[0] + f"_{name}_confusion.png"
    plot_confusion(y_true, y_pred, class_names, cm_path)

def count_parameters(model: nn.Module):
    """
    Counts the total number of trainable parameters in a model.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    # count everyone
    from models.ae import FrameAutoencoder
    ae = FrameAutoencoder(input_dim=128, latent_dim=64)
    print(f"AE parameters: {count_parameters(ae)}")

    from models.transformer import MusicTransformerClassifier, EndToEndMusicTransformer
    transformer = MusicTransformerClassifier(latent_dim=64, n_classes=10)
    print(f"Transformer parameters: {count_parameters(transformer)}")
    end2end = EndToEndMusicTransformer(ae, transformer)
    print(f"End-to-End parameters: {count_parameters(end2end)}")

    from models.transformer_attn import TransformerSelfAttention
    transformer_attn = TransformerSelfAttention(input_dim=128, d_model=64, n_classes=10)
    print(f"Transformer + Attn parameters: {count_parameters(transformer_attn)}")

    from models.cnn import CNNBaseline
    cnn = CNNBaseline(n_mels=128, n_classes=10)
    print(f"CNN parameters: {count_parameters(cnn)}")
    
    from models.crnn import CRNN
    crnn = CRNN(n_mels=128, n_classes=10)
    print(f"CRNN parameters: {count_parameters(crnn)}")

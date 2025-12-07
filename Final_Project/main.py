import argparse
import inspect
import os

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
import torchaudio

from data import GTZANKaggle, download_gtzan_if_missing
import model as model_module
from utils import (
    evaluate,
    get_device,
    save_checkpoint,
    set_seed,
    train_one_epoch,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train audio genre models on GTZAN.")
    parser.add_argument("--model", type=str, default="CNNBaseline", help="Model class name defined in model.py")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--test-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--n-mels", type=int, default=64)
    return parser.parse_args()


def build_transform(sample_rate: int, n_mels: int):
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=1024,
        hop_length=512,
        n_mels=n_mels,
    )
    to_db = torchaudio.transforms.AmplitudeToDB()

    def transform(waveform: torch.Tensor) -> torch.Tensor:
        return to_db(mel(waveform))

    return transform


def create_model(model_name: str, n_classes: int, n_mels: int):
    if not hasattr(model_module, model_name):
        raise ValueError(f"Model {model_name} not found in model.py")
    model_cls = getattr(model_module, model_name)
    kwargs = {}
    sig = inspect.signature(model_cls)
    if "n_classes" in sig.parameters:
        kwargs["n_classes"] = n_classes
    elif "num_classes" in sig.parameters:
        kwargs["num_classes"] = n_classes
    if "n_mels" in sig.parameters:
        kwargs["n_mels"] = n_mels
    return model_cls(**kwargs)


def split_dataset(dataset, val_split: float, test_split: float, seed: int):
    total = len(dataset)
    val_size = int(total * val_split)
    test_size = int(total * test_split)
    train_size = total - val_size - test_size
    if train_size <= 0:
        raise ValueError("Train split too small; adjust val/test ratios.")
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_size, val_size, test_size], generator=generator)


def make_loaders(dataset, args):
    splits = split_dataset(dataset, args.val_split, args.test_split, args.seed)
    train_set, val_set, test_set = splits
    return (
        DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers),
        DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
        DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
    )


def ensure_checkpoint_dir(path: str) -> None:
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    download_gtzan_if_missing()
    transform = build_transform(args.sample_rate, args.n_mels)
    dataset = GTZANKaggle(target_sample_rate=args.sample_rate, transform=transform)

    train_loader, val_loader, test_loader = make_loaders(dataset, args)
    n_classes = len(dataset.classes)

    model = create_model(args.model, n_classes=n_classes, n_mels=args.n_mels).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_acc = 0.0
    ensure_checkpoint_dir(args.checkpoint)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(f"Epoch {epoch:02d} | train loss {train_loss:.4f} acc {train_acc:.3f} | val loss {val_loss:.4f} acc {val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(args.checkpoint, model, optimizer, epoch, val_acc=val_acc)

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test loss {test_loss:.4f} acc {test_acc:.3f}")


if __name__ == "__main__":
    main()

import torch
import torch.nn as nn
from models.cnn import CNNBaseline
import utils


def train(args, train_loader, val_loader, test_loader, device):
    print("=== Training CNN Baseline ===")
    model = CNNBaseline(n_mels=128, n_classes=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(args.epochs):
        train_loss, train_acc = utils.train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = utils.evaluate(model, val_loader, criterion, device)

        print(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            utils.save_checkpoint(args.save_path, model, optimizer, epoch, val_acc=val_acc)
            print(f"  --> New best CNN model saved! (Val Acc: {val_acc*100:.2f}%)")

    print("Loading best CNN model for testing...")
    utils.load_checkpoint(args.save_path, model)
    test_loss, test_acc = utils.evaluate(model, test_loader, criterion, device)
    print(f"Final CNN Test Accuracy: {test_acc*100:.2f}%")

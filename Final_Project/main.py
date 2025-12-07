import argparse
import os
import torch
import torch.nn as nn

import utils
from dataset import get_dataloaders
from models.ae import FrameAutoencoder
from models.transformer import MusicTransformerClassifier, EndToEndMusicTransformer
from models.transformer_attn import TransformerSelfAttention
from models.cnn import CNNBaseline
from trainers.ae_trainer import train_autoencoder_epoch

def main():
    parser = argparse.ArgumentParser(description="Music Genre Classification")
    parser.add_argument("--mode", type=str, required=True, choices=["pretrain_ae", "train_transformer", "train_knn", "train_transformer_attn", "train_cnn"], help="Mode: pretrain_ae, train_transformer, train_knn, train_transformer_attn, or train_cnn")
    parser.add_argument("--data_root", type=str, default='./data/Data/genres_original', help="Path to dataset")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--ae_path", type=str, default="ae_pretrained.pth", help="Path to pretrained AE weights")
    parser.add_argument("--save_path", type=str, default="best_model.pth", help="Path to save best model")
    parser.add_argument("--n_neighbors", type=int, default=5, help="Number of neighbors for K-NN")
    parser.add_argument("--gpu_id", type=int, default=None, help="GPU ID to use (e.g., 0, 1). Default is None (use first available or CPU)")
    
    args = parser.parse_args()
    
    utils.set_seed(42)
    device = utils.get_device(args.gpu_id)
    print(f"Using device: {device}")
    
    if not os.path.exists(args.data_root):
        print(f"Data directory not found at {args.data_root}. Please download GTZAN dataset first.")
        return

    train_loader, val_loader, test_loader = get_dataloaders(args.data_root, batch_size=args.batch_size)
    
    # Helper: class names from dataset
    base_dataset = getattr(train_loader.dataset, "dataset", train_loader.dataset)
    class_names = getattr(base_dataset, "genres", [str(i) for i in range(10)])

    if args.mode == "pretrain_ae":
        print("=== Pretraining Autoencoder ===")
        ae = FrameAutoencoder(input_dim=128, latent_dim=64).to(device)
        optimizer = torch.optim.Adam(ae.parameters(), lr=1e-3)  # AE typically uses higher LR
        criterion = nn.MSELoss()
        for epoch in range(args.epochs):
            loss = train_autoencoder_epoch(ae, train_loader, device, optimizer, criterion)
            print(f"Epoch {epoch+1}/{args.epochs}, Loss: {loss:.4f}")
        torch.save(ae.state_dict(), args.ae_path)
        print(f"Autoencoder saved to {args.ae_path}")
        return

    def train_and_report(model, optimizer, criterion, name: str):
        best_val_acc = 0.0
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

        for epoch in range(args.epochs):
            train_loss, train_acc = utils.train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_acc = utils.evaluate(model, val_loader, criterion, device)
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            print(f"{name} Epoch {epoch+1}/{args.epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}%")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                utils.save_checkpoint(args.save_path, model, optimizer, epoch, val_acc=val_acc)
                print(f"  --> New best {name} saved! (Val Acc: {val_acc*100:.2f}%)")

        curves_path = os.path.splitext(args.save_path)[0] + f"_{name}_curves.png"
        utils.plot_learning_curves(history, curves_path)

        print(f"Loading best {name} model for testing...")
        utils.load_checkpoint(args.save_path, model)
        test_loss, test_acc = utils.evaluate(model, test_loader, criterion, device)
        print(f"{name} Final Test Accuracy: {test_acc*100:.2f}%")

        y_true, y_pred = utils.collect_preds(model, test_loader, device)
        cm_path = os.path.splitext(args.save_path)[0] + f"_{name}_confusion.png"
        utils.plot_confusion(y_true, y_pred, class_names, cm_path)

    if args.mode == "train_transformer":
        print("=== Training Transformer Classifier (AE + Transformer) ===")
        ae = FrameAutoencoder(input_dim=128, latent_dim=64).to(device)
        if os.path.exists(args.ae_path):
            ae.load_state_dict(torch.load(args.ae_path, map_location=device))
            print(f"Loaded AE weights from {args.ae_path}")
        else:
            print(f"Warning: AE weights not found at {args.ae_path}. Using random weights.")
        for p in ae.parameters():
            p.requires_grad = False
        transformer = MusicTransformerClassifier(latent_dim=64, n_classes=len(class_names)).to(device)
        model = EndToEndMusicTransformer(ae, transformer).to(device)
        optimizer = torch.optim.Adam(model.transformer.parameters(), lr=args.lr)
        criterion = nn.CrossEntropyLoss()
        train_and_report(model, optimizer, criterion, "transformer")

    elif args.mode == "train_transformer_attn":
        print("=== Training Transformer + Self-Attention Pooling ===")
        model = TransformerSelfAttention(input_dim=128, d_model=64, n_classes=len(class_names)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        criterion = nn.CrossEntropyLoss()
        train_and_report(model, optimizer, criterion, "transformer_attn")

    elif args.mode == "train_cnn":
        print("=== Training CNN Baseline ===")
        model = CNNBaseline(n_mels=128, n_classes=len(class_names)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        criterion = nn.CrossEntropyLoss()
        train_and_report(model, optimizer, criterion, "cnn")

    elif args.mode == "train_knn":
        print("K-NN mode still delegates to trainer; no curves/confusion here.")
        from trainers import knn_trainer
        knn_trainer.train(args, train_loader, val_loader, test_loader, device)

if __name__ == "__main__":
    main()

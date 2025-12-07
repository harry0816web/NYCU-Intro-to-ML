import argparse
import os
import utils
from dataset import get_dataloaders
from trainers import ae_trainer, transformer_trainer, knn_trainer, transformer_attn_trainer, cnn_trainer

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
    
    if args.mode == "pretrain_ae":
        ae_trainer.train(args, train_loader, device)
        
    elif args.mode == "train_transformer":
        transformer_trainer.train(args, train_loader, val_loader, test_loader, device)

    elif args.mode == "train_knn":
        knn_trainer.train(args, train_loader, val_loader, test_loader, device)

    elif args.mode == "train_transformer_attn":
        transformer_attn_trainer.train(args, train_loader, val_loader, test_loader, device)
    
    elif args.mode == "train_cnn":
        cnn_trainer.train(args, train_loader, val_loader, test_loader, device)

if __name__ == "__main__":
    main()

import argparse
import os
import torch
import torch.nn as nn
from dataset import get_dataloaders
from models.ae_transformer import FrameAutoencoder, MusicTransformerClassifier, EndToEndMusicTransformer
from trainers.ae_pretrainer import train_autoencoder_epoch
import utils

def main():
    parser = argparse.ArgumentParser(description="Music Genre Classification")
    parser.add_argument("--mode", type=str, required=True, choices=["pretrain_ae", "train_classifier"], help="Mode: pretrain_ae or train_classifier")
    parser.add_argument("--data_root", type=str, default='./data/Data/genres_original', help="Path to dataset")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--ae_path", type=str, default="ae_pretrained.pth", help="Path to pretrained AE weights")
    parser.add_argument("--save_path", type=str, default="best_model.pth", help="Path to save best model")
    
    args = parser.parse_args()
    
    utils.set_seed(42)
    device = utils.get_device()
    print(f"Using device: {device}")
    
    if not os.path.exists(args.data_root):
        print(f"Data directory not found at {args.data_root}. Please download GTZAN dataset first.")
        return

    train_loader, val_loader, test_loader = get_dataloaders(args.data_root, batch_size=args.batch_size)
    
    if args.mode == "pretrain_ae":
        print("=== Pretraining Autoencoder ===")
        ae = FrameAutoencoder(input_dim=128, latent_dim=64).to(device)
        optimizer = torch.optim.Adam(ae.parameters(), lr=1e-3) # AE usually needs higher LR
        criterion = nn.MSELoss()
        
        for epoch in range(args.epochs):
            loss = train_autoencoder_epoch(ae, train_loader, device, optimizer, criterion)
            print(f"Epoch {epoch+1}/{args.epochs}, Loss: {loss:.4f}")
            
        torch.save(ae.state_dict(), args.ae_path)
        print(f"Autoencoder saved to {args.ae_path}")
        
    elif args.mode == "train_classifier":
        print("=== Training Transformer Classifier ===")
        # Load AE
        ae = FrameAutoencoder(input_dim=128, latent_dim=64).to(device)
        if os.path.exists(args.ae_path):
            ae.load_state_dict(torch.load(args.ae_path, map_location=device))
            print(f"Loaded AE weights from {args.ae_path}")
        else:
            print(f"Warning: AE weights not found at {args.ae_path}. Using random weights (not recommended).")
        
        # Freeze AE
        for p in ae.parameters():
            p.requires_grad = False
            
        # Init Transformer
        transformer = MusicTransformerClassifier(latent_dim=64, n_classes=10).to(device)
        
        # Wrap into End-to-End model
        model = EndToEndMusicTransformer(ae, transformer).to(device)
        
        optimizer = torch.optim.Adam(model.transformer.parameters(), lr=args.lr)
        criterion = nn.CrossEntropyLoss()
        
        best_val_acc = 0.0
        
        for epoch in range(args.epochs):
            train_loss, train_acc = utils.train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_acc = utils.evaluate(model, val_loader, criterion, device)
            
            print(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}%")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                utils.save_checkpoint(args.save_path, model, optimizer, epoch, val_acc=val_acc)
                print(f"  --> New best model saved! (Val Acc: {val_acc*100:.2f}%)")
                
        # Final Test
        print("Loading best model for testing...")
        checkpoint = utils.load_checkpoint(args.save_path, model)
        print(f"Loaded model from epoch {checkpoint['epoch']} with Val Acc: {checkpoint.get('val_acc', 0)*100:.2f}%")
        
        test_loss, test_acc = utils.evaluate(model, test_loader, criterion, device)
        print(f"Final Test Accuracy: {test_acc*100:.2f}%")

if __name__ == "__main__":
    main()

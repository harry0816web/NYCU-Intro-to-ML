import os
import torch
import torch.nn as nn
from models.ae import FrameAutoencoder
from models.transformer import MusicTransformerClassifier, EndToEndMusicTransformer
import utils

def train(args, train_loader, val_loader, test_loader, device):
    print("=== Training Transformer Classifier (AE + Transformer) ===")
    ae = FrameAutoencoder(input_dim=128, latent_dim=64).to(device)
    if os.path.exists(args.ae_path):
        ae.load_state_dict(torch.load(args.ae_path, map_location=device))
        print(f"Loaded AE weights from {args.ae_path}")
    else:
        print(f"Warning: AE weights not found at {args.ae_path}. Using random weights.")
    
    for p in ae.parameters():
        p.requires_grad = False
        
    transformer = MusicTransformerClassifier(latent_dim=64, n_classes=10).to(device)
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
            
    print("Loading best model for testing...")
    checkpoint = utils.load_checkpoint(args.save_path, model)
    test_loss, test_acc = utils.evaluate(model, test_loader, criterion, device)
    print(f"Final Test Accuracy: {test_acc*100:.2f}%")

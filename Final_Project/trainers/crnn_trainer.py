# trainers/crnn_trainer.py
import torch
import torch.nn as nn
from models.crnn import CRNN, CRNNWithGRU
import utils


def train(args, train_loader, val_loader, test_loader, device):
    """
    Train CRNN model for music genre classification.
    
    Args:
        args: Command line arguments containing:
            - epochs: Number of training epochs
            - lr: Learning rate
            - save_path: Path to save best model
            - use_gru: Whether to use GRU instead of LSTM (optional)
            - use_attention: Whether to use attention mechanism (optional)
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        device: Device to train on (cuda/cpu)
    """
    print("=== Training CRNN (CNN + LSTM) Classifier ===")
    
    # Get model hyperparameters from args (with defaults)
    n_mels = getattr(args, 'n_mels', 128)
    n_classes = getattr(args, 'n_classes', 10)
    lstm_hidden = getattr(args, 'lstm_hidden', 32)  # Reduced from 48
    lstm_layers = getattr(args, 'lstm_layers', 2)
    dropout = getattr(args, 'dropout', 0.3)
    use_gru = getattr(args, 'use_gru', False)
    use_attention = getattr(args, 'use_attention', True)
    
    # Initialize model
    if use_gru:
        print("Using GRU variant")
        model = CRNNWithGRU(
            n_mels=n_mels,
            n_classes=n_classes,
            gru_hidden=lstm_hidden,
            gru_layers=lstm_layers,
            dropout=dropout,
            bidirectional=True,
            use_attention=use_attention
        ).to(device)
    else:
        print("Using LSTM variant")
        model = CRNN(
            n_mels=n_mels,
            n_classes=n_classes,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            dropout=dropout,
            bidirectional=True,
            use_attention=use_attention
        ).to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model Parameters: {total_params:,} (Trainable: {trainable_params:,})")
    print(f"Attention: {'Enabled' if use_attention else 'Disabled'}")
    
    # Optimizer and loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=True
    )
    
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0.0
    patience_counter = 0
    early_stop_patience = 15
    
    for epoch in range(args.epochs):
        # Training
        train_loss, train_acc = utils.train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        
        # Validation
        val_loss, val_acc = utils.evaluate(
            model, val_loader, criterion, device
        )
        
        # Update learning rate based on validation accuracy
        scheduler.step(val_acc)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}% | "
              f"LR: {current_lr:.2e}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            utils.save_checkpoint(
                args.save_path, model, optimizer, epoch, val_acc=val_acc
            )
            print(f"  --> New best model saved! (Val Acc: {val_acc*100:.2f}%)")
        else:
            patience_counter += 1
            
        # Early stopping
        if patience_counter >= early_stop_patience:
            print(f"Early stopping triggered after {epoch+1} epochs")
            break
    
    # Load best model for testing
    print("\nLoading best model for testing...")
    checkpoint = utils.load_checkpoint(args.save_path, model, map_location=device)
    
    test_loss, test_acc = utils.evaluate(model, test_loader, criterion, device)
    print(f"Final Test Accuracy: {test_acc*100:.2f}%")
    
    return model, test_acc


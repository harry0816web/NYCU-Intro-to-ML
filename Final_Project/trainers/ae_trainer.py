import torch
import torch.nn as nn
import torch.optim as optim
import os
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import matplotlib.pyplot as plt
from tqdm import tqdm
import seaborn as sns
from models.ae import FrameAutoencoder

# plotting section
def plot_loss_curve(history, save_path):
    plt.figure(figsize=(10, 5))
    plt.plot(history['train_loss'], label='Train Loss', color='tab:red', linestyle='--')
    plt.plot(history['val_loss'], label='Val Loss', color='tab:orange')
    plt.title('Autoencoder Reconstruction Loss (MSE)')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    print(f"📉 Loss curve saved to {save_path}")

def plot_accuracy_curve(history, save_path):
    plt.figure(figsize=(10, 5))
    plt.plot(history['val_acc'], label='Val Accuracy', color='tab:blue', linewidth=2)
    plt.title('Latent Space Classification Accuracy (k-NN)')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    print(f"📈 Accuracy curve saved to {save_path}")

def plot_confusion_matrix_heatmap(y_true, y_pred, classes, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix (Best Model)')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"📊 Confusion matrix saved to {save_path}")

# autoencoder training section
def run_ae_epoch(model, loader, device, criterion, optimizer=None):
    """
    Handles both training and validation steps to avoid code duplication.
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    
    total_loss = 0
    
    with torch.set_grad_enabled(is_train):
        # Using tqdm only for training to reduce log clutter
        iterator = tqdm(loader, desc="AE Train", leave=False) if is_train else loader
        
        for batch, _ in iterator:
            batch = batch.to(device)
            B, T, F = batch.shape
            x = batch.reshape(B*T, F)
            
            # Forward Pass
            recon, _ = model(x)
            loss = criterion(recon, x)
            
            # Backward Pass
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            total_loss += loss.item()
            
    return total_loss / len(loader)

# knn section
def generate_embeddings(loader, ae_model, device):
    """Same as before, but without tqdm for cleaner epoch logs"""
    ae_model.eval()
    embeddings, labels_list = [], []
    with torch.no_grad():
        for batch, labels in loader:
            batch = batch.to(device)
            B, T, F = batch.shape
            x_flat = batch.reshape(B*T, F)
            
            z_flat = ae_model.encode(x_flat)
            z_pooled = z_flat.reshape(B, T, -1).mean(dim=1) 
            
            embeddings.append(z_pooled.cpu().numpy())
            labels_list.append(labels.numpy())
    return np.concatenate(embeddings), np.concatenate(labels_list)

def measure_latent_quality(model, train_loader, val_loader, device, k=5):
    """
    Extracts features and fits a quick k-NN to check accuracy.
    """
    X_train, y_train = generate_embeddings(train_loader, model, device)
    X_val, y_val = generate_embeddings(val_loader, model, device)
    
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    
    y_pred = knn.predict(X_val)
    val_acc = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred, average='weighted')
    return val_acc, f1, y_val, y_pred

# main training function
def train_autoencoder(args, train_loader, val_loader, device):
    print("=== Pretraining Autoencoder ===")
    ae = FrameAutoencoder(input_dim=128, latent_dim=64).to(device)
    optimizer = optim.Adam(ae.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_val_acc = 0.0
    
    # We need class names for the confusion matrix
    # Assuming GTZAN classes; otherwise extract from dataset
    class_names = ['blues', 'classical', 'country', 'disco', 'hiphop', 
                   'jazz', 'metal', 'pop', 'reggae', 'rock']

    for epoch in range(args.epochs):
        # A. Training
        train_loss = run_ae_epoch(ae, train_loader, device, criterion, optimizer)
        
        # B. Validation (Reconstruction)
        val_loss = run_ae_epoch(ae, val_loader, device, criterion, optimizer=None)
        
        # C. Validation (Classification Check)
        # We perform the check to get current accuracy
        current_acc, current_f1, _, _ = measure_latent_quality(ae, train_loader, val_loader, device, k=args.n_neighbors)
        
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(current_acc)
        history["val_f1"].append(current_f1)
        
        print(f"Epoch {epoch+1}/{args.epochs} | Recon Loss: {val_loss:.4f} | 🧠 k-NN Acc: {current_acc*100:.2f}% | 🧠 k-NN F1: {current_f1*100:.2f}%")
        
        # Save Best Model based on Accuracy
        if current_acc > best_val_acc:
            best_val_acc = current_acc
            torch.save(ae.state_dict(), args.ae_path)
            print(f"   --> New best model saved! (Acc: {best_val_acc*100:.2f}%)")

    # --- Post-Training Plotting ---
    base_name = os.path.splitext(args.ae_path)[0]
    
    # 1. Plot Loss
    plot_loss_curve(history, base_name + "_loss.png")
    
    # 2. Plot Accuracy
    plot_accuracy_curve(history, base_name + "_accuracy.png")
    
    # 3. Plot Confusion Matrix (using the BEST saved model)
    print("Generating final Confusion Matrix with best weights...")
    ae.load_state_dict(torch.load(args.ae_path)) # Reload best weights
    
    # Get predictions one last time
    _, _, y_true, y_pred = measure_latent_quality(ae, train_loader, val_loader, device, k=args.n_neighbors)
    
    plot_confusion_matrix_heatmap(y_true, y_pred, class_names, base_name + "_confusion.png")
    
    print("=== Training & Plotting Complete ===")
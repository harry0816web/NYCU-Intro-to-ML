import torch
import torch.nn as nn
from tqdm import tqdm

def train_autoencoder(model, train_loader, device, epochs=10, lr=1e-3):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    print("Starting Autoencoder Pretraining...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch, _ in tqdm(train_loader, desc=f"AE Epoch {epoch+1}/{epochs}"):
            batch = batch.to(device)
            # batch: [B, T, F]
            B, T, F = batch.shape
            x = batch.reshape(B*T, F)
            
            recon, z = model(x)
            loss = criterion(recon, x)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        print(f"AE Epoch {epoch+1}, Loss: {avg_loss:.4f}")
    
    return model

def train_classifier(ae_model, clf_model, train_loader, val_loader, device, epochs=20, lr=1e-4, save_path="best_classifier.pth"):
    ae_model.eval() # Keep AE frozen or in eval mode
    clf_model.to(device)
    
    # Freeze AE parameters initially
    for p in ae_model.parameters():
        p.requires_grad = False
        
    optimizer = torch.optim.Adam(clf_model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0.0
    
    print("Starting Classifier Training...")
    for epoch in range(epochs):
        clf_model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch, labels in tqdm(train_loader, desc=f"CLF Epoch {epoch+1}/{epochs}"):
            batch = batch.to(device)
            labels = labels.to(device)
            
            B, T, F = batch.shape
            x_flat = batch.reshape(B*T, F)
            
            with torch.no_grad():
                z_flat = ae_model.encode(x_flat)
            
            z_seq = z_flat.reshape(B, T, -1) # [B, T, latent_dim]
            
            logits = clf_model(z_seq)
            loss = criterion(logits, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(logits.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        train_acc = 100 * correct / total
        val_acc = evaluate(ae_model, clf_model, val_loader, device)
        
        print(f"CLF Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}, Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(clf_model.state_dict(), save_path)
            print(f"  --> New best model saved! (Val Acc: {val_acc:.2f}%)")

def evaluate(ae_model, clf_model, loader, device):
    ae_model.eval()
    clf_model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch, labels in loader:
            batch = batch.to(device)
            labels = labels.to(device)
            
            B, T, F = batch.shape
            x_flat = batch.reshape(B*T, F)
            z_flat = ae_model.encode(x_flat)
            z_seq = z_flat.reshape(B, T, -1)
            
            logits = clf_model(z_seq)
            _, predicted = torch.max(logits.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    return 100 * correct / total

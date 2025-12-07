import torch
import torch.nn as nn
from tqdm import tqdm
from models.ae import FrameAutoencoder

def train_autoencoder_one_epoch_only(model, train_loader, device, optimizer, criterion):
    model.train()
    total_loss = 0
    for batch, _ in tqdm(train_loader, desc="AE Training"):
        batch = batch.to(device)  # [Batch, Time, 128]
        # batch: [B, T, F]
        B, T, F = batch.shape
        x = batch.reshape(B*T, F)  # Flatten to [B*T, F]
        
        recon, z = model(x)
        loss = criterion(recon, x)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(train_loader)

def train_autoencoder(args, train_loader, device):
    print("=== Pretraining Autoencoder ===")
    ae = FrameAutoencoder(input_dim=128, latent_dim=64).to(device)
    optimizer = torch.optim.Adam(ae.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    for epoch in range(args.epochs):
        loss = train_autoencoder_one_epoch_only(ae, train_loader, device, optimizer, criterion)
        print(f"Epoch {epoch+1}/{args.epochs}, Loss: {loss:.4f}")
        
    torch.save(ae.state_dict(), args.ae_path)
    print(f"Autoencoder saved to {args.ae_path}")

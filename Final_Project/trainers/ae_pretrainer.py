import torch
import torch.nn as nn
from tqdm import tqdm

def train_autoencoder_epoch(model, train_loader, device, optimizer, criterion):
    model.train()
    total_loss = 0
    for batch, _ in tqdm(train_loader, desc="AE Training"):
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
        
    return total_loss / len(train_loader)

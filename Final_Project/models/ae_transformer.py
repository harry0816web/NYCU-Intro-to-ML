import torch
import torch.nn as nn
import math

class FrameAutoencoder(nn.Module):
    def __init__(self, input_dim=128, latent_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )
        
    def encode(self, x):
        return self.encoder(x)
    
    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)  # [max_len, d_model]
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe.unsqueeze(0)  # [1, max_len, d_model]
    
    def forward(self, x):
        # x: [B, T, D]
        T = x.size(1)
        return x + self.pe[:, :T, :].to(x.device)

class MusicTransformerClassifier(nn.Module):
    def __init__(self, latent_dim=64, n_classes=10, n_heads=4, num_layers=4, dim_feedforward=256, max_len=500):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, latent_dim))
        self.pos_encoder = PositionalEncoding(latent_dim, max_len=max_len+1)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(latent_dim, n_classes)
    
    def forward(self, z_seq):
        # z_seq: [B, T, D]
        B, T, D = z_seq.shape
        cls = self.cls_token.expand(B, -1, -1)  # [B, 1, D]
        x = torch.cat([cls, z_seq], dim=1)      # [B, T+1, D]
        x = self.pos_encoder(x)
        x = self.transformer(x)                 # [B, T+1, D]
        cls_out = x[:, 0, :]                    # [B, D]
        logits = self.fc_out(cls_out)           # [B, n_classes]
        return logits

class EndToEndMusicTransformer(nn.Module):
    def __init__(self, ae_model, transformer_model):
        super().__init__()
        self.ae = ae_model
        self.transformer = transformer_model
    
    def forward(self, x):
        # x: [B, T, F]
        B, T, F = x.shape
        x_flat = x.reshape(B*T, F)
        with torch.no_grad(): # Assuming AE is frozen during classifier training
            z_flat = self.ae.encode(x_flat)
        z_seq = z_flat.reshape(B, T, -1)
        logits = self.transformer(z_seq)
        return logits

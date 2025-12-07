import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe.unsqueeze(0)
    
    def forward(self, x):
        # x: [B, T, D]
        T = x.size(1)
        return x + self.pe[:, :T, :].to(x.device)

class SelfAttentionPooling(nn.Module):
    """
    Implementation of Self-Attention Pooling (often called Attention Pooling or Weighted Pooling).
    Computes a weighted average of the sequence elements, where weights are learned.
    """
    def __init__(self, input_dim):
        super().__init__()
        # A simple linear layer to compute attention scores
        self.attention_weights = nn.Linear(input_dim, 1)
        
    def forward(self, x):
        # x: [B, T, D]
        
        # Compute attention scores: [B, T, 1]
        scores = self.attention_weights(x)
        
        # Normalize scores across time dimension: [B, T, 1]
        weights = F.softmax(scores, dim=1)
        
        # Weighted sum: [B, D]
        # sum( [B, T, D] * [B, T, 1] ) -> [B, D]
        pooled = torch.sum(x * weights, dim=1)
        
        return pooled

class TransformerSelfAttention(nn.Module):
    def __init__(self, input_dim=128, d_model=64, n_classes=10, n_heads=4, num_layers=4, dim_feedforward=256, max_len=500):
        super().__init__()
        
        # Project input features (n_mels) to Transformer dimension (d_model)
        self.input_proj = nn.Linear(input_dim, d_model)
        
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_len)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Replace [CLS] token with Self-Attention Pooling
        self.attention_pooling = SelfAttentionPooling(d_model)
        
        self.fc_out = nn.Linear(d_model, n_classes)
    
    def forward(self, x):
        # x: [B, T, F] (Mel Spectrograms)
        
        # 1. Projection
        x = self.input_proj(x) # [B, T, D]
        
        # 2. Positional Encoding
        x = self.pos_encoder(x)
        
        # 3. Transformer Encoder
        x = self.transformer(x) # [B, T, D]
        
        # 4. Self-Attention Pooling
        x = self.attention_pooling(x) # [B, D]
        
        # 5. Classification
        logits = self.fc_out(x) # [B, n_classes]
        
        return logits

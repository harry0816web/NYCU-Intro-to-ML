# models/crnn.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """Attention mechanism to weight LSTM outputs across time steps."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False)
        )
    
    def forward(self, lstm_out):
        # lstm_out: [B, T, H]
        attn_weights = self.attention(lstm_out)  # [B, T, 1]
        attn_weights = F.softmax(attn_weights, dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)  # [B, H]
        return context, attn_weights.squeeze(-1)


class CRNN(nn.Module):
    """
    CRNN for Music Genre Classification.
    Input: [B, T, n_mels] from dataset.py
    Output: [B, n_classes]
    """
    def __init__(
        self, 
        n_mels: int = 128, 
        n_classes: int = 10,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        use_attention: bool = True
    ):
        super().__init__()
        self.n_mels = n_mels
        self.use_attention = use_attention
        
        # CNN Feature Extractor (similar to CNNBaseline)
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # Pool freq only, keep time
            nn.Dropout(0.2),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # Pool freq only, keep time
            nn.Dropout(0.3),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # Pool freq only, keep time
            nn.Dropout(0.3),
        )
        
        # After 3 pools of (2,1): n_mels // 8 = 128 // 8 = 16
        cnn_out_freq = n_mels // 8
        cnn_out_channels = 128
        lstm_input_size = cnn_out_channels * cnn_out_freq  # 128 * 16 = 2048
        
        # Projection layer to reduce parameters
        # 2048 -> 40 -> 40 (Two layers as requested)
        self.projection = nn.Sequential(
            nn.Linear(lstm_input_size, 40),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(40, 40)
        )
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=40,  # Matches projection output
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        lstm_out_dim = lstm_hidden * 2 if bidirectional else lstm_hidden
        
        # Attention (optional)
        if use_attention:
            self.attention = Attention(lstm_out_dim)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(64, n_classes),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, n_mels] -> [B, 1, n_mels, T]
        if x.dim() != 3:
            raise ValueError(f"Expected input shape [B, T, n_mels], got {x.shape}")
        
        x = x.permute(0, 2, 1).unsqueeze(1)  # [B, 1, n_mels, T]
        
        # CNN: [B, 1, n_mels, T] -> [B, C, F', T]
        x = self.features(x)
        
        B, C, F, T = x.shape
        # Reshape for LSTM: [B, T, C*F]
        x = x.permute(0, 3, 1, 2).contiguous()  # [B, T, C, F]
        x = x.view(B, T, C * F)
        
        # Projection
        x = self.projection(x)
        
        # LSTM: [B, T, Features] -> [B, T, H]
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Aggregate
        if self.use_attention:
            context, _ = self.attention(lstm_out)
        else:
            if self.lstm.bidirectional:
                h_forward = h_n[-2, :, :]
                h_backward = h_n[-1, :, :]
                context = torch.cat([h_forward, h_backward], dim=1)
            else:
                context = h_n[-1, :, :]
        
        return self.classifier(context)


class CRNNWithGRU(nn.Module):
    """CRNN variant using GRU instead of LSTM."""
    def __init__(
        self, 
        n_mels: int = 128, 
        n_classes: int = 10,
        gru_hidden: int = 256,
        gru_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        use_attention: bool = True
    ):
        super().__init__()
        self.n_mels = n_mels
        self.use_attention = use_attention
        
        # CNN Feature Extractor
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Dropout(0.2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Dropout(0.3),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Dropout(0.3),
        )
        
        cnn_out_freq = n_mels // 8
        gru_input_size = 128 * cnn_out_freq
        
        # Projection layer
        # 2048 -> 40 -> 40
        self.projection = nn.Sequential(
            nn.Linear(gru_input_size, 40),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(40, 40)
        )
        
        self.gru = nn.GRU(
            input_size=40,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        gru_out_dim = gru_hidden * 2 if bidirectional else gru_hidden
        
        if use_attention:
            self.attention = Attention(gru_out_dim)
        
        self.classifier = nn.Sequential(
            nn.Linear(gru_out_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(64, n_classes),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"Expected input shape [B, T, n_mels], got {x.shape}")
        
        x = x.permute(0, 2, 1).unsqueeze(1)
        x = self.features(x)
        
        B, C, F, T = x.shape
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.view(B, T, C * F)
        
        x = self.projection(x)
        
        gru_out, h_n = self.gru(x)
        
        if self.use_attention:
            context, _ = self.attention(gru_out)
        else:
            if self.gru.bidirectional:
                h_forward = h_n[-2, :, :]
                h_backward = h_n[-1, :, :]
                context = torch.cat([h_forward, h_backward], dim=1)
            else:
                context = h_n[-1, :, :]
        
        return self.classifier(context)

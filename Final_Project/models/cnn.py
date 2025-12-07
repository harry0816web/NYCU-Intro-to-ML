import torch
import torch.nn as nn


class CNNBaseline(nn.Module):
    """
    2D CNN for Mel-spectrogram inputs shaped [B, T, n_mels].
    Converts to [B, 1, n_mels, T] internally.
    """
    def __init__(self, n_mels: int = 128, n_classes: int = 10):
        super().__init__()
        self.n_mels = n_mels
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.3),

            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(192, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, n_mels] -> [B, 1, n_mels, T]
        if x.dim() != 3:
            raise ValueError(f"Expected input shape [B, T, n_mels], got {x.shape}")
        x = x.permute(0, 2, 1).unsqueeze(1)
        x = self.features(x)
        return self.classifier(x)

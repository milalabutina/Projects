import tensorflow
import torch
import torch.nn as nn
class Conv1dAutoencoder(nn.Module):
    def __init__(self, window_size):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.MaxPool1d(kernel_size=2)
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(64, 32, kernel_size=2, stride=2),
            nn.ReLU(),

            nn.ConvTranspose1d(32, 16, kernel_size=2, stride=2),
            nn.ReLU(),

            nn.Conv1d(16, 1, kernel_size=3, padding=1)
        )

    def forward(self, x):
        # x shape: (batch, window_size)
        x = x.unsqueeze(1)          # -> (batch, 1, window_size)

        z = self.encoder(x)
        out = self.decoder(z)

        out = out.squeeze(1)        # -> (batch, window_size)
        return out


learning_rate = 1e-3
batch_size = 128
num_epochs = 10
criterion = nn.MSELoss()
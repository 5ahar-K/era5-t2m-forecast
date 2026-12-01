import torch
from torch import nn

class SimpleCNN(nn.Module):
    def __init__(self, in_ch=9, hidden=64, n_layers=5):
        super().__init__()
        layers = []
        layers.append(nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1))
        layers.append(nn.ReLU())
        for _ in range(n_layers - 1):
            layers.append(nn.Conv2d(hidden, hidden, kernel_size=3, padding=1))
            layers.append(nn.ReLU())
        layers.append(nn.Conv2d(hidden, 1, kernel_size=1)) #no ReLU: anomalies can be negative
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)



if __name__ == "__main__":
    model = SimpleCNN()
    x = torch.randn(8, 9, 24, 37)          # e.g. 8 samples, 9 channels, 24x37 grid
    y = model(x)
    print("output shape:", y.shape)
    print("parameters:", sum(p.numel() for p in model.parameters()))

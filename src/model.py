import torch
import torch.nn as nn


class SimpleNet(nn.Module):
    def __init__(self, input_dim: int = 2):
        super(SimpleNet, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


def get_device():
    """Return CUDA device if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_model(input_dim: int = 2):
    """Create model and move it to the correct device."""
    device = get_device()
    model = SimpleNet(input_dim=input_dim)
    model.to(device)
    return model

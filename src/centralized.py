import json
import torch
import torch.nn as nn
import torch.optim as optim

from src.data import generate_synthetic_data, get_dataloader
from src.model import create_model, get_device


def train_centralized(
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 0.01,
):
    device = get_device()

    # Load data
    _, centralized_dataset = generate_synthetic_data()
    dataloader = get_dataloader(centralized_dataset, batch_size=batch_size)

    # Model, loss, optimizer
    model = create_model()
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"Training on device: {device}")

    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0

        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * x.size(0)
            preds = (outputs >= 0.5).float()
            correct += (preds == y).sum().item()
            total += y.size(0)

        avg_loss = epoch_loss / total
        accuracy = correct / total

        history.append((epoch, avg_loss, accuracy))

        print(
            f"Epoch {epoch:02d} | "
            f"Loss: {avg_loss:.4f} | "
            f"Accuracy: {accuracy:.4f}"
        )

    return history


if __name__ == "__main__":
    history = train_centralized()
    with open("results/centralized_metrics.json", "w") as f:
        json.dump(history, f)

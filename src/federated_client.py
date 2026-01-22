import flwr as fl
import torch
import torch.nn as nn
import torch.optim as optim

from src.data import get_dataloader
from src.model import create_model, get_device


class FlowerClient(fl.client.NumPyClient):
    def __init__(self, dataset, input_dim=2):
        self.device = get_device()
        self.model = create_model(input_dim)
        self.dataset = dataset
        self.criterion = nn.BCELoss()

    def get_parameters(self, config):
        return [val.cpu().numpy() for val in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {
            k: torch.tensor(v).to(self.device) for k, v in params_dict
        }
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        self.model.train()
        optimizer = optim.Adam(self.model.parameters(), lr=0.01)
        dataloader = get_dataloader(self.dataset, batch_size=32)

        for _ in range(1):  # local epochs
            for x, y in dataloader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                loss = self.criterion(self.model(x), y)
                loss.backward()
                optimizer.step()

        return self.get_parameters(config), len(self.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()

        dataloader = get_dataloader(self.dataset, batch_size=32, shuffle=False)
        loss, correct, total = 0.0, 0, 0

        with torch.no_grad():
            for x, y in dataloader:
                x, y = x.to(self.device), y.to(self.device)
                outputs = self.model(x)
                loss += self.criterion(outputs, y).item() * x.size(0)
                preds = (outputs >= 0.5).float()
                correct += (preds == y).sum().item()
                total += y.size(0)

        return loss / total, total, {"accuracy": correct / total}

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset


def generate_synthetic_data(
    num_clients: int = 10,
    samples_per_client: int = 200,
    input_dim: int = 2,
    non_iid: bool = True,
    seed: int = 42,
):
    """
    Generate synthetic (possibly non-IID) data for federated learning.

    Returns:
        client_datasets: dict(client_id -> TensorDataset)
        centralized_dataset: TensorDataset (all data combined)
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    client_datasets = {}

    all_x = []
    all_y = []

    for client_id in range(num_clients):
        # Non-IID: each client has shifted data distribution
        mean_shift = client_id if non_iid else 0.0

        x = np.random.normal(
            loc=mean_shift,
            scale=1.0,
            size=(samples_per_client, input_dim),
        )

        # Binary classification rule
        y = (x.sum(axis=1) > mean_shift).astype(np.float32)

        x_tensor = torch.tensor(x, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

        dataset = TensorDataset(x_tensor, y_tensor)
        client_datasets[f"client_{client_id}"] = dataset

        all_x.append(x_tensor)
        all_y.append(y_tensor)

    centralized_x = torch.cat(all_x, dim=0)
    centralized_y = torch.cat(all_y, dim=0)
    centralized_dataset = TensorDataset(centralized_x, centralized_y)

    return client_datasets, centralized_dataset


def get_dataloader(dataset, batch_size=32, shuffle=True):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

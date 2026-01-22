# Federated Learning Simulation Platform

A Python-based federated learning simulation platform that compares centralized and federated learning approaches using synthetic data. This project implements Federated Averaging (FedAvg) using the Flower framework and PyTorch.

## Overview

This project demonstrates the differences between centralized and federated learning approaches, particularly under non-IID (non-independent and identically distributed) data conditions. It simulates a federated learning scenario with multiple clients and compares the performance against a centralized training baseline.

## Features

- **Federated Learning Implementation**: Uses Flower (flwr) framework with FedAvg strategy
- **Centralized Training Baseline**: Provides a comparison baseline for federated learning performance
- **Synthetic Data Generation**: Creates non-IID data distributions across multiple clients
- **Neural Network Model**: Simple feedforward network for binary classification
- **Performance Visualization**: Generates comparison plots between centralized and federated approaches
- **Jupyter Notebook Support**: Interactive notebook for experimentation and analysis

## Project Structure

```
FL/
├── src/
│   ├── __init__.py
│   ├── model.py              # Neural network model definition
│   ├── data.py               # Synthetic data generation
│   ├── federated_client.py   # Flower client implementation
│   ├── federated_server.py   # Flower server and simulation setup
│   ├── centralized.py        # Centralized training implementation
│   ├── plot_results.py       # Visualization utilities
│   └── utils.py              # Utility functions
├── notebooks/
│   └── Federated.ipynb       # Jupyter notebook for analysis
├── results/
│   ├── centralized_metrics.json
│   ├── federated_metrics.json
│   └── plots/
│       └── accuracy_comparison.png
└── README.md
```

## Requirements

- Python 3.7+
- PyTorch
- Flower (flwr)
- NumPy
- Matplotlib
- Jupyter (optional, for notebook)

## Installation

1. Clone or navigate to the project directory:
```bash
cd FL
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
```

3. Activate the virtual environment:
   - On Windows:
     ```bash
     venv\Scripts\activate
     ```
   - On Linux/Mac:
     ```bash
     source venv/bin/activate
     ```

4. Install dependencies:
```bash
pip install torch flwr numpy matplotlib jupyter
```

## Usage

### Running Federated Learning Simulation

To run the federated learning simulation:

```bash
python -m src.federated_server
```

This will:
- Generate synthetic data for 10 clients
- Run 20 federated learning rounds using FedAvg
- Save metrics to `results/federated_metrics.json`

### Running Centralized Training

To run the centralized training baseline:

```bash
python -m src.centralized
```

This will:
- Train a model on all data combined
- Run for 20 epochs
- Save metrics to `results/centralized_metrics.json`

### Visualizing Results

To generate comparison plots:

```bash
python -m src.plot_results
```

Or use the Jupyter notebook:

```bash
jupyter notebook notebooks/Federated.ipynb
```

## Configuration

### Federated Learning Parameters

In `src/federated_server.py`, you can adjust:
- `num_clients`: Number of simulated clients (default: 10)
- `num_rounds`: Number of federated learning rounds (default: 20)
- `fraction_fit`: Fraction of clients selected for training (default: 0.6)
- `min_fit_clients`: Minimum number of clients for training (default: 5)

### Model Parameters

In `src/model.py`, you can modify:
- `input_dim`: Input dimension (default: 2)
- Network architecture (layers, hidden units, activation functions)

### Data Generation Parameters

In `src/data.py`, you can adjust:
- `num_clients`: Number of clients (default: 10)
- `samples_per_client`: Samples per client (default: 200)
- `non_iid`: Enable/disable non-IID distribution (default: True)
- `seed`: Random seed for reproducibility (default: 42)

## Experiment Setup

The default experiment configuration:
- **Number of clients**: 10
- **Client participation per round**: 60%
- **Data distribution**: Non-IID across clients
- **Model**: Feedforward neural network (3 layers: 2→32→16→1)
- **Federated algorithm**: Federated Averaging (FedAvg)
- **Training rounds/epochs**: 20
- **Learning rate**: 0.01
- **Batch size**: 32

## Results

The project generates:
- `results/centralized_metrics.json`: Training history (epoch, loss, accuracy)
- `results/federated_metrics.json`: Federated learning accuracy per round
- `results/plots/accuracy_comparison.png`: Visualization comparing both approaches

### Expected Observations

- Centralized training typically converges faster and achieves higher accuracy
- Federated learning shows higher variance due to non-IID data and partial client participation
- Despite variance, federated learning converges close to centralized performance, demonstrating the privacy–accuracy trade-off

## Key Components

### Model Architecture

The `SimpleNet` model is a 3-layer feedforward network:
- Input layer: 2 dimensions
- Hidden layer 1: 32 units with ReLU activation
- Hidden layer 2: 16 units with ReLU activation
- Output layer: 1 unit with Sigmoid activation (for binary classification)

### Data Generation

The synthetic data generator creates:
- Non-IID distribution: Each client has a shifted data distribution based on client ID
- Binary classification task: Labels based on sum of input features
- Configurable number of clients and samples per client

### Federated Learning Strategy

Uses Flower's `FedAvg` strategy:
- Federated Averaging aggregates model parameters from participating clients
- Weighted averaging based on number of samples per client
- Supports partial client participation per round

## License

This project is provided as-is for educational and research purposes.

## Contributing

Feel free to fork this project and experiment with:
- Different federated learning algorithms
- Various data distributions (IID vs non-IID)
- Different model architectures
- Additional metrics and visualizations

## References

- [Flower Framework](https://flower.dev/)
- [PyTorch](https://pytorch.org/)
- [Federated Learning Paper](https://arxiv.org/abs/1602.05629)

import flwr as fl
import json
import argparse
import logging

from src.data import generate_synthetic_data
from src.federated_client import FlowerClient

federated_metrics = []


def parse_args():
    parser = argparse.ArgumentParser(description="Federated Learning Simulation")
    parser.add_argument("--num_clients", type=int, default=10, help="Total number of clients")
    parser.add_argument("--fraction_fit", type=float, default=0.6, help="Fraction of clients per round")
    parser.add_argument("--rounds", type=int, default=20, help="Number of federated rounds")
    return parser.parse_args()


def client_fn(cid: str, num_clients: int):
    client_id = int(cid)
    client_datasets, _ = generate_synthetic_data(num_clients=num_clients)
    return FlowerClient(client_datasets[f"client_{client_id}"])


def fit_metrics_aggregation(metrics):
    total_examples = sum(num_examples for num_examples, _ in metrics)
    weighted_acc = sum(
        num_examples * m["accuracy"] for num_examples, m in metrics
    ) / total_examples

    logging.info(
        f"Round completed | Clients participated: {len(metrics)} | Accuracy: {weighted_acc:.4f}"
    )

    federated_metrics.append(weighted_acc)
    return {"accuracy": weighted_acc}


def main():
    args = parse_args()

    # 🔹 Proper structured logging (console + file)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler("results/federated_training.log"),
            logging.StreamHandler()
        ],
    )

    logging.info("Federated Learning Simulation Started")
    logging.info(
        f"Config → Clients: {args.num_clients}, "
        f"Rounds: {args.rounds}, "
        f"Fraction fit: {args.fraction_fit}"
    )

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=args.fraction_fit,
        fraction_evaluate=args.fraction_fit,
        min_fit_clients=max(1, int(args.num_clients * args.fraction_fit)),
        min_evaluate_clients=max(1, int(args.num_clients * args.fraction_fit)),
        min_available_clients=args.num_clients,
        evaluate_metrics_aggregation_fn=fit_metrics_aggregation,
    )

    fl.simulation.start_simulation(
        client_fn=lambda cid: client_fn(cid, args.num_clients),
        num_clients=args.num_clients,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )

    with open("results/federated_metrics.json", "w") as f:
        json.dump(federated_metrics, f)

    logging.info("Federated Learning Simulation Finished")


if __name__ == "__main__":
    main()


import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from federated_learning.client import FederatedClient
from federated_learning.coordinator import FederatedCoordinator
from federated_learning.data_loader import load_digits_dataset
from federated_learning.data_partitioner import (
    partition_iid,
    partition_non_iid,
    validate_partition,
)


def load_config(config_path="config/config.yaml"):
    """Load experiment settings from the YAML configuration."""
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_random_seeds(seed):
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_clients(x_train, y_train, config, partition_type):
    """Partition training data and create federated clients."""
    federated_config = config["federated"]

    num_clients = federated_config["num_clients"]

    if partition_type == "iid":
        partitions = partition_iid(
            y_train,
            num_clients=num_clients,
            random_seed=config.get("seed", 42),
        )

    elif partition_type == "non_iid":
        partitions = partition_non_iid(
            y_train,
            num_clients=num_clients,
            shards_per_client=federated_config.get(
                "shards_per_client", 2
            ),
            random_seed=config.get("seed", 42),
        )

    else:
        raise ValueError(
            "partition_type must be 'iid' or 'non_iid'."
        )

    if not validate_partition(partitions, len(y_train)):
        raise ValueError("Data partition validation failed.")

    clients = []

    if isinstance(partitions, dict):
        partition_items = partitions.items()
    else:
        partition_items = enumerate(partitions)

    for client_id, indices in partition_items:
        client_features = x_train[indices]
        client_labels = y_train[indices]

        clients.append(
            FederatedClient(
                client_id=client_id,
                features=client_features,
                labels=client_labels,
            )
        )

    return clients




def save_experiment_results(
    history,
    partition_type,
    output_dir,
    selection_strategy="adaptive",
    seed=42,
):
    """Save experiment metrics, logs, and plots with a seed-specific name."""
    output_dir = Path(output_dir)

    metrics_dir = output_dir / "metrics"
    plots_dir = output_dir / "plots"
    logs_dir = output_dir / "logs"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    dataframe = pd.DataFrame(history)

    experiment_name = (
        f"{partition_type}_{selection_strategy}_seed{seed}"
    )

    if "selected_clients" in dataframe.columns:
        dataframe["selected_clients"] = dataframe[
            "selected_clients"
        ].apply(lambda clients: ",".join(map(str, clients)))

    csv_path = metrics_dir / f"{experiment_name}_results.csv"
    dataframe.to_csv(csv_path, index=False)

    log_path = logs_dir / f"{experiment_name}_experiment.log"

    with open(log_path, "w", encoding="utf-8") as file:
        for row in history:
            file.write(
                f"Round {row['round']}: "
                f"accuracy={row['test_accuracy']:.4f}, "
                f"loss={row['test_loss']:.4f}, "
                f"selected={row['selected_clients']}\n"
            )

    # Plot global test accuracy.
    plt.figure()
    plt.plot(
        dataframe["round"],
        dataframe["test_accuracy"],
        marker="o",
    )
    plt.xlabel("Communication Round")
    plt.ylabel("Test Accuracy")
    plt.title(
        f"Global Model Accuracy ({partition_type.upper()}, seed={seed})"
    )
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        plots_dir / f"{experiment_name}_accuracy.png",
        dpi=300,
    )
    plt.close()

    # Plot global test loss.
    plt.figure()
    plt.plot(
        dataframe["round"],
        dataframe["test_loss"],
        marker="o",
    )
    plt.xlabel("Communication Round")
    plt.ylabel("Test Loss")
    plt.title(
        f"Global Model Loss ({partition_type.upper()}, seed={seed})"
    )
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        plots_dir / f"{experiment_name}_loss.png",
        dpi=300,
    )
    plt.close()

    print(f"\nResults saved to: {csv_path}")
    print(f"Experiment log saved to: {log_path}")
    print(f"Plots saved in: {plots_dir}")

    return dataframe



def run_experiment(
    partition_type="iid",
    config_path="config/config.yaml",
    output_dir="results",
    selection_strategy="adaptive",
    seed=None,
):
    """Run one federated-learning experiment with a selected random seed."""
    config = load_config(config_path)

    if selection_strategy not in ("adaptive", "random"):
        raise ValueError(
            "selection_strategy must be 'adaptive' or 'random'."
        )

    # Use the configuration seed unless another seed is supplied.
    if seed is None:
        seed = config.get("seed", 42)

    seed = int(seed)
    config["seed"] = seed
    set_random_seeds(seed)

    dataset_config = config.get("dataset", {})

    dataset = load_digits_dataset(
        test_size=dataset_config.get("test_size", 0.20),
        random_state=seed,
    )

    x_train = dataset["x_train"]
    y_train = dataset["y_train"]
    x_test = dataset["x_test"]
    y_test = dataset["y_test"]

    clients = create_clients(
        x_train,
        y_train,
        config,
        partition_type,
    )

    print("\nEXPERIMENT INFORMATION")
    print("----------------------")
    print(f"Partition type: {partition_type}")
    print(f"Selection strategy: {selection_strategy}")
    print(f"Random seed: {seed}")
    print(f"Number of clients: {len(clients)}")
    print(f"Training samples: {len(x_train)}")
    print(f"Testing samples: {len(x_test)}")

    coordinator = FederatedCoordinator(
        clients=clients,
        x_test=x_test,
        y_test=y_test,
        config=config,
        selection_strategy=selection_strategy,
    )

    history = coordinator.run()

    dataframe = save_experiment_results(
        history,
        partition_type,
        output_dir,
        selection_strategy=selection_strategy,
        seed=seed,
    )

    print("\nEXPERIMENT SUMMARY")
    print("------------------")
    print(f"Completed rounds: {len(history)}")
    print(
        f"Final test accuracy: "
        f"{history[-1]['test_accuracy']:.4f}"
    )
    print(
        f"Final test loss: "
        f"{history[-1]['test_loss']:.4f}"
    )

    return dataframe

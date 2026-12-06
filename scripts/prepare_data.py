
import sys
from pathlib import Path

# Make the src package available when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd

from federated_learning.data_loader import load_digits_dataset
from federated_learning.data_partitioner import (
    partition_iid,
    partition_non_iid,
    validate_partition,
)
from federated_learning.client import FederatedClient


def prepare_clients(data, partition_type, num_clients=10):
    """Create clients using the selected data partition strategy."""

    if partition_type == "iid":
        partitions = partition_iid(
            data["y_train"],
            num_clients=num_clients,
            random_seed=42,
        )

    elif partition_type == "non_iid":
        partitions = partition_non_iid(
            data["y_train"],
            num_clients=num_clients,
            shards_per_client=2,
            random_seed=42,
        )

    else:
        raise ValueError(
            f"Unknown partition type: {partition_type}"
        )

    if not validate_partition(
        partitions,
        total_samples=len(data["y_train"]),
    ):
        raise RuntimeError("Invalid client data partition.")

    clients = [
        FederatedClient(
            client_id=i,
            x_data=x_train[indices],
            y_data=y_train[indices]
        )
        for i, indices in enumerate(partitions)
    ]

    for client_id, indices in partitions.items():
        client = FederatedClient(
            client_id=client_id,
            features=data["x_train"][indices],
            labels=data["y_train"][indices],
        )

        clients.append(client)

    return clients


def main():
    data = load_digits_dataset(
        test_size=0.20,
        random_state=42,
    )

    print("\nDATASET INFORMATION")
    print("-------------------")
    print(f"Training samples: {len(data['x_train'])}")
    print(f"Testing samples:  {len(data['x_test'])}")
    print(f"Input features:   {data['x_train'].shape[1]}")

    output_dir = PROJECT_ROOT / "results" / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    for partition_type in ["iid", "non_iid"]:
        clients = prepare_clients(
            data,
            partition_type,
            num_clients=10,
        )

        rows = []

        print(f"\n{partition_type.upper()} CLIENT DISTRIBUTION")
        print("--------------------------------")

        for client in clients:
            distribution = client.get_label_distribution()

            row = {
                "partition_type": partition_type,
                "client_id": client.client_id,
                "num_samples": client.num_samples,
                "label_distribution": str(distribution),
            }

            rows.append(row)

            print(
                f"Client {client.client_id}: "
                f"{client.num_samples} samples | "
                f"labels: {distribution}"
            )

        output_file = (
            output_dir / f"{partition_type}_client_summary.csv"
        )

        pd.DataFrame(rows).to_csv(
            output_file,
            index=False,
        )

        print(f"Saved summary: {output_file}")

    print("\nDataset and client preparation completed.")


if __name__ == "__main__":
    main()

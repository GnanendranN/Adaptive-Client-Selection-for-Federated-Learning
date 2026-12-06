
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from federated_learning.data_loader import load_digits_dataset
from federated_learning.data_partitioner import (
    partition_iid,
    partition_non_iid,
    validate_partition,
)
from federated_learning.client import FederatedClient


@pytest.fixture
def dataset():
    return load_digits_dataset(
        test_size=0.20,
        random_state=42,
    )


def test_dataset_shapes(dataset):
    assert dataset["x_train"].shape[1] == 64
    assert len(dataset["x_train"]) == len(dataset["y_train"])
    assert len(dataset["x_test"]) == len(dataset["y_test"])


def test_features_are_normalized(dataset):
    assert np.min(dataset["x_train"]) >= 0.0
    assert np.max(dataset["x_train"]) <= 1.0


def test_iid_partition_covers_every_sample(dataset):
    partitions = partition_iid(
        dataset["y_train"],
        num_clients=10,
        random_seed=42,
    )

    assert len(partitions) == 10
    assert validate_partition(
        partitions,
        len(dataset["y_train"]),
    )


def test_non_iid_partition_covers_every_sample(dataset):
    partitions = partition_non_iid(
        dataset["y_train"],
        num_clients=10,
        shards_per_client=2,
        random_seed=42,
    )

    assert len(partitions) == 10
    assert validate_partition(
        partitions,
        len(dataset["y_train"]),
    )


def test_partition_has_no_duplicate_indices(dataset):
    partitions = partition_iid(
        dataset["y_train"],
        num_clients=10,
    )

    all_indices = np.concatenate(list(partitions.values()))

    assert len(all_indices) == len(dataset["y_train"])
    assert len(np.unique(all_indices)) == len(all_indices)


def test_non_iid_is_label_skewed(dataset):
    partitions = partition_non_iid(
        dataset["y_train"],
        num_clients=10,
        shards_per_client=2,
        random_seed=42,
    )

    clients_with_limited_classes = 0

    for indices in partitions.values():
        unique_classes = np.unique(dataset["y_train"][indices])

        if len(unique_classes) < 10:
            clients_with_limited_classes += 1

    assert clients_with_limited_classes > 0


def test_client_can_create_batches(dataset):
    partitions = partition_iid(
        dataset["y_train"],
        num_clients=10,
    )

    indices = partitions[0]

    client = FederatedClient(
        client_id=0,
        features=dataset["x_train"][indices],
        labels=dataset["y_train"][indices],
    )

    loader = client.get_dataloader(batch_size=32)

    features, labels = next(iter(loader))

    assert features.shape[1] == 64
    assert len(features) == len(labels)
    assert client.num_samples == len(indices)


def test_client_rejects_empty_data():
    with pytest.raises(ValueError):
        FederatedClient(
            client_id=0,
            features=np.empty((0, 64), dtype=np.float32),
            labels=np.empty((0,), dtype=np.int64),
        )


def test_partition_rejects_invalid_client_count(dataset):
    with pytest.raises(ValueError):
        partition_iid(
            dataset["y_train"],
            num_clients=0,
        )

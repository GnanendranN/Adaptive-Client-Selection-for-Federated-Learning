
from typing import Dict, List

import numpy as np


def partition_iid(
    labels: np.ndarray,
    num_clients: int,
    random_seed: int = 42,
) -> Dict[int, np.ndarray]:
    """
    Randomly distribute training indices among clients.

    Every sample is assigned to exactly one client.
    """
    if num_clients <= 0:
        raise ValueError("num_clients must be positive.")

    rng = np.random.default_rng(random_seed)
    shuffled_indices = rng.permutation(len(labels))

    client_indices = np.array_split(shuffled_indices, num_clients)

    return {
        client_id: indices.astype(np.int64)
        for client_id, indices in enumerate(client_indices)
    }


def partition_non_iid(
    labels: np.ndarray,
    num_clients: int,
    shards_per_client: int = 2,
    random_seed: int = 42,
) -> Dict[int, np.ndarray]:
    """
    Create a label-skewed partition using sorted label shards.

    Samples are sorted by class, divided into shards, and randomly
    assigned to clients. Each client receives a fixed number of shards.

    This produces a simple non-IID label distribution.
    """
    if num_clients <= 0:
        raise ValueError("num_clients must be positive.")

    if shards_per_client <= 0:
        raise ValueError("shards_per_client must be positive.")

    total_shards = num_clients * shards_per_client

    if total_shards > len(labels):
        raise ValueError("Number of shards cannot exceed sample count.")

    sorted_indices = np.argsort(labels, kind="stable")
    shards = np.array_split(sorted_indices, total_shards)

    rng = np.random.default_rng(random_seed)
    shard_order = rng.permutation(total_shards)

    client_indices: Dict[int, np.ndarray] = {}

    for client_id in range(num_clients):
        start = client_id * shards_per_client
        end = start + shards_per_client

        assigned_shards: List[np.ndarray] = [
            shards[shard_id]
            for shard_id in shard_order[start:end]
        ]

        client_indices[client_id] = np.concatenate(
            assigned_shards
        ).astype(np.int64)

    return client_indices


def validate_partition(
    client_indices: Dict[int, np.ndarray],
    total_samples: int,
) -> bool:
    """
    Check that a partition covers every sample exactly once.
    """
    if not client_indices:
        return False

    all_indices = np.concatenate(list(client_indices.values()))

    if len(all_indices) != total_samples:
        return False

    if len(np.unique(all_indices)) != total_samples:
        return False

    return np.array_equal(
        np.sort(all_indices),
        np.arange(total_samples),
    )

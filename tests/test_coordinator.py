
import numpy as np
import pytest

from federated_learning.client import FederatedClient
from federated_learning.coordinator import FederatedCoordinator


@pytest.fixture
def experiment_data():
    rng = np.random.default_rng(42)

    clients = []

    for client_id in range(10):
        x_data = rng.random((30, 64), dtype=np.float32)
        y_data = rng.integers(0, 10, size=30)

        clients.append(
            FederatedClient(
                client_id=client_id,
                features=x_data,
                labels=y_data
            )
        )

    x_test = rng.random((40, 64), dtype=np.float32)
    y_test = rng.integers(0, 10, size=40)

    config = {
        "seed": 42,
        "federated": {
            "clients_per_round": 5
        },
        "training": {
            "local_epochs": 1,
            "learning_rate": 0.01,
            "batch_size": 16,
            "communication_rounds": 1
        },
        "selection": {
            "weights": {
                "compute": 0.30,
                "network": 0.30,
                "data": 0.20,
                "history": 0.20
            },
            "eligibility": {
                "min_compute_capacity": 0.20,
                "min_bandwidth_mbps": 1.0
            }
        }
    }

    return clients, x_test, y_test, config


def test_coordinator_completes_one_round(experiment_data):
    clients, x_test, y_test, config = experiment_data

    coordinator = FederatedCoordinator(
        clients, x_test, y_test, config
    )

    history = coordinator.run()

    assert len(history) == 1
    assert history[0]["round"] == 1
    assert history[0]["num_selected_clients"] == 5
    assert 0 <= history[0]["test_accuracy"] <= 1
    assert history[0]["test_loss"] >= 0


def test_coordinator_rejects_empty_clients(experiment_data):
    _, x_test, y_test, config = experiment_data

    with pytest.raises(ValueError):
        FederatedCoordinator([], x_test, y_test, config)


def test_coordinator_rejects_too_many_clients_per_round(
    experiment_data
):
    clients, x_test, y_test, config = experiment_data

    config["federated"]["clients_per_round"] = 11

    coordinator = FederatedCoordinator(
        clients, x_test, y_test, config
    )

    with pytest.raises(ValueError):
        coordinator.run()


def test_coordinator_rejects_zero_rounds(experiment_data):
    clients, x_test, y_test, config = experiment_data

    config["training"]["communication_rounds"] = 0

    coordinator = FederatedCoordinator(
        clients, x_test, y_test, config
    )

    with pytest.raises(ValueError):
        coordinator.run()

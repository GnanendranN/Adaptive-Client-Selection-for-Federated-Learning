
import numpy as np
import torch

from federated_learning.client import FederatedClient
from federated_learning.coordinator import FederatedCoordinator


def test_complete_federated_learning_workflow():
    rng = np.random.default_rng(42)

    clients = []

    for client_id in range(4):
        features = rng.random((20, 64), dtype=np.float32)
        labels = rng.integers(0, 10, size=20)

        clients.append(
            FederatedClient(
                client_id=client_id,
                features=features,
                labels=labels,
            )
        )

    x_test = rng.random((30, 64), dtype=np.float32)
    y_test = rng.integers(0, 10, size=30)

    config = {
        "seed": 42,
        "federated": {
            "clients_per_round": 2,
        },
        "training": {
            "local_epochs": 1,
            "learning_rate": 0.01,
            "batch_size": 10,
            "communication_rounds": 2,
        },
        "selection": {
            "weights": {
                "compute": 0.30,
                "network": 0.30,
                "data": 0.20,
                "history": 0.20,
            },
            "eligibility": {
                "min_compute_capacity": 0.20,
                "min_bandwidth_mbps": 1.0,
            },
        },
    }

    coordinator = FederatedCoordinator(
        clients,
        x_test,
        y_test,
        config,
        selection_strategy="adaptive",
    )

    initial_state = {
        key: value.clone()
        for key, value in coordinator.global_model.state_dict().items()
    }

    history = coordinator.run()

    assert len(history) == 2

    for round_result in history:
        assert round_result["num_selected_clients"] == 2
        assert 0 <= round_result["test_accuracy"] <= 1
        assert round_result["test_loss"] >= 0

    final_state = coordinator.global_model.state_dict()

    assert any(
        not torch.equal(initial_state[key], final_state[key])
        for key in initial_state
    )

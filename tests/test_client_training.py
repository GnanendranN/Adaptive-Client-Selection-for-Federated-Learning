
import numpy as np
import pytest
import torch

from federated_learning.client import FederatedClient
from federated_learning.model import create_model


@pytest.fixture
def sample_client():
    rng = np.random.default_rng(42)

    x_data = rng.random((40, 64), dtype=np.float32)
    y_data = rng.integers(0, 10, size=40)

    return FederatedClient(
        client_id=0,
        x_data=x_data,
        y_data=y_data
    )


def test_local_training_returns_model_state(sample_client):
    model = create_model()

    state, metrics = sample_client.train_local_model(
        model,
        epochs=1,
        learning_rate=0.01,
        batch_size=8
    )

    assert state.keys() == model.state_dict().keys()
    assert metrics["client_id"] == 0
    assert metrics["num_samples"] == 40


def test_local_training_metrics_are_valid(sample_client):
    model = create_model()

    _, metrics = sample_client.train_local_model(
        model,
        epochs=1
    )

    assert np.isfinite(metrics["average_loss"])
    assert 0 <= metrics["accuracy"] <= 1


def test_local_training_does_not_modify_global_model(sample_client):
    model = create_model()

    original_state = {
        key: value.clone()
        for key, value in model.state_dict().items()
    }

    sample_client.train_local_model(
        model,
        epochs=1
    )

    for key, value in model.state_dict().items():
        assert torch.equal(value, original_state[key])


def test_local_training_rejects_invalid_epochs(sample_client):
    model = create_model()

    with pytest.raises(ValueError):
        sample_client.train_local_model(model, epochs=0)


def test_local_training_rejects_invalid_learning_rate(sample_client):
    model = create_model()

    with pytest.raises(ValueError):
        sample_client.train_local_model(model, learning_rate=0)


def test_client_rejects_mismatched_data_lengths():
    with pytest.raises(ValueError):
        FederatedClient(
            client_id=0,
            x_data=np.zeros((10, 64)),
            y_data=np.zeros(8)
        )

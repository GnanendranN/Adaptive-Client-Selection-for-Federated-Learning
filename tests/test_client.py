
import numpy as np
import pytest
import torch

from federated_learning.client import FederatedClient


@pytest.fixture
def sample_client():
    features = np.array(
        [
            [0.1] * 64,
            [0.2] * 64,
            [0.3] * 64,
            [0.4] * 64,
            [0.5] * 64,
            [0.6] * 64,
        ],
        dtype=np.float32,
    )

    labels = np.array([0, 1, 1, 2, 2, 2])

    return FederatedClient(
        client_id=1,
        features=features,
        labels=labels,
    )


def test_client_initialization(sample_client):
    assert sample_client.client_id == 1
    assert sample_client.num_samples == 6
    assert len(sample_client.dataset) == 6


def test_client_dataloader(sample_client):
    loader = sample_client.get_dataloader(
        batch_size=2,
        shuffle=False,
    )

    batches = list(loader)

    assert len(batches) == 3
    assert batches[0][0].shape == (2, 64)
    assert batches[0][1].shape == (2,)


def test_client_rejects_invalid_batch_size(sample_client):
    with pytest.raises(ValueError):
        sample_client.get_dataloader(batch_size=0)


def test_client_label_distribution(sample_client):
    distribution = sample_client.get_label_distribution()

    assert distribution == {
        0: 1,
        1: 2,
        2: 3,
    }


def test_client_get_sample(sample_client):
    features, label = sample_client.get_sample(0)

    assert features.shape == (64,)
    assert label.item() == 0
    assert isinstance(features, torch.Tensor)


def test_client_rejects_missing_data():
    with pytest.raises(ValueError):
        FederatedClient(client_id=0)


def test_client_rejects_empty_data():
    with pytest.raises(ValueError):
        FederatedClient(
            client_id=0,
            features=np.empty((0, 64)),
            labels=np.empty((0,)),
        )


def test_client_rejects_duplicate_feature_arguments():
    with pytest.raises(ValueError):
        FederatedClient(
            client_id=0,
            features=np.zeros((5, 64)),
            labels=np.zeros(5),
            x_data=np.zeros((5, 64)),
        )

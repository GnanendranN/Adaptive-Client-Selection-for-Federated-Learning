
import pytest
import torch

from federated_learning.aggregation import fed_avg


def test_fedavg_equal_weights():
    states = [
        {"weight": torch.tensor([1.0, 2.0])},
        {"weight": torch.tensor([3.0, 4.0])},
    ]

    result = fed_avg(states, [10, 10])

    assert torch.allclose(
        result["weight"],
        torch.tensor([2.0, 3.0])
    )


def test_fedavg_weighted_average():
    states = [
        {"weight": torch.tensor([2.0])},
        {"weight": torch.tensor([6.0])},
    ]

    result = fed_avg(states, [1, 3])

    assert torch.allclose(
        result["weight"],
        torch.tensor([5.0])
    )


def test_fedavg_rejects_empty_states():
    with pytest.raises(ValueError):
        fed_avg([], [])


def test_fedavg_rejects_mismatched_lengths():
    states = [{"weight": torch.tensor([1.0])}]

    with pytest.raises(ValueError):
        fed_avg(states, [10, 20])


def test_fedavg_rejects_zero_samples():
    states = [{"weight": torch.tensor([1.0])}]

    with pytest.raises(ValueError):
        fed_avg(states, [0])


def test_fedavg_rejects_mismatched_parameters():
    states = [
        {"weight": torch.tensor([1.0])},
        {"bias": torch.tensor([2.0])},
    ]

    with pytest.raises(ValueError):
        fed_avg(states, [10, 10])

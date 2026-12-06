import pytest

from federated_learning.selection import (
    calculate_selection_scores,
    select_top_clients,
)


@pytest.fixture
def sample_profiles():
    return [
        {
            "client_id": 0,
            "num_samples": 100,
            "compute_capacity": 0.90,
            "bandwidth_mbps": 10.0,
            "available": True,
            "reliability": 0.95,
        },
        {
            "client_id": 1,
            "num_samples": 80,
            "compute_capacity": 0.60,
            "bandwidth_mbps": 5.0,
            "available": True,
            "reliability": 0.80,
        },
        {
            "client_id": 2,
            "num_samples": 120,
            "compute_capacity": 0.10,
            "bandwidth_mbps": 15.0,
            "available": True,
            "reliability": 0.90,
        },
        {
            "client_id": 3,
            "num_samples": 90,
            "compute_capacity": 0.80,
            "bandwidth_mbps": 12.0,
            "available": False,
            "reliability": 0.90,
        },
    ]


def test_scores_are_calculated(sample_profiles):
    results = calculate_selection_scores(sample_profiles)

    assert len(results) == 4
    assert all("selection_score" in item for item in results)

    for item in results:
        assert 0 <= item["selection_score"] <= 1


def test_ineligible_clients_are_filtered(sample_profiles):
    results = calculate_selection_scores(sample_profiles)

    by_id = {item["client_id"]: item for item in results}

    assert by_id[0]["eligible"] is True
    assert by_id[1]["eligible"] is True
    assert by_id[2]["eligible"] is False
    assert by_id[3]["eligible"] is False


def test_top_clients_are_selected(sample_profiles):
    results = calculate_selection_scores(sample_profiles)
    selected = select_top_clients(results, clients_per_round=2)

    assert len(selected) == 2
    assert selected[0]["selection_score"] >= selected[1]["selection_score"]


def test_selected_clients_are_eligible(sample_profiles):
    results = calculate_selection_scores(sample_profiles)
    selected = select_top_clients(results, clients_per_round=2)

    assert all(item["eligible"] for item in selected)


def test_selection_rejects_invalid_weights(sample_profiles):
    invalid_weights = {
        "compute": 0.50,
        "network": 0.30,
        "data": 0.20,
        "history": 0.20,
    }

    with pytest.raises(ValueError):
        calculate_selection_scores(
            sample_profiles,
            weights=invalid_weights,
        )


def test_selection_rejects_insufficient_eligible_clients(sample_profiles):
    results = calculate_selection_scores(sample_profiles)

    with pytest.raises(ValueError):
        select_top_clients(results, clients_per_round=3)


def test_selection_rejects_zero_clients_per_round(sample_profiles):
    results = calculate_selection_scores(sample_profiles)

    with pytest.raises(ValueError):
        select_top_clients(results, clients_per_round=0)


def test_empty_profiles_are_rejected():
    with pytest.raises(ValueError):
        calculate_selection_scores([])
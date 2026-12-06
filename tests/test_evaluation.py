
import numpy as np
import pytest

from federated_learning.evaluation import evaluate_model
from federated_learning.model import create_model


def test_evaluation_returns_valid_metrics():
    rng = np.random.default_rng(42)
    x_test = rng.random((30, 64), dtype=np.float32)
    y_test = rng.integers(0, 10, size=30)

    model = create_model()
    result = evaluate_model(model, x_test, y_test)

    assert 0 <= result["accuracy"] <= 1
    assert result["loss"] >= 0
    assert np.isfinite(result["loss"])


def test_evaluation_rejects_empty_data():
    model = create_model()

    with pytest.raises(ValueError):
        evaluate_model(
            model,
            np.empty((0, 64)),
            np.empty((0,))
        )


def test_evaluation_rejects_mismatched_data():
    model = create_model()

    with pytest.raises(ValueError):
        evaluate_model(
            model,
            np.zeros((10, 64)),
            np.zeros((8,))
        )


def test_evaluation_rejects_invalid_batch_size():
    model = create_model()

    with pytest.raises(ValueError):
        evaluate_model(
            model,
            np.zeros((10, 64)),
            np.zeros((10,)),
            batch_size=0
        )

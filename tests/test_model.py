
import torch

from federated_learning.model import create_model, DigitClassifier


def test_model_creation():
    model = create_model()
    assert isinstance(model, DigitClassifier)


def test_model_output_shape():
    model = create_model()

    input_data = torch.randn(8, 64)
    output = model(input_data)

    assert output.shape == (8, 10)


def test_model_output_is_finite():
    model = create_model()

    input_data = torch.rand(4, 64)
    output = model(input_data)

    assert torch.isfinite(output).all()

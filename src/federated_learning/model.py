
import torch
import torch.nn as nn


class DigitClassifier(nn.Module):
    """
    Neural network for classifying 8x8 handwritten digit images.

    Input: 64 normalized pixel features
    Output: 10 digit classes (0-9)
    """

    def __init__(self, input_features=64, num_classes=10):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def create_model():
    """Create a fresh digit classification model."""
    return DigitClassifier()

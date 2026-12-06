
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from federated_learning.data_loader import load_digits_dataset
from federated_learning.model import create_model


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    dataset = load_digits_dataset(
        test_size=0.20,
        random_state=42
    )

    x_train = torch.tensor(
        dataset["x_train"], dtype=torch.float32
    )
    y_train = torch.tensor(
        dataset["y_train"], dtype=torch.long
    )
    x_test = torch.tensor(
        dataset["x_test"], dtype=torch.float32
    )
    y_test = torch.tensor(
        dataset["y_test"], dtype=torch.long
    )

    train_dataset = TensorDataset(x_train, y_train)
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True
    )

    model = create_model()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )
    criterion = nn.CrossEntropyLoss()

    print("Centralized learning sanity check")
    print("Training samples:", len(x_train))
    print("Testing samples:", len(x_test))

    for epoch in range(1, 31):
        model.train()
        total_loss = 0.0

        for features, labels in train_loader:
            optimizer.zero_grad()

            outputs = model(features)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)

        model.eval()

        with torch.no_grad():
            predictions = model(x_test).argmax(dim=1)
            accuracy = (
                (predictions == y_test).float().mean().item()
            )

        average_loss = total_loss / len(train_dataset)

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:02d}/30 | "
                f"Training Loss: {average_loss:.4f} | "
                f"Test Accuracy: {accuracy:.4f}"
            )

    print("\nCentralized test accuracy:", round(accuracy, 4))


if __name__ == "__main__":
    main()

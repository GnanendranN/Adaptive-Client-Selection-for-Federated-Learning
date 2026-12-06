
import torch
import torch.nn as nn


def evaluate_model(model, x_test, y_test, batch_size=128):
    """
    Evaluate a model on the shared test dataset.

    Returns test loss and classification accuracy.
    """
    if len(x_test) == 0 or len(y_test) == 0:
        raise ValueError("Test data cannot be empty.")

    if len(x_test) != len(y_test):
        raise ValueError("Test features and labels must have equal lengths.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    x_tensor = torch.as_tensor(x_test, dtype=torch.float32)
    y_tensor = torch.as_tensor(y_test, dtype=torch.long)

    dataset = torch.utils.data.TensorDataset(x_tensor, y_tensor)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False
    )

    criterion = nn.CrossEntropyLoss(reduction="sum")

    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for features, labels in loader:
            outputs = model(features)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return {
        "loss": total_loss / total,
        "accuracy": correct / total
    }

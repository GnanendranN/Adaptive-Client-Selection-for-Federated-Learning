
import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class FederatedClient:
    """
    Represents one simulated federated-learning client.
    Stores local training data and trains a local model.
    """

    def __init__(
        self,
        client_id,
        features=None,
        labels=None,
        x_data=None,
        y_data=None
    ):
        # Support both features/labels and x_data/y_data.
        if features is not None and x_data is not None:
            raise ValueError("Provide features or x_data, not both.")

        if labels is not None and y_data is not None:
            raise ValueError("Provide labels or y_data, not both.")

        if features is None:
            features = x_data

        if labels is None:
            labels = y_data

        if features is None or labels is None:
            raise ValueError("Both features and labels are required.")

        if len(features) == 0:
            raise ValueError("Client data cannot be empty.")

        if len(features) != len(labels):
            raise ValueError("Features and labels must have equal lengths.")

        self.client_id = int(client_id)

        self.x_data = torch.as_tensor(
            features, dtype=torch.float32
        )
        self.y_data = torch.as_tensor(
            labels, dtype=torch.long
        )

        self.dataset = TensorDataset(self.x_data, self.y_data)
        self.num_samples = len(self.dataset)

    def get_dataloader(self, batch_size=32, shuffle=True):
        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        return DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=shuffle
        )

    def get_label_distribution(self):
        labels, counts = torch.unique(
            self.y_data, return_counts=True
        )

        return {
            int(label): int(count)
            for label, count in zip(labels, counts)
        }

    def get_sample(self, index):
        return self.dataset[index]

    def train_local_model(
        self,
        global_model,
        epochs=2,
        learning_rate=0.01,
        batch_size=32
    ):
        if epochs <= 0:
            raise ValueError("Epochs must be positive.")

        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        local_model = copy.deepcopy(global_model)
        local_model.train()

        optimizer = torch.optim.SGD(
            local_model.parameters(),
            lr=learning_rate
        )

        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        correct_predictions = 0
        total_predictions = 0

        for _ in range(epochs):
            for features_batch, labels_batch in self.get_dataloader(
                batch_size=batch_size,
                shuffle=True
            ):
                optimizer.zero_grad()

                outputs = local_model(features_batch)
                loss = criterion(outputs, labels_batch)

                loss.backward()
                optimizer.step()

                batch_count = labels_batch.size(0)
                total_loss += loss.item() * batch_count

                predictions = torch.argmax(outputs, dim=1)

                correct_predictions += (
                    predictions == labels_batch
                ).sum().item()

                total_predictions += batch_count

        average_loss = total_loss / total_predictions
        accuracy = correct_predictions / total_predictions

        local_state = {
            key: value.detach().cpu().clone()
            for key, value in local_model.state_dict().items()
        }

        metrics = {
            "client_id": self.client_id,
            "num_samples": self.num_samples,
            "average_loss": average_loss,
            "accuracy": accuracy,
            "epochs": epochs
        }

        return local_state, metrics

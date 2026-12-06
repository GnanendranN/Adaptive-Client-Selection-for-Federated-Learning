import copy
import random

from federated_learning.aggregation import fed_avg
from federated_learning.client_profiler import profile_clients
from federated_learning.evaluation import evaluate_model
from federated_learning.model import create_model
from federated_learning.selection import (
    calculate_selection_scores,
    select_top_clients,
)


class FederatedCoordinator:
    """
    Coordinates adaptive client selection, local training,
    FedAvg aggregation and global model evaluation.
    """

    def __init__(self, clients, x_test, y_test, config,selection_strategy="adaptive"):
        if not clients:
            raise ValueError("At least one client is required.")

        if len(x_test) == 0 or len(y_test) == 0:
            raise ValueError("Test data cannot be empty.")

        if len(x_test) != len(y_test):
            raise ValueError("Test features and labels must match.")

        self.clients = clients
        self.x_test = x_test
        self.y_test = y_test
        self.config = config

        if selection_strategy not in ("adaptive", "random"):
            raise ValueError(
                "selection_strategy must be 'adaptive' or 'random'."
            )

        self.selection_strategy = selection_strategy

        self.global_model = create_model()
        self.history = []

        self.seed = config.get("seed", 42)

        self.selection_rng = random.Random(self.seed + 1000)

        self.federated_config = config.get("federated", {})
        self.training_config = config.get("training", {})
        self.selection_config = config.get("selection", {})

        self.profiles = profile_clients(
            clients,
            random_seed=self.seed
        )

    def run(self):
        rounds = self.training_config.get(
            "communication_rounds", 10
        )
        local_epochs = self.training_config.get("local_epochs", 2)
        learning_rate = self.training_config.get(
            "learning_rate", 0.01
        )
        batch_size = self.training_config.get("batch_size", 32)

        clients_per_round = self.federated_config.get(
            "clients_per_round", 5
        )

        weights = self.selection_config.get(
            "weights",
            {
                "compute": 0.30,
                "network": 0.30,
                "data": 0.20,
                "history": 0.20,
            }
        )

        eligibility = self.selection_config.get("eligibility", {})

        if rounds <= 0:
            raise ValueError("Communication rounds must be positive.")

        if clients_per_round <= 0:
            raise ValueError("Clients per round must be positive.")

        if clients_per_round > len(self.clients):
            raise ValueError(
                "Clients per round cannot exceed total clients."
            )

        min_compute = eligibility.get(
            "min_compute_capacity", 0.20
        )
        min_bandwidth = eligibility.get(
            "min_bandwidth_mbps", 1.0
        )

        participation_counts = {
            client.client_id: 0
            for client in self.clients
        }

        for round_number in range(1, rounds + 1):
            print(f"\nCommunication Round {round_number}/{rounds}")

            # 1. Calculate client selection scores.
            scored_profiles = calculate_selection_scores(
                self.profiles,
                weights=weights,
                min_compute_capacity=min_compute,
                min_bandwidth_mbps=min_bandwidth,
                participation_counts=participation_counts,
                completed_rounds=round_number - 1,
            )

            # 2. Select clients using the chosen strategy.
            if self.selection_strategy == "adaptive":
                selected_profiles = select_top_clients(
                    scored_profiles,
                    clients_per_round=clients_per_round
                )

            else:
                # Randomly select from the same eligible client pool.
                eligible_profiles = [
                    profile
                    for profile in scored_profiles
                    if profile["eligible"]
                ]

                if len(eligible_profiles) < clients_per_round:
                    raise ValueError(
                        "Not enough eligible clients for random selection."
                    )

                selected_profiles = self.selection_rng.sample(
                    eligible_profiles,
                    clients_per_round
                )

            clients_by_id = {
                client.client_id: client
                for client in self.clients
            }
            selected_ids = [
                profile["client_id"]
                for profile in selected_profiles
            ]
            selected_clients = [
                clients_by_id[client_id]
                for client_id in selected_ids
            ]

            for client_id in selected_ids:
                participation_counts[client_id] += 1

            # 3. Train selected clients locally.
            client_states = []
            client_sample_counts = []
            local_metrics = []

            for client in selected_clients:
                local_state, metrics = client.train_local_model(
                    global_model=self.global_model,
                    epochs=local_epochs,
                    learning_rate=learning_rate,
                    batch_size=batch_size,
                )

                client_states.append(local_state)
                client_sample_counts.append(client.num_samples)
                local_metrics.append(metrics)

            # 4. Aggregate client models using FedAvg.
            aggregated_state = fed_avg(
                client_states,
                client_sample_counts
            )

            self.global_model.load_state_dict(aggregated_state)

            # 5. Evaluate the updated global model.
            evaluation = evaluate_model(
                self.global_model,
                self.x_test,
                self.y_test
            )

            result = {
                "round": round_number,
                "selected_clients": selected_ids,
                "num_selected_clients": len(selected_ids),
                "selected_samples": sum(client_sample_counts),
                "test_loss": evaluation["loss"],
                "test_accuracy": evaluation["accuracy"],
                "average_local_loss": sum(
                    item["average_loss"] for item in local_metrics
                ) / len(local_metrics),
                "average_local_accuracy": sum(
                    item["accuracy"] for item in local_metrics
                ) / len(local_metrics),
            }

            self.history.append(result)

            print(
                f"Test Loss: {result['test_loss']:.4f} | "
                f"Test Accuracy: {result['test_accuracy']:.4f}"
            )

        return self.history

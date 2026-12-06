
import torch


def fed_avg(client_states, client_sample_counts):
    """
    Aggregate client model parameters using weighted FedAvg.

    Each client's contribution is proportional to its
    number of local training samples.
    """
    if not client_states:
        raise ValueError("No client model states were provided.")

    if len(client_states) != len(client_sample_counts):
        raise ValueError(
            "Model states and sample counts must have equal lengths."
        )

    if any(count <= 0 for count in client_sample_counts):
        raise ValueError("Client sample counts must be positive.")

    total_samples = sum(client_sample_counts)

    global_state = {}

    reference_keys = set(client_states[0].keys())

    for state in client_states:
        if set(state.keys()) != reference_keys:
            raise ValueError("Client model parameters do not match.")

    for key in client_states[0]:
        first_tensor = client_states[0][key]

        if not torch.is_floating_point(first_tensor):
            if any(
                not torch.equal(state[key], first_tensor)
                for state in client_states[1:]
            ):
                raise ValueError(
                    f"Non-floating model buffer differs for {key}."
                )

            global_state[key] = first_tensor.clone()
            continue

        weighted_tensor = torch.zeros_like(first_tensor)

        for state, sample_count in zip(
            client_states, client_sample_counts
        ):
            if state[key].shape != first_tensor.shape:
                raise ValueError(
                    f"Parameter shape mismatch for {key}."
                )

            if state[key].dtype != first_tensor.dtype:
                raise ValueError(
                    f"Parameter dtype mismatch for {key}."
                )

            weight = sample_count / total_samples

            weighted_tensor += state[key] * weight

        global_state[key] = weighted_tensor

    return global_state

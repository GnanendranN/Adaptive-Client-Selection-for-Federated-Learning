import numpy as np


def profile_clients(clients, random_seed=42):
    """
    Generate simulated resource characteristics for federated clients.

    These are simulation values, not measurements of real devices.
    """
    if not clients:
        raise ValueError("At least one client is required.")

    rng = np.random.default_rng(random_seed)
    profiles = []

    for client in clients:
        profile = {
            "client_id": int(client.client_id),
            "num_samples": int(client.num_samples),

            # Simulated device and network characteristics
            "compute_capacity": float(rng.uniform(0.20, 1.00)),
            "bandwidth_mbps": float(rng.uniform(0.5, 20.0)),
            "available": bool(rng.random() >= 0.10),
            "reliability": float(rng.uniform(0.70, 1.00)),
        }

        profiles.append(profile)

    return profiles

def calculate_selection_scores(
    profiles,
    weights=None,
    min_compute_capacity=0.20,
    min_bandwidth_mbps=1.0,
    participation_counts=None,
    completed_rounds=0,
):
    """
    Calculate adaptive client-selection scores.

    History score considers reliability and previous participation.
    """
    if not profiles:
        raise ValueError("Client profiles cannot be empty.")

    if weights is None:
        weights = {
            "compute": 0.30,
            "network": 0.30,
            "data": 0.20,
            "history": 0.20,
        }

    required = {"compute", "network", "data", "history"}

    if set(weights) != required:
        raise ValueError(
            "Weights must contain compute, network, data and history."
        )

    if any(value < 0 for value in weights.values()):
        raise ValueError("Weights cannot be negative.")

    if abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError("Selection weights must sum to 1.0.")

    if completed_rounds < 0:
        raise ValueError("Completed rounds cannot be negative.")

    if participation_counts is None:
        participation_counts = {}

    max_bandwidth = max(
        float(profile["bandwidth_mbps"]) for profile in profiles
    )
    max_samples = max(
        int(profile["num_samples"]) for profile in profiles
    )

    if max_bandwidth <= 0 or max_samples <= 0:
        raise ValueError("Bandwidth and sample counts must be positive.")

    scored_profiles = []

    for profile in profiles:
        compute = float(profile["compute_capacity"])
        bandwidth = float(profile["bandwidth_mbps"])
        samples = int(profile["num_samples"])
        reliability = float(profile["reliability"])

        if not 0 <= compute <= 1:
            raise ValueError("Compute capacity must be between 0 and 1.")

        if not 0 <= reliability <= 1:
            raise ValueError("Reliability must be between 0 and 1.")

        if bandwidth <= 0 or samples <= 0:
            raise ValueError("Bandwidth and samples must be positive.")

        client_id = profile["client_id"]
        participation_count = participation_counts.get(client_id, 0)

        if participation_count < 0:
            raise ValueError("Participation count cannot be negative.")

        if participation_count > completed_rounds:
            raise ValueError(
                "Participation count cannot exceed completed rounds."
            )

        if completed_rounds == 0:
            participation_rate = 0.0
        else:
            participation_rate = (
                participation_count / completed_rounds
            )

        eligible = (
            bool(profile["available"])
            and compute >= min_compute_capacity
            and bandwidth >= min_bandwidth_mbps
        )

        network_score = bandwidth / max_bandwidth
        data_score = samples / max_samples

        # Reliability adjusted for previous participation.
        history_score = reliability * (1.0 - participation_rate)

        total_score = (
            weights["compute"] * compute
            + weights["network"] * network_score
            + weights["data"] * data_score
            + weights["history"] * history_score
        )

        scored_profile = dict(profile)
        scored_profile.update({
            "eligible": eligible,
            "compute_score": compute,
            "network_score": network_score,
            "data_score": data_score,
            "history_score": history_score,
            "participation_count": participation_count,
            "participation_rate": participation_rate,
            "selection_score": total_score,
        })

        scored_profiles.append(scored_profile)

    return scored_profiles


def select_top_clients(scored_profiles, clients_per_round):
    """
    Select the highest-scoring eligible clients.
    """
    if clients_per_round <= 0:
        raise ValueError("clients_per_round must be positive.")

    eligible = [
        profile for profile in scored_profiles
        if profile["eligible"]
    ]

    if len(eligible) < clients_per_round:
        raise ValueError(
            f"Only {len(eligible)} eligible clients are available, "
            f"but {clients_per_round} were requested."
        )

    ranked = sorted(
        eligible,
        key=lambda profile: (
            -profile["selection_score"],
            profile["client_id"],
        ),
    )

    return ranked[:clients_per_round]

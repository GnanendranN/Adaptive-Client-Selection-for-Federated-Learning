
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# PROJECT PATHS AND EXPERIMENT SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 52, 62, 72, 82]
PARTITIONS = ["iid", "non_iid"]
STRATEGIES = ["adaptive", "random"]


# --------------------------------------------------
# LOAD ALL EXPERIMENT RESULTS
# --------------------------------------------------

experiment_data = {}

for partition in PARTITIONS:
    for strategy in STRATEGIES:
        for seed in SEEDS:

            pattern = (
                f"{partition}_{strategy}_seed{seed}*.csv"
            )

            matching_files = list(METRICS_DIR.glob(pattern))

            if len(matching_files) != 1:
                raise FileNotFoundError(
                    f"Expected exactly one file for {pattern}, "
                    f"but found {len(matching_files)}."
                )

            file_path = matching_files[0]
            df = pd.read_csv(file_path)

            required_columns = [
                "test_accuracy",
                "test_loss"
            ]

            for column in required_columns:
                if column not in df.columns:
                    raise ValueError(
                        f"Missing column '{column}' in {file_path}"
                    )

            # Identify the communication-round column.
            possible_round_columns = [
                "round",
                "communication_round",
                "communication_rounds"
            ]

            round_column = next(
                (
                    col for col in possible_round_columns
                    if col in df.columns
                ),
                None
            )

            if round_column is None:
                raise ValueError(
                    f"No communication-round column found in {file_path}. "
                    f"Available columns: {list(df.columns)}"
                )

            df = df.copy()
            df["round"] = df[round_column]

            key = (partition, strategy, seed)
            experiment_data[key] = df

print(f"Loaded {len(experiment_data)} experiment files.")


# --------------------------------------------------
# GRAPH 1: MEAN TEST ACCURACY OVER ROUNDS
# --------------------------------------------------

plt.figure(figsize=(10, 6))

for partition in PARTITIONS:
    for strategy in STRATEGIES:

        frames = [
            experiment_data[(partition, strategy, seed)]
            [["round", "test_accuracy"]]
            for seed in SEEDS
        ]

        combined = pd.concat(frames, ignore_index=True)

        summary = (
            combined.groupby("round")["test_accuracy"]
            .agg(["mean", "std"])
            .reset_index()
        )

        label = f"{partition.upper()} - {strategy.title()}"

        x = summary["round"]
        mean = summary["mean"] * 100
        std = summary["std"].fillna(0) * 100

        plt.plot(
            x,
            mean,
            marker="o",
            linewidth=2,
            label=label
        )

        plt.fill_between(
            x,
            mean - std,
            mean + std,
            alpha=0.12
        )

plt.title("Test Accuracy Across Communication Rounds")
plt.xlabel("Communication Round")
plt.ylabel("Test Accuracy (%)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

accuracy_path = PLOTS_DIR / "five_seed_accuracy_comparison.png"
plt.savefig(accuracy_path, dpi=300)
plt.close()


# --------------------------------------------------
# GRAPH 2: MEAN TEST LOSS OVER ROUNDS
# --------------------------------------------------

plt.figure(figsize=(10, 6))

for partition in PARTITIONS:
    for strategy in STRATEGIES:

        frames = [
            experiment_data[(partition, strategy, seed)]
            [["round", "test_loss"]]
            for seed in SEEDS
        ]

        combined = pd.concat(frames, ignore_index=True)

        summary = (
            combined.groupby("round")["test_loss"]
            .agg(["mean", "std"])
            .reset_index()
        )

        label = f"{partition.upper()} - {strategy.title()}"

        x = summary["round"]
        mean = summary["mean"]
        std = summary["std"].fillna(0)

        plt.plot(
            x,
            mean,
            marker="o",
            linewidth=2,
            label=label
        )

        plt.fill_between(
            x,
            mean - std,
            mean + std,
            alpha=0.12
        )

plt.title("Test Loss Across Communication Rounds")
plt.xlabel("Communication Round")
plt.ylabel("Test Loss")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

loss_path = PLOTS_DIR / "five_seed_loss_comparison.png"
plt.savefig(loss_path, dpi=300)
plt.close()


# --------------------------------------------------
# GRAPH 3: FINAL ACCURACY FOR EACH RANDOM SEED
# --------------------------------------------------

final_results = []

for partition in PARTITIONS:
    for strategy in STRATEGIES:
        for seed in SEEDS:

            df = experiment_data[(partition, strategy, seed)]

            final_results.append({
                "seed": seed,
                "partition": partition.upper(),
                "strategy": strategy.title(),
                "final_accuracy": (
                    df.iloc[-1]["test_accuracy"] * 100
                )
            })

final_df = pd.DataFrame(final_results)

plt.figure(figsize=(11, 6))

labels = [
    "IID - Adaptive",
    "IID - Random",
    "Non-IID - Adaptive",
    "Non-IID - Random"
]

settings = [
    ("IID", "Adaptive"),
    ("IID", "Random"),
    ("NON_IID", "Adaptive"),
    ("NON_IID", "Random")
]

x_positions = range(len(SEEDS))
bar_width = 0.19

for index, (partition, strategy) in enumerate(settings):

    subset = final_df[
        (final_df["partition"] == partition)
        & (final_df["strategy"] == strategy)
    ]

    subset = subset.set_index("seed").loc[SEEDS]

    positions = [
        x + (index - 1.5) * bar_width
        for x in x_positions
    ]

    plt.bar(
        positions,
        subset["final_accuracy"],
        width=bar_width,
        label=labels[index]
    )

plt.xticks(
    list(x_positions),
    [str(seed) for seed in SEEDS]
)

plt.title("Final Test Accuracy Across Five Random Seeds")
plt.xlabel("Random Seed")
plt.ylabel("Final Test Accuracy (%)")
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()

seed_path = PLOTS_DIR / "five_seed_accuracy_by_seed.png"
plt.savefig(seed_path, dpi=300)
plt.close()


# --------------------------------------------------
# COMPLETION SUMMARY
# --------------------------------------------------

print("\nGRAPH GENERATION COMPLETED")
print("=" * 60)

print(f"1. {accuracy_path}")
print(f"2. {loss_path}")
print(f"3. {seed_path}")

print("\nAll three graphs were saved at 300 DPI.")

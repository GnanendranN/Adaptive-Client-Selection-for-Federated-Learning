
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

seeds = [42, 52, 62, 72, 82]
partitions = ["iid", "non_iid"]
strategies = ["adaptive", "random"]

records = []

print("=" * 75)
print("FEDERATED LEARNING: FIVE-SEED RESULTS ANALYSIS")
print("=" * 75)

for seed in seeds:
    for partition in partitions:
        for strategy in strategies:

            pattern = (
                f"{partition}_{strategy}_seed{seed}*.csv"
            )
            matching_files = list(METRICS_DIR.glob(pattern))

            if len(matching_files) != 1:
                raise FileNotFoundError(
                    f"Expected exactly one file for {pattern}, "
                    f"but found {len(matching_files)}: "
                    f"{matching_files}"
                )

            file_path = matching_files[0]
            df = pd.read_csv(file_path)

            required_columns = ["test_accuracy", "test_loss"]

            for column in required_columns:
                if column not in df.columns:
                    raise ValueError(
                        f"Missing column '{column}' in {file_path}"
                    )

            if df.empty:
                raise ValueError(f"Empty results file: {file_path}")

            final_row = df.iloc[-1]

            records.append({
                "seed": seed,
                "partition": partition,
                "strategy": strategy,
                "final_accuracy": float(
                    final_row["test_accuracy"]
                ),
                "final_loss": float(
                    final_row["test_loss"]
                ),
            })

results = pd.DataFrame(records)

print("\nINDIVIDUAL EXPERIMENT RESULTS")
print("-" * 75)

print(
    results.to_string(
        index=False,
        formatters={
            "final_accuracy": "{:.4f}".format,
            "final_loss": "{:.4f}".format,
        },
    )
)

summary = (
    results
    .groupby(["partition", "strategy"])
    .agg(
        mean_accuracy=("final_accuracy", "mean"),
        std_accuracy=("final_accuracy", "std"),
        mean_loss=("final_loss", "mean"),
        std_loss=("final_loss", "std"),
    )
    .reset_index()
)

print("\nFIVE-SEED SUMMARY")
print("-" * 75)

print(
    summary.to_string(
        index=False,
        formatters={
            "mean_accuracy": "{:.4f}".format,
            "std_accuracy": "{:.4f}".format,
            "mean_loss": "{:.4f}".format,
            "std_loss": "{:.4f}".format,
        },
    )
)

# Calculate paired adaptive-minus-random accuracy differences.
pivot = results.pivot(
    index=["seed", "partition"],
    columns="strategy",
    values="final_accuracy",
)

pivot["adaptive_minus_random"] = (
    pivot["adaptive"] - pivot["random"]
)

improvement = (
    pivot
    .groupby("partition")["adaptive_minus_random"]
    .agg(["mean", "std"])
    .reset_index()
)

print("\nADAPTIVE MINUS RANDOM ACCURACY")
print("-" * 75)
print("Positive values favour adaptive selection.")

print(
    improvement.to_string(
        index=False,
        formatters={
            "mean": "{:.4f}".format,
            "std": "{:.4f}".format,
        },
    )
)

# Save analysis files.
results.to_csv(
    METRICS_DIR / "five_seed_individual_results.csv",
    index=False,
)

summary.to_csv(
    METRICS_DIR / "five_seed_summary.csv",
    index=False,
)

improvement.to_csv(
    METRICS_DIR / "five_seed_adaptive_improvement.csv",
    index=False,
)

print("\nANALYSIS FILES SAVED")
print("results/metrics/five_seed_individual_results.csv")
print("results/metrics/five_seed_summary.csv")
print("results/metrics/five_seed_adaptive_improvement.csv")

print("\nAnalysis completed successfully.")

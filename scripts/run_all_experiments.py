
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

seeds = [72, 82]

experiments = [
    ("iid", "adaptive"),
    ("iid", "random"),
    ("non_iid", "adaptive"),
    ("non_iid", "random"),
]

total = len(seeds) * len(experiments)
completed = 0
results = []

print("=" * 65)
print("AUTOMATED FEDERATED LEARNING EXPERIMENTS")
print("=" * 65)

for seed in seeds:
    for partition, strategy in experiments:
        completed += 1

        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_experiment.py"),
            "--partition", partition,
            "--strategy", strategy,
            "--seed", str(seed),
        ]

        print("\n" + "=" * 65)
        print(f"EXPERIMENT {completed}/{total}")
        print(f"Seed: {seed}")
        print(f"Partition: {partition}")
        print(f"Strategy: {strategy}")
        print("=" * 65)

        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
        )

        print(result.stdout)

        if result.returncode != 0:
            print("EXPERIMENT FAILED")
            print(result.stderr)

            results.append({
                "seed": seed,
                "partition": partition,
                "strategy": strategy,
                "status": "FAILED",
            })
        else:
            results.append({
                "seed": seed,
                "partition": partition,
                "strategy": strategy,
                "status": "SUCCESS",
            })

print("\n" + "=" * 65)
print("AUTOMATION SUMMARY")
print("=" * 65)

for item in results:
    print(
        f"Seed {item['seed']} | "
        f"{item['partition']} | "
        f"{item['strategy']} | "
        f"{item['status']}"
    )

success_count = sum(
    item["status"] == "SUCCESS" for item in results
)

print(f"\nSuccessful experiments: {success_count}/{total}")
print("Automation finished.")


import argparse
import sys
from pathlib import Path

# Make the src package accessible when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from federated_learning.experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(
        description="Run federated-learning experiments."
    )

    parser.add_argument(
        "--partition",
        choices=["iid", "non_iid"],
        default="iid",
        help="Choose IID or non-IID client data partitioning.",
    )

    parser.add_argument(
        "--strategy",
        choices=["adaptive", "random"],
        default="adaptive",
        help="Choose adaptive or random client selection.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Set the random seed. Uses config.yaml seed if omitted.",
    )

    args = parser.parse_args()

    run_experiment(
        partition_type=args.partition,
        config_path=PROJECT_ROOT / "config" / "config.yaml",
        output_dir=PROJECT_ROOT / "results",
        selection_strategy=args.strategy,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

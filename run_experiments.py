"""Run one explicitly chosen pipeline, separately from the archived observations."""
import argparse
from pathlib import Path

from scripts.report_helpers import write_json
from src.aggregators import AGGREGATORS
from src.attacks import ATTACKS
from src.config import ExperimentConfig
from src.fl_trainer import run_experiment
from src.preprocessing import NORMALIZATIONS


def configuration(aggregator, attack, normalization="standard", bucket_size=1, seed=45,
                  data_dir="data", device="cpu"):
    return ExperimentConfig(
        aggregator=aggregator, attack=attack, norm_mode=normalization, bucket_size=bucket_size,
        seed=seed, data_dir=str(data_dir), device=device, record_diagnostics=True,
        partition_type="dirichlet", alpha=.1, system_mode="hetero",
        eta_l=.05, eta_s=1., num_malicious=0 if attack == "none" else 6,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalization", choices=NORMALIZATIONS, default="standard")
    parser.add_argument("--bucket-size", type=int, choices=(1, 2), default=1)
    parser.add_argument("--aggregator", choices=AGGREGATORS, required=True)
    parser.add_argument("--attack", choices=ATTACKS, required=True)
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True, help="New JSON path for this replay")
    args = vars(parser.parse_args())
    out = args.pop("out")
    if out.exists() or out.suffix != ".json":
        parser.error("Choose a new .json file, outside the raw archive.")
    try:
        config = configuration(**args)
    except ValueError as err:
        parser.error(str(err))
    result = run_experiment(config)
    write_json(out, result)
    print(result["summary"])


if __name__ == "__main__":
    main()

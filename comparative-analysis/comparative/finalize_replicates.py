from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .design import read_seeds, read_settings, simulator_settings
from .run import (
    COMMON_Z,
    ECO,
    EPI,
    FAMILIES,
    config_for,
    kwii_and_phenotype,
    quantitative,
)
from .estimators import folds, score_inputs
from src.final_numerical_audit import build_analysis_table, simulate_final_seed


def check_kwii(frame):
    net = frame.synergy_bits - frame.redundancy_bits
    np.testing.assert_allclose(frame.gaussian_kwii, net, atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        frame.pid_synergy_minus_redundancy, net, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        frame.heldout_kwii,
        frame.heldout_joint_bits - frame.heldout_epi_bits - frame.heldout_eco_bits,
        atol=1e-12,
        rtol=0,
    )
    if not frame.within_tolerance.all():
        raise ValueError("PID failed to reconstruct the joint information.")


def estimate(task):
    seed, config, existing, output = task
    path = output / f"{seed}.csv"
    if path.exists():
        check_kwii(pd.read_csv(path))
        return
    with threadpool_limits(limits=2):
        start = perf_counter()
        data = simulate_final_seed(seed, config)
        table = build_analysis_table([data], config)
        splits = folds(table["meta"])
        reproduced = pd.DataFrame(quantitative(seed, data, table, config, splits, {}))
        prior = pd.read_csv(existing / "replicates" / str(seed) / "traits.csv")
        pd.testing.assert_frame_equal(
            prior, reproduced, check_exact=False, rtol=1e-9, atol=1e-11
        )
        family = FAMILIES[4]
        cache = score_inputs(
            table, (family.target_key, family.condition_key, COMMON_Z, EPI, ECO), splits
        )
        rows, _ = kwii_and_phenotype(seed, table, splits, cache, config)
        result = pd.DataFrame(rows)
        check_kwii(result)
        result["gaussian_kwii_identity_error_bits"] = (
            result.gaussian_kwii - result.pid_synergy_minus_redundancy
        )
        result["trait_results_reproduced"] = True
        result.to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        print(f"{seed} complete ({perf_counter()-start:.1f} s)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("existing", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    existing, output = args.existing.resolve(), args.output.resolve()
    settings = read_settings(existing / "settings.csv")
    seeds = read_seeds(existing / "seeds.csv")
    config = config_for(seeds)
    if len(seeds) != 50 or len(set(seeds)) != 50:
        raise ValueError("Expected 50 distinct seeds.")
    if any(
        settings.get(name) != value
        for name, value in simulator_settings(config).items()
    ):
        raise ValueError("Saved settings do not match the C13 simulator.")
    for seed in seeds:
        if not (existing / "replicates" / str(seed) / "runtime.csv").is_file():
            raise ValueError(f"Incomplete classification replicate {seed}")
    output.mkdir(parents=True, exist_ok=True)
    tasks = [(seed, config, existing, output) for seed in seeds]
    if args.workers == 1:
        for task in tasks:
            estimate(task)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for _ in pool.map(estimate, tasks):
                pass


if __name__ == "__main__":
    main()

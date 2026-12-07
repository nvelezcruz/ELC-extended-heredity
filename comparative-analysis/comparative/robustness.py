from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .run import (
    PRIMARY,
    COMMON_Z,
    EPI,
    FOCAL,
    GAUSSIAN,
    config_for,
    regression_row,
    seed_list,
)
from .estimators import (
    cluster_interval,
    folds,
    grouped_log_gains,
    normal_covariance,
    score_inputs,
)
from src.corrected_numerical_audit import (
    _family_estimates_from_cov,
    run_categorical_phenotype_information,
)
from src.final_numerical_audit import build_analysis_table, simulate_final_seed


def regularized_regression(seed, config):
    table = build_analysis_table([simulate_final_seed(seed, config)], config)
    splits = folds(table["meta"])
    keys = [
        key
        for family in PRIMARY
        for key in (family.target_key, family.condition_key, family.sources[0].key)
    ]
    cache = score_inputs(table, keys, splits)
    rows = []
    for penalty in (0.01, 0.1):
        for index, family in enumerate(PRIMARY):
            factor = "Epigenetic" if index % 2 == 0 else "Background"
            direction = "forward" if index < 2 else "reverse"
            scores, _ = grouped_log_gains(
                table,
                family.target_key,
                family.condition_key,
                [(family.sources[0].key,)],
                splits,
                cache,
                ridge=penalty,
            )
            row = regression_row(
                seed, f"{factor} {direction}", scores[0], table["meta"].unit_id
            )
            rows.append(
                dict(
                    row, method="Regularized Gaussian regression", ridge_penalty=penalty
                )
            )
    return rows


def compare_observational_phenotype(seed, config, dest):
    table = build_analysis_table([simulate_final_seed(seed, config)], config)
    splits = folds(table["meta"])
    cache = score_inputs(table, [COMMON_Z, EPI], splits)
    event = table["variant_label"] == FOCAL
    gains, focal = grouped_log_gains(
        table, None, COMMON_Z, [(EPI,)], splits, cache, event=event
    )
    meta = table["meta"]
    rows = []
    quantities = ("Binary log-score gain", "Log probability ratio among (1,1)")
    for name, values, groups in zip(
        quantities,
        [gains[0], focal[0, event]],
        [meta.unit_id, meta.unit_id.to_numpy()[event]],
    ):
        estimate, low, high, _ = cluster_interval(values, groups)
        rows.append(
            dict(
                seed=seed,
                method="Binary logistic regression",
                quantity=name,
                estimate_bits=estimate,
                low_bits=low,
                high_bits=high,
            )
        )
    dest.mkdir(parents=True, exist_ok=True)
    summary, _, _, _ = run_categorical_phenotype_information(table, config, dest)
    for name, row in zip(quantities, summary.iloc[1:].itertuples(index=False)):
        rows.append(
            dict(
                seed=seed,
                method="Manuscript multinomial regression",
                quantity=name,
                estimate_bits=row.estimate_bits,
                low_bits=row.ci_lower_bits,
                high_bits=row.ci_upper_bits,
            )
        )
    return rows


def publication_sample_size(output):
    seeds = seed_list(20, 4)
    config = config_for(seeds)
    names = (
        "Epigenetic forward",
        "Background forward",
        "Epigenetic reverse",
        "Background reverse",
    )
    results = []
    for start in range(0, len(seeds), 4):
        block = seeds[start : start + 4]
        path = output / f"pooled_{start//4+1}.csv"
        if path.is_file():
            results.append(pd.read_csv(path))
            continue
        tables = [
            build_analysis_table([simulate_final_seed(seed, config)], config)
            for seed in block
        ]
        meta_parts = []
        for i, source in enumerate(tables):
            meta_parts.append(
                source["meta"].assign(
                    unit_id=lambda d: d.unit_id + i * config.n_lineages
                )
            )
        meta = pd.concat(meta_parts, ignore_index=True)
        rows = []
        for family, name in zip(PRIMARY, names):
            keys = (family.target_key, family.condition_key, family.sources[0].key)
            table = {
                key: np.concatenate([part[key] for part in tables]) for key in keys
            }
            table["meta"] = meta
            cov, slices = normal_covariance(table, family)
            estimate = next(
                iter(_family_estimates_from_cov(cov, slices, family).values())
            )
            row = dict(
                replicate=start // 4 + 1,
                n_observations=len(meta),
                seeds=",".join(map(str, block)),
            )
            rows.append(dict(row, estimand=name, method=GAUSSIAN, estimate=estimate))
            del table
        result = pd.DataFrame(rows)
        result.to_csv(path, index=False)
        results.append(result)
        print(f"Four-seed replicate {start//4+1} complete", flush=True)
    data = pd.concat(results, ignore_index=True)
    data.to_csv(output / "publication_sample_size.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--phenotype-only", action="store_true")
    parser.add_argument("--publication-sample-size", action="store_true")
    args = parser.parse_args()
    if args.publication_sample_size:
        args.output.mkdir(parents=True, exist_ok=True)
        with threadpool_limits(limits=2):
            publication_sample_size(args.output)
        raise SystemExit(0)
    seeds = seed_list(5, 1)
    config = config_for(seeds)
    observations = []
    with threadpool_limits(limits=2):
        for seed in seeds:
            if args.phenotype_only:
                observations.extend(
                    compare_observational_phenotype(
                        seed, config, args.output / "observational" / str(seed)
                    )
                )
            else:
                observations.extend(regularized_regression(seed, config))
            print(f"Seed {seed} complete", flush=True)
    name = (
        "phenotype_observational_comparison.csv"
        if args.phenotype_only
        else "regularized_regression_sensitivity.csv"
    )
    pd.DataFrame(observations).to_csv(args.output / name, index=False)

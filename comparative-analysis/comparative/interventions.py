from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .run import config_for, seed_list
from src.corrected_numerical_audit import _CommonRandomThetaBatch
from src.corrected_pilot_model import (
    build_event_schedule,
    level_timestamps,
    reproductive_state,
)
from src.final_numerical_audit import (
    simulate_final_seed,
    _integrate_generation_vec,
    _next_generation_start_vec,
)

THETA = np.array([[0.0, 0.0], [1.5, -1.5], [-1.5, 1.5]])
NAMES = ("Unchanged", "Increase", "Decrease")


def draw_batch(data, config, tau, lineages, draws, stream):
    ids = np.repeat(lineages, draws)
    n = len(ids)
    d_idx = np.tile(ids, len(THETA))
    start = {
        key: values[d_idx, tau, 0].copy()
        for key, values in data["full_time_series"].items()
    }
    start["epigenetic"] += np.repeat(THETA, n, axis=0)
    rng = _CommonRandomThetaBatch(stream, len(THETA), n)
    pc = replace(data["config"], n_lineages=len(d_idx))
    schedule = build_event_schedule(pc)
    par = data["parameters"]
    source = _integrate_generation_vec(start, tau, rng, pc, par, schedule, d_idx=d_idx)
    reproductive = {
        key: reproductive_state(series, key, pc) for key, series in source.items()
    }
    child_start = _next_generation_start_vec(reproductive, rng, pc, par)
    life = _integrate_generation_vec(
        child_start, tau + 1, rng, pc, par, schedule, d_idx=d_idx
    )["life_history"]
    before = level_timestamps(pc)["life_history"] < pc.early_maturation_u
    focal = (life[:, before, 0] >= config.theta_maturation).any(axis=1)
    focal &= life[:, -1, 1] >= config.theta_growth
    return focal.reshape(len(THETA), len(lineages), draws).transpose(1, 0, 2)


def logistic_predictions(x, y, groups):
    n, arms, draws = y.shape
    arms_design = np.eye(arms)[1:].T[None, :, :]
    x_arms = np.broadcast_to(x[:, None, :], (n, arms, x.shape[1]))
    dummies = np.broadcast_to(arms_design, (n, arms, arms - 1))
    epi_interactions = (x[:, None, :2, None] * dummies[:, :, None, :]).reshape(
        n, arms, -1
    )
    design = np.concatenate([x_arms, dummies, epi_interactions], axis=2)
    result = np.zeros((n, arms))
    for train, test in GroupKFold(5).split(x, groups=groups):
        x_train = design[train].reshape(len(train) * arms, -1)
        x_test = design[test].reshape(len(test) * arms, -1)
        scaler = StandardScaler().fit(x_train)
        model = LogisticRegression(C=0.35, max_iter=900)
        model.fit(np.repeat(scaler.transform(x_train), draws, axis=0), y[train].ravel())
        result[test] = model.predict_proba(scaler.transform(x_test))[:, 1].reshape(
            len(test), arms
        )
    return result


def intervention_seed(seed, config, n_per_tau, train_draws, reference_draws):
    data = simulate_final_seed(seed, config)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4]))
    x, train, ref, ids = [], [], [], []
    for tau in range(config.source_tau_start, config.source_tau_stop + 1):
        lineages = rng.choice(config.n_lineages, n_per_tau, replace=False)
        states = [
            data["full_time_series"][key][lineages, tau, 0]
            for key in (
                "epigenetic",
                "development",
                "microbiome",
                "life_history",
                "ecological",
                "background",
            )
        ]
        phase = 2 * np.pi * ((lineages + 1) % 37) / 37
        x.append(
            np.column_stack(
                [*states, np.full(len(lineages), tau), np.sin(phase), np.cos(phase)]
            )
        )
        ids.extend(lineages)
        train.append(
            draw_batch(
                data, config, tau, lineages, train_draws, int(rng.integers(2**32))
            )
        )
        ref.append(
            draw_batch(
                data, config, tau, lineages, reference_draws, int(rng.integers(2**32))
            )
        )
    train, ref = np.concatenate(train).astype(float), np.concatenate(ref).astype(float)
    fitted = logistic_predictions(np.vstack(x), train, np.array(ids))
    rows = []
    for arm, name in enumerate(NAMES):
        quantities = [(name, train[:, arm], ref[:, arm], fitted[:, arm])]
        if arm:
            quantities.append(
                (
                    name + " vs unchanged",
                    train[:, arm] - train[:, 0],
                    ref[:, arm] - ref[:, 0],
                    fitted[:, arm] - fitted[:, 0],
                )
            )
        for label, sample, independent, predicted in quantities:
            reference = independent.mean()
            mc_var = independent.var(axis=1, ddof=1) / reference_draws
            for method, estimate in (
                ("Direct simulation", sample.mean(axis=1)),
                ("Logistic regression", predicted),
            ):
                rows.append(
                    dict(
                        seed=seed,
                        quantity=label,
                        method=method,
                        estimate=estimate.mean(),
                        reference=reference,
                        reference_mc_se=np.sqrt(mc_var.sum()) / len(mc_var),
                        context_rmse=np.sqrt(
                            np.mean((estimate - independent.mean(axis=1)) ** 2)
                        ),
                        n_contexts=len(ids),
                        training_draws=train_draws,
                        reference_draws=reference_draws,
                    )
                )
    return pd.DataFrame(rows)


def summarize(rows, out):
    stats = []
    for (quantity, method), f in rows.groupby(["quantity", "method"], sort=False):
        err = f.estimate - f.reference
        stats.append(
            dict(
                quantity=quantity,
                method=method,
                mean_estimate=f.estimate.mean(),
                mean_reference=f.reference.mean(),
                bias=err.mean(),
                sd=f.estimate.std(),
                rmse=np.sqrt(np.mean(err**2)),
                mean_reference_mc_se=f.reference_mc_se.mean(),
                mean_context_rmse=f.context_rmse.mean(),
                n_replicates=len(f),
            )
        )
    pd.DataFrame(stats).to_csv(out / "intervention_comparison.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("--contexts-per-generation", type=int, default=4)
    cli.add_argument("--training-draws", type=int, default=24)
    cli.add_argument("--reference-draws", type=int, default=96)
    args = cli.parse_args()
    seeds = seed_list(5, 1)
    config = config_for(seeds)
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    with threadpool_limits(limits=2):
        for seed in seeds:
            path = args.output / f"intervention_{seed}.csv"
            if path.is_file():
                rows = pd.read_csv(path)
                if (
                    rows.training_draws.iloc[0] != args.training_draws
                    or rows.reference_draws.iloc[0] != args.reference_draws
                    or rows.n_contexts.iloc[0] != args.contexts_per_generation * 23
                ):
                    raise ValueError(f"Existing intervention design differs in {path}")
            else:
                rows = intervention_seed(
                    seed,
                    config,
                    args.contexts_per_generation,
                    args.training_draws,
                    args.reference_draws,
                )
                rows.to_csv(path, index=False)
            results.append(rows)
            print(f"Intervention seed {seed} complete", flush=True)
    data = pd.concat(results, ignore_index=True)
    data.to_csv(args.output / "intervention_by_replicate.csv", index=False)
    summarize(data, args.output)

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .design import read_seeds
from .finalize_replicates import check_kwii
from .run import FAMILIES, GAUSSIAN, PRIMARY, REGRESSION
from .summarize import (
    BLUE,
    GREEN,
    ORANGE,
    PINK,
    _setup_matplotlib,
    benchmark,
    classification_figure,
    classification_summary,
    intervention_figure,
    save,
)

TRAITS = ("Final maturation", "Final growth")
TRAIT_METRICS = ("r2", "rmse", "slope", "delta_r2_vs_parent", "delta_r2_vs_full")
DROPS = {
    "Without epigenetic": "Epigenetic",
    "Without ecological": "Ecological",
    "Without background": "Abiotic background",
}
INTERACTION = "All factor blocks + interaction"
PID_METRICS = {
    "redundancy_bits": "Redundancy",
    "unique_source_1_bits": "Unique epigenetic",
    "unique_source_2_bits": "Unique ecological",
    "synergy_bits": "Synergy",
    "matched_joint_information_bits": "Joint information (Gaussian PID)",
    "pid_synergy_minus_redundancy": "Synergy minus redundancy",
    "gaussian_kwii": "Matched Gaussian KWII",
    "heldout_kwii": "Held-out KWII",
}
ESTIMANDS = (
    "Epigenetic forward",
    "Background forward",
    "Epigenetic reverse",
    "Background reverse",
)
COPULA_ROW = "Gaussian copula minus row baseline"
COPULA_LINEAGE = "Gaussian copula minus lineage baseline"
RIDGE = "Regularized Gaussian regression"
GAUSSIAN_REFERENCE = "Gaussian projection Monte Carlo"


def by_seed(source, seeds, name, key, expected):
    parts = []
    for seed in seeds:
        location = source / "replicates" / str(seed)
        if not (location / "runtime.csv").is_file():
            raise ValueError(f"Incomplete replicate {seed}")
        frame = pd.read_csv(location / f"{name}.csv")
        if (
            set(frame.seed) != {seed}
            or len(frame) != expected
            or frame.duplicated(key).any()
        ):
            raise ValueError(f"Unexpected {name} results for seed {seed}")
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def summarize_estimates(data, keys, metric):
    return (
        data.groupby(keys, sort=False, dropna=False)[metric]
        .agg(n_replicates="count", mean="mean", sd="std", minimum="min", maximum="max")
        .reset_index()
    )


def trait_results(traits):
    long = traits.melt(
        id_vars=["seed", "method", "trait"], value_vars=TRAIT_METRICS, var_name="metric"
    ).dropna(subset=["value"])
    summary = summarize_estimates(long, ["trait", "method", "metric"], "value")
    indexed = traits.set_index(["seed", "trait", "method"]).r2.unstack()
    changes = pd.DataFrame(
        {
            label: indexed["All factor blocks"] - indexed[method]
            for method, label in DROPS.items()
        }
    )
    changes["Epigenetic by ecological interaction"] = (
        indexed[INTERACTION] - indexed["All factor blocks"]
    )
    changes["All factors vs. parent model"] = (
        indexed["All factor blocks"] - indexed["Parent traits"]
    )
    for method, label in DROPS.items():
        expected = (
            traits[traits.method == method]
            .set_index(["seed", "trait"])
            .delta_r2_vs_full
        )
        np.testing.assert_allclose(
            changes[label], -expected.reindex(changes.index), atol=1e-12
        )
    contributions = changes.reset_index().melt(
        id_vars=["seed", "trait"], var_name="term", value_name="delta_r2"
    )
    return (
        summary,
        contributions,
        summarize_estimates(contributions, ["trait", "term"], "delta_r2"),
    )


def check_classification(info, decisions):
    lookup = info.set_index(["seed", "estimand", "method"])
    for row in decisions.itertuples(index=False):
        prefix = (row.seed, row.factor)
        if "TE" in row.method:
            column = "lineage_null_p" if "(lineage" in row.method else "row_null_p"
            direction = (
                lookup.loc[(prefix[0], f"{prefix[1]} forward", GAUSSIAN), column]
                <= 0.05
            )
            if row.method.startswith("Reciprocal"):
                direction &= (
                    lookup.loc[(prefix[0], f"{prefix[1]} reverse", GAUSSIAN), column]
                    <= 0.05
                )
        elif row.method == "Marginal MI":
            direction = (
                lookup.loc[
                    (prefix[0], f"{prefix[1]} marginal prediction", GAUSSIAN),
                    "lineage_null_p",
                ]
                <= 0.05
            )
        elif "Gaussian regression" in row.method:
            model = RIDGE if "regularized" in row.method else REGRESSION
            direction = (
                lookup.loc[(prefix[0], f"{prefix[1]} forward", model), "one_sided_p"]
                <= 0.05
            )
            if row.method.startswith("Reciprocal"):
                direction &= (
                    lookup.loc[
                        (prefix[0], f"{prefix[1]} reverse", model), "one_sided_p"
                    ]
                    <= 0.05
                )
        else:
            continue
        if direction != row.predicted_hereditary or row.hereditary != (
            row.factor == "Epigenetic"
        ):
            raise ValueError(
                f"Stored classification disagrees with its estimates for seed {row.seed}"
            )


def match_summary(new, old, keys):
    fields = [col for col in new.columns if col in old.columns]
    left = new[fields].sort_values(keys).reset_index(drop=True)
    right = old[fields].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-9, atol=1e-12)


def points(ax, values, position, color):
    values = np.asarray(values)
    ax.scatter(
        values,
        position + np.linspace(-0.15, 0.15, len(values)),
        color=color,
        s=8,
        alpha=0.38,
        linewidths=0,
        zorder=2,
    )
    ax.errorbar(
        values.mean(),
        position,
        xerr=values.std(ddof=1),
        color=color,
        fmt="D",
        markersize=3.2,
        linewidth=0.85,
        capsize=2,
        zorder=3,
    )


def finish_axis(ax, labels, xlabel):
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_ylim(len(labels) - 0.6, -0.4)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.18)


def pid_figure(results, figs):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), constrained_layout=True)
    keys = (
        "redundancy_bits",
        "unique_source_1_bits",
        "unique_source_2_bits",
        "synergy_bits",
        "pid_synergy_minus_redundancy",
        "heldout_kwii",
    )
    labels = [PID_METRICS[k] for k in keys]
    for ax, target in zip(axes, ("Next-generation ELC", "Phenotype (0,0)")):
        frame = results[results.target == target]
        for j, (key, color) in enumerate(
            zip(keys, (BLUE, GREEN, ORANGE, PINK, ".4", ".15"))
        ):
            points(ax, frame[key], j, color)
        ax.axvline(0, color=".55", linewidth=0.8)
        title = (
            r"Focal variant $\nu=(0,0)$" if target.startswith("Phenotype") else target
        )
        ax.set_title(title)
        finish_axis(ax, labels, "Information (bits)")
    save(fig, figs / "kwii_pid_comparison.png")


def traits_figure(data, figs):
    labels = [
        *DROPS.values(),
        "Epigenetic by ecological interaction",
        "All factors vs. parent model",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), constrained_layout=True)
    for ax, trait in zip(axes, TRAITS):
        frame = data[data.trait == trait]
        for j, (term, color) in enumerate(
            zip(labels, (PINK, ORANGE, ".4", GREEN, BLUE))
        ):
            points(ax, frame.loc[frame.term == term, "delta_r2"], j, color)
        ax.axvline(0, color=".55", linewidth=0.8)
        ax.set_title(trait)
        finish_axis(ax, labels, r"Change in held-out $R^2$")
    save(fig, figs / "quantitative_inheritance.png")


def benchmark_figure(data, refs, figs):
    methods = [GAUSSIAN, COPULA_ROW, COPULA_LINEAGE, REGRESSION, RIDGE]
    labels = [
        "Copula",
        "Copula minus row baseline",
        "Copula minus lineage baseline",
        "Gaussian regression",
        "Ridge Gaussian regression",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 4.1), constrained_layout=True)
    ref = refs[refs.reference_type == GAUSSIAN_REFERENCE].set_index("estimand")
    for ax, estimand in zip(axes.flat, ESTIMANDS):
        value, se = ref.loc[estimand, ["reference", "reference_mc_se"]]
        ax.axvspan(value - 2 * se, value + 2 * se, color=".86")
        ax.axvline(value, color=".3", linewidth=0.8, linestyle="--")
        if estimand == "Background reverse":
            ax.axvline(0, color=".6", linewidth=0.7, linestyle=":")
        subset = data[
            (data.estimand == estimand) & (data.reference_type == GAUSSIAN_REFERENCE)
        ]
        for j, (method, color) in enumerate(
            zip(methods, (BLUE, GREEN, ".4", PINK, ORANGE))
        ):
            points(ax, subset.loc[subset.method == method, "estimate"], j, color)
        ax.set_title(estimand)
        finish_axis(ax, labels, "Estimate (bits)")
    save(fig, figs / "information_benchmarks.png")


def write_protocol(path):
    rows = []
    for name, family in zip(ESTIMANDS, PRIMARY):
        rows.append(
            dict(
                estimand=name,
                target=family.target_key,
                source=family.sources[0].key,
                conditioning=family.condition_key,
                generation_indicators=True,
            )
        )
    for factor, family in zip(("Epigenetic", "Background"), PRIMARY):
        rows.append(
            dict(
                estimand=f"{factor} marginal prediction",
                target=family.target_key,
                source=family.sources[0].key,
                conditioning="None",
                generation_indicators=False,
            )
        )
    for factor, family in zip(("Epigenetic", "Background"), PRIMARY):
        rows.append(
            dict(
                estimand=f"{factor} common-target forward (pilot)",
                target=PRIMARY[0].target_key,
                source=family.sources[0].key,
                conditioning=PRIMARY[0].condition_key,
                generation_indicators=True,
            )
        )
    family = FAMILIES[4]
    for name, target in (
        ("Next-generation ELC PID and KWII", family.target_key),
        ("Phenotype (0,0) PID and KWII", "indicator_variant_00"),
    ):
        rows.append(
            dict(
                estimand=name,
                target=target,
                source="+".join(s.key for s in family.sources),
                conditioning=family.condition_key,
                generation_indicators=True,
            )
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def write_outputs(source, baseline, pooled, final, *, figures=True):
    seeds = read_seeds(source / "seeds.csv")
    if len(seeds) != 50 or len(set(seeds)) != 50:
        raise ValueError("Expected 50 distinct classification seeds")
    out = final
    out.mkdir(parents=True, exist_ok=True)
    traits = by_seed(source, seeds, "traits", ["method", "trait"], 14)
    info = by_seed(source, seeds, "information", ["estimand", "method"], 14)
    decisions = by_seed(source, seeds, "classification", ["method", "factor"], 20)
    check_classification(info, decisions)
    performance = classification_summary(decisions)
    match_summary(
        performance, pd.read_csv(source / "classification_performance.csv"), ["method"]
    )
    refs = pd.read_csv(baseline / "references.csv")
    reference_seeds = read_seeds(baseline / "reference_seeds.csv")
    if len(set(reference_seeds)) != 32 or set(seeds).intersection(reference_seeds):
        raise ValueError(
            "The 32 reference seeds must be distinct from the 50 analysis seeds"
        )
    exact = refs[refs.reference_type == "Analytic CMI"]
    assert (
        len(exact) == 1
        and exact.estimand.iloc[0] == "Background reverse"
        and exact.reference.iloc[0] == 0
    )
    values, accuracy = benchmark(info, refs)
    match_summary(
        accuracy,
        pd.read_csv(source / "bias_rmse_coverage.csv"),
        ["estimand", "method", "reference_type"],
    )
    pid = pd.concat(
        [pd.read_csv(out / "pid_replicates" / f"{seed}.csv") for seed in seeds],
        ignore_index=True,
    )
    if (
        len(pid) != 100
        or pid.duplicated(["seed", "target"]).any()
        or set(pid.seed) != set(seeds)
    ):
        raise ValueError("Expected both PID targets for every classification seed")
    expected_dimensions = {"Next-generation ELC": 105, "Phenotype (0,0)": 1}
    if (
        not pid.trait_results_reproduced.all()
        or not (pid.n == 23000).all()
        or not (pid.target.map(expected_dimensions) == pid.target_dimension).all()
        or not (pid.source_1_dimension == 10).all()
        or not (pid.source_2_dimension == 15).all()
    ):
        raise ValueError(
            "Unexpected sample or source/target dimensions in the PID reruns"
        )
    check_kwii(pid)
    pid_long = pid.melt(
        id_vars=["seed", "target"],
        value_vars=list(PID_METRICS),
        var_name="metric",
        value_name="bits",
    )
    pid_summary = summarize_estimates(pid_long, ["target", "metric"], "bits")
    pid_summary["estimate"] = pid_summary.metric.map(PID_METRICS)
    pid_summary["interpretation"] = np.where(
        pid_summary.metric.ne("heldout_kwii"),
        "Gaussian approximation",
        np.where(
            pid_summary.target.str.startswith("Phenotype"),
            "Held-out binary logistic log scores",
            "Held-out Gaussian log scores",
        ),
    )
    traits_summary, contrib, contrib_summary = trait_results(traits)
    scale = pd.read_csv(pooled / "publication_sample_size.csv")
    if (
        len(scale) != 20
        or not (scale.n_observations == 92000).all()
        or scale.duplicated(["replicate", "estimand"]).any()
    ):
        raise ValueError(
            "Expected five manuscript-size estimates for each of the four directions"
        )
    scale_values = scale.merge(refs, on="estimand", validate="many_to_many")
    scale_values["error"] = scale_values.estimate - scale_values.reference
    scale_summary = (
        scale_values.groupby(["estimand", "method", "reference_type"], sort=False)
        .agg(
            n_replicates=("estimate", "size"),
            reference_bits=("reference", "first"),
            reference_mc_se_bits=("reference_mc_se", "first"),
            mean_estimate_bits=("estimate", "mean"),
            bias_bits=("error", "mean"),
            sd_bits=("estimate", "std"),
            rmse_bits=("error", lambda e: np.sqrt(np.mean(e**2))),
        )
        .reset_index()
    )
    for file, data in {
        "quantitative_by_replicate": traits,
        "quantitative_summary": traits_summary,
        "incremental_r2_by_replicate": contrib,
        "incremental_r2_summary": contrib_summary,
        "pid_kwii_by_replicate": pid,
        "pid_kwii_summary": pid_summary,
        "classification_by_replicate": decisions,
        "classification_performance": performance,
        "information_by_replicate": values,
        "information_accuracy": accuracy,
        "publication_sample_size_by_replicate": scale_values,
        "publication_sample_size_summary": scale_summary,
        "references": refs,
    }.items():
        data.to_csv(out / f"{file}.csv", index=False)
    optional = [
        "bias_rmse_coverage",
        "intervention_comparison",
        "intervention_by_replicate",
        "additional_parent_prediction",
        "additional_parent_log_scores",
        "phenotype_observational_comparison",
    ]
    for name in optional:
        dest = f"pilot_{name}.csv"
        shutil.copyfile(baseline / f"{name}.csv", out / dest)
    write_protocol(out / "conditioning_design.csv")
    seed_groups = {
        "classification": seeds,
        "pilot": read_seeds(baseline / "seeds.csv"),
        "numerical_reference": reference_seeds,
        "additional_parent": read_seeds(baseline / "additional_parent_seeds.csv"),
    }
    for dataset, row in enumerate(scale.seeds.unique(), start=1):
        seed_groups[f"publication_sample_size_{dataset}"] = [
            int(seed) for seed in row.split(",")
        ]
    manifest = [
        {"analysis": analysis, "seed": seed}
        for analysis, group in seed_groups.items()
        for seed in group
    ]
    pd.DataFrame(manifest).to_csv(out / "seeds.csv", index=False)
    if figures:
        _setup_matplotlib()
        plt.rcParams.update(
            {
                "text.usetex": True,
                "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}",
                "font.family": "serif",
                "axes.unicode_minus": False,
            }
        )
        figures_dir = out / "figures"
        figures_dir.mkdir(exist_ok=True)
        classification_figure(performance, figures_dir)
        benchmark_figure(values, refs, figures_dir)
        pid_figure(pid, figures_dir)
        traits_figure(contrib, figures_dir)
        intervention_figure(
            pd.read_csv(baseline / "intervention_by_replicate.csv"), figures_dir
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("existing", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("publication_sample_size", type=Path)
    parser.add_argument("final", type=Path)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    write_outputs(
        args.existing,
        args.pilot,
        args.publication_sample_size,
        args.final,
        figures=not args.no_figures,
    )

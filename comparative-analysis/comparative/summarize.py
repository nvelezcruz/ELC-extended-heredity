from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from .run import GAUSSIAN, REGRESSION

BLUE = "#0072B2"
PINK = "#CC79A7"
ORANGE = "#D55E00"
GREEN = "#009E73"
FIG_DPI = 450


def _setup_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.5,
            "figure.titlesize": 10,
            "savefig.bbox": "tight",
        }
    )


def collect(path, name):
    files = sorted(
        p / f"{name}.csv"
        for p in (path / "replicates").iterdir()
        if (p / "runtime.csv").is_file()
    )
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def benchmark(info, refs):
    adjusted = []
    for scheme in ("row", "lineage"):
        rows = info[
            (info.estimand.isin(refs.estimand)) & (info.method == GAUSSIAN)
        ].copy()
        rows["method"] = f"Gaussian copula minus {scheme} baseline"
        for col in ("estimate", "ci_low", "ci_high"):
            rows[col] -= rows[f"{scheme}_null_mean"]
        adjusted.append(rows)
    data = pd.concat([info, *adjusted], ignore_index=True).merge(
        refs, on="estimand", how="left"
    )
    data["error"] = data.estimate - data.reference
    available = data[["reference", "ci_low", "ci_high"]].notna().all(axis=1)
    data["covered"] = np.where(
        available,
        (data.ci_low <= data.reference) & (data.ci_high >= data.reference),
        np.nan,
    )
    records = []
    for (estimand, method, kind), f in data.groupby(
        ["estimand", "method", "reference_type"], dropna=False, sort=False
    ):
        n = len(f)
        first = f.iloc[0]
        coverage = f.covered.dropna()
        coverage_interval = (
            binomtest(int(coverage.sum()), len(coverage)).proportion_ci()
            if len(coverage)
            else None
        )
        records.append(
            dict(
                estimand=estimand,
                method=method,
                reference_type=kind,
                n_replicates=n,
                reference_bits=first.reference,
                reference_mc_se_bits=first.reference_mc_se,
                mean_estimate_bits=f.estimate.mean(),
                bias_bits=f.error.mean(),
                sd_bits=f.estimate.std(),
                rmse_bits=np.sqrt(np.mean(f.error**2)),
                coverage_95=coverage.mean(),
                n_intervals=len(coverage),
                coverage_low=coverage_interval.low if coverage_interval else np.nan,
                coverage_high=coverage_interval.high if coverage_interval else np.nan,
            )
        )
    return data, pd.DataFrame(records)


def classification_summary(data):
    rows = []
    for method, df in data.groupby("method", sort=False):
        epi = df[df.hereditary]
        bg = df[~df.hereditary]
        sensitivity = epi.predicted_hereditary.mean()
        false_positive = bg.predicted_hereditary.mean()
        specificity = 1 - false_positive
        sens_interval = binomtest(
            int(epi.predicted_hereditary.sum()), len(epi)
        ).proportion_ci()
        spec_interval = binomtest(
            int((~bg.predicted_hereditary).sum()), len(bg)
        ).proportion_ci()
        rows.append(
            dict(
                method=method,
                n_replicates=len(epi),
                epigenetic_correct=int(epi.predicted_hereditary.sum()),
                background_false_positives=int(bg.predicted_hereditary.sum()),
                sensitivity=sensitivity,
                false_positive_rate=false_positive,
                specificity=specificity,
                balanced_accuracy=(sensitivity + specificity) / 2,
                sensitivity_low=sens_interval.low,
                sensitivity_high=sens_interval.high,
                specificity_low=spec_interval.low,
                specificity_high=spec_interval.high,
            )
        )
    return pd.DataFrame(rows)


def dot_plot(ax, x, low, high, color, offset, label):
    x, low, high = map(np.asarray, (x, low, high))
    ax.errorbar(
        x,
        np.arange(len(x)) + offset,
        xerr=np.maximum(0, [x - low, high - x]),
        color=color,
        fmt="o",
        markersize=3.2,
        linewidth=0.7,
        capsize=1.8,
        label=label,
        zorder=3,
    )


def save(fig, path):
    fig.savefig(path, dpi=FIG_DPI, facecolor="white")
    plt.close(fig)


def classification_figure(rows, output):
    fig, ax = plt.subplots(
        figsize=(5.75, 3.45 if len(rows) > 8 else 3.2), constrained_layout=True
    )
    labels = rows.method.str.replace("original permutations", "original", regex=False)
    labels = labels.str.replace("lineage permutations", "lineage", regex=False)
    labels = labels.str.replace(
        "regularized Gaussian regression", "ridge Gaussian regression", regex=False
    )
    dot_plot(
        ax,
        rows.sensitivity,
        rows.sensitivity_low,
        rows.sensitivity_high,
        BLUE,
        -0.12,
        "Sensitivity",
    )
    dot_plot(
        ax,
        rows.specificity,
        rows.specificity_low,
        rows.specificity_high,
        PINK,
        0.12,
        "Specificity",
    )
    ax.set(
        yticks=np.arange(len(labels)),
        yticklabels=labels,
        xlabel="Fraction of simulation replicates",
        xlim=(-0.035, 1.035),
        title=f"Hereditary factor identification ({rows.n_replicates.iloc[0]} replicates)",
    )
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2, frameon=False)
    ax.grid(axis="x", alpha=0.23)
    save(fig, output / "hereditary_factor_classification.png")


def benchmark_figure(info, refs, output):
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 3.85), constrained_layout=True)
    primary = refs[refs.reference_type == "Gaussian projection Monte Carlo"]
    order = [
        "Epigenetic forward",
        "Background forward",
        "Epigenetic reverse",
        "Background reverse",
    ]
    primary = primary.set_index("estimand").loc[order].reset_index()
    for ax, ref in zip(axes.flat, primary.itertuples(index=False)):
        ax.axvspan(
            ref.reference - 2 * ref.reference_mc_se,
            ref.reference + 2 * ref.reference_mc_se,
            color=".86",
        )
        ax.axvline(ref.reference, color=".30", linestyle="--", linewidth=0.9)
        if ref.estimand == "Background reverse":
            ax.axvline(0, color=".65", linestyle=":", linewidth=1)
        methods = [(GAUSSIAN, BLUE), (REGRESSION, PINK)]
        ridge = "Regularized Gaussian regression (0.1)"
        if (info.method == ridge).any():
            methods.append((ridge, GREEN))
        methods.append(("Gaussian copula minus row baseline", ".4"))
        for j, (method, color) in enumerate(methods):
            if method == "Gaussian copula minus row baseline":
                rows = info[
                    (info.estimand == ref.estimand) & (info.method == GAUSSIAN)
                ].copy()
                rows["estimate"] -= rows.row_null_mean
            else:
                rows = info[(info.estimand == ref.estimand) & (info.method == method)]
            ax.scatter(
                rows.estimate,
                j + np.linspace(-0.15, 0.15, len(rows)),
                s=9,
                c=color,
                alpha=0.65,
            )
            ax.plot(rows.estimate.mean(), j, marker="D", markersize=4, color=color)
        labels = [
            method.replace(ridge, "Regularized regression").replace(
                "Gaussian copula minus row baseline", "Copula minus baseline"
            )
            for method, _ in methods
        ]
        ax.set(
            yticks=range(len(methods)),
            yticklabels=labels,
            title=ref.estimand,
            xlabel="Estimate (bits)",
            ylim=(len(methods) - 0.58, -0.42),
        )
        ax.grid(axis="x", alpha=0.2)
    save(fig, output / "information_benchmarks.png")


def kwii_figure(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.8), constrained_layout=True)
    columns = [
        "redundancy_bits",
        "unique_source_1_bits",
        "unique_source_2_bits",
        "synergy_bits",
        "pid_synergy_minus_redundancy",
        "heldout_kwii",
    ]
    labels = [
        "Redundancy",
        "Unique epigenetic",
        "Unique ecological",
        "Synergy",
        "Synergy minus redundancy",
        "Held-out KWII",
    ]
    for ax, (target, data) in zip(axes, rows.groupby("target", sort=False)):
        for j, (col, color) in enumerate(
            zip(columns, [BLUE, GREEN, ORANGE, PINK, ".4", ".15"])
        ):
            x = data[col].to_numpy()
            ax.scatter(
                x, j + np.linspace(-0.15, 0.15, len(x)), color=color, alpha=0.62, s=9
            )
            ax.plot(x.mean(), j, color=color, marker="D", markersize=4)
        ax.axvline(0, color=".55", linewidth=0.8)
        ax.set(
            yticks=np.arange(len(labels)),
            yticklabels=labels,
            title=target,
            xlabel="Information (bits)",
        )
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.2)
    save(fig, output / "kwii_pid_comparison.png")


def intervention_figure(data, output):
    fig, ax = plt.subplots(figsize=(5.15, 2.75), constrained_layout=True)
    order = ["Unchanged", "Increase", "Decrease"]
    for method, marker, color, delta in (
        ("Direct simulation", "o", BLUE, -0.16),
        ("Logistic regression", "s", PINK, 0.0),
        ("Independent simulator draws", "D", ".3", 0.16),
    ):
        for x, quantity in enumerate(order):
            rows = data[data.quantity == quantity]
            if method == "Independent simulator draws":
                values = rows[rows.method == "Direct simulation"].reference
            else:
                values = rows[rows.method == method].estimate
            ax.scatter(
                np.full(len(values), x + delta),
                values,
                color=color,
                s=11,
                alpha=0.4,
                marker=marker,
            )
            ax.plot(
                x + delta,
                values.mean(),
                marker=marker,
                color=color,
                markersize=4.5,
                label=method if x == 0 else None,
            )
    ax.set(
        xticks=range(len(order)),
        xticklabels=order,
        ylim=(0, 1),
        ylabel="Probability of early maturation and high growth",
        xlabel="Epigenetic intervention",
        title="Reconstruction of phenotype (1,1)",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3)
    save(fig, output / "phenotype_interventions.png")


def summarize(path, ref_dir, classification_only=False):
    _setup_matplotlib()
    decisions = collect(path, "classification")
    ridge_path = path / "regularized_regression_sensitivity.csv"
    if ridge_path.is_file():
        ridge = pd.read_csv(ridge_path)
        ridge = ridge[ridge.ridge_penalty == 0.1].copy()
        ridge[["factor", "direction"]] = ridge.estimand.str.split(expand=True)
        ridge["detected"] = ridge.one_sided_p <= 0.05
        ridge = ridge.pivot(
            index=["seed", "factor"], columns="direction", values="detected"
        ).reset_index()
        ridge["hereditary"] = ridge.factor == "Epigenetic"
        for method, predictions in (
            ("Forward regularized Gaussian regression", ridge.forward),
            (
                "Reciprocal regularized Gaussian regression",
                ridge.forward & ridge.reverse,
            ),
        ):
            rows = ridge[["seed", "factor", "hereditary"]].assign(
                method=method, predicted_hereditary=predictions
            )
            decisions = pd.concat([decisions, rows], ignore_index=True)
    decisions.to_csv(path / "classification_by_replicate.csv", index=False)
    performance = classification_summary(decisions)
    performance.to_csv(path / "classification_performance.csv", index=False)
    figures = path / "figures"
    figures.mkdir(exist_ok=True)
    classification_figure(performance, figures)
    info = collect(path, "information")
    if classification_only:
        info.to_csv(path / "information_by_replicate.csv", index=False)
        info.groupby(["estimand", "method"], sort=False).estimate.agg(
            ["count", "mean", "std"]
        ).to_csv(path / "information_summary.csv")
        if not ref_dir:
            return
    if ridge_path.is_file() and not classification_only:
        ridge = pd.read_csv(ridge_path)
        ridge["method"] = ridge.ridge_penalty.map(
            lambda x: f"Regularized Gaussian regression ({x:g})"
        )
        info = pd.concat([info, ridge], ignore_index=True)
    refs = pd.read_csv(ref_dir / "references.csv")
    estimates, summary = benchmark(info, refs)
    estimates.to_csv(path / "ground_truth_and_estimates.csv", index=False)
    summary.to_csv(path / "bias_rmse_coverage.csv", index=False)
    if classification_only:
        return
    traits = collect(path, "traits")
    traits.to_csv(path / "trait_prediction_by_replicate.csv", index=False)
    traits.groupby(["method", "trait"], sort=False)[
        ["r2", "rmse", "delta_r2_vs_parent", "delta_r2_vs_full", "slope"]
    ].agg(["mean", "std"]).to_csv(path / "trait_prediction_summary.csv")
    collect(path, "phenotype_prediction").to_csv(
        path / "phenotype_prediction.csv", index=False
    )
    kwii = collect(path, "kwii_pid")
    kwii.to_csv(path / "kwii_pid.csv", index=False)
    kwii_figure(kwii, figures)
    benchmark_figure(info, refs, figures)
    if (path / "intervention_by_replicate.csv").is_file():
        intervention_figure(
            pd.read_csv(path / "intervention_by_replicate.csv"), figures
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--classification-only", action="store_true")
    args = parser.parse_args()
    ref_dir = (
        args.references if args.classification_only else args.references or args.results
    )
    summarize(args.results, ref_dir, args.classification_only)

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import t
from threadpoolctl import threadpool_limits

from src.corrected_numerical_audit import (
    CmiFamily,
    CorrectedAuditConfig,
    SourceBlock,
    _family_estimates_from_cov,
    _gaussian_mi_from_residuals,
    _run_delta_g_pid,
    conditional_residuals_for_pid,
    continuous_families,
    generation_design,
)
from src.final_numerical_audit import build_analysis_table, simulate_final_seed
from src.corrected_pilot_model import level_segment_indices, reproductive_indices
from src.inter_elc_arm import (
    InterELCSourceMeans,
    build_inter_elc_table,
    scaled_epigenetic_B,
    simulate_inter_elc_seed,
)
from .design import (
    read_seeds,
    read_settings,
    simulator_settings,
    write_seeds,
    write_settings,
)
from .estimators import (
    cluster_interval,
    folds,
    gaussian_scores,
    grouped_log_gains,
    heldout_r2,
    information_fit,
    normal_covariance,
    normal_scores,
    score_inputs,
)

FAMILIES = continuous_families()
PRIMARY = FAMILIES[:4]
COMMON_Y = "target_remainder_without_epigenetic"
COMMON_Z = "history_remainder_without_epigenetic"
EPI = "source_epigenetic"
ECO = "source_ecological"
BG = "source_background"
FOCAL = "nu_early_maturation_high_growth"
OTHER = "non_early_maturation_low_growth"
GAUSSIAN = "Gaussian copula"
REGRESSION = "Gaussian regression"


def config_for(seeds):
    from src.recalibration_audit import calibration_candidates

    overrides = calibration_candidates()["C13_robust_complete_graph_recovery"]
    return CorrectedAuditConfig(seeds=tuple(seeds), parameter_overrides=overrides)


def seed_list(n, stream, offset=0):
    if stream == 1 and offset == 0 and n == 5:
        return [540507659, 1524997125, 650155717, 442606174, 1290196499]
    if stream == 2 and offset == 0 and n == 32:
        return [
            1227163066,
            1956504065,
            1034686696,
            1961237930,
            1628874753,
            56450687,
            420041296,
            1389182029,
            1640305998,
            998762593,
            427616560,
            969858832,
            1652308236,
            1187232603,
            854368218,
            775010864,
            245741764,
            1658230909,
            350795093,
            1456541536,
            717961139,
            1126325370,
            7637949,
            1936261580,
            649476479,
            1670582273,
            417127192,
            508562126,
            1196290083,
            2116713766,
            675305159,
            1272286680,
        ]
    if stream == 3 and offset == 0 and n == 5:
        return [1356922622, 3074450965, 3069904855, 1369893690, 3910772803]
    sequence = np.random.SeedSequence([20261207, stream])
    draws = sequence.spawn(n + offset)[offset:]
    values = [int(child.generate_state(1)[0]) for child in draws]
    if len(set(values)) != n:
        raise ValueError("Duplicate simulation seeds")
    return values


def regression_row(seed, name, values, groups):
    value, low, high, se = cluster_interval(values, groups)
    return dict(
        seed=seed,
        estimand=name,
        method=REGRESSION,
        estimate=value,
        ci_low=low,
        ci_high=high,
        one_sided_p=t.sf(value / se, len(np.unique(groups)) - 1),
    )


def primary_analysis(
    seed, table, splits, cache, n_perm, n_boot, *, classification_only=False
):
    info, calls = [], {}
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    for index, family in enumerate(PRIMARY):
        label = "Epigenetic" if index % 2 == 0 else "Background"
        kind = "Forward" if index < 2 else "Reverse"
        name = f"{label} {kind.lower()}"
        source = family.sources[0].key
        result = information_fit(table, family, n_perm, n_boot, rng)
        info.append(dict(seed=seed, estimand=name, method=GAUSSIAN, **result))
        scores, _ = grouped_log_gains(
            table, family.target_key, family.condition_key, [(source,)], splits, cache
        )
        reg = regression_row(seed, name, scores[0], table["meta"].unit_id)
        info.append(reg)
        calls[label, kind, "row"] = result["row_null_p"] <= 0.05
        calls[label, kind, "lineage"] = result["lineage_null_p"] <= 0.05
        calls[label, kind, "regression"] = reg["one_sided_p"] <= 0.05
        if classification_only:
            scores, _ = grouped_log_gains(
                table,
                family.target_key,
                family.condition_key,
                [(source,)],
                splits,
                cache,
                ridge=0.1,
            )
            ridge = regression_row(seed, name, scores[0], table["meta"].unit_id)
            info.append(dict(ridge, method="Regularized Gaussian regression"))
            calls[label, kind, "ridge"] = ridge["one_sided_p"] <= 0.05
        if kind == "Forward":
            marginal = replace(family, family=f"{name} marginal", condition_key="empty")
            result = information_fit(
                table, marginal, n_perm, n_boot, rng, marginal=True
            )
            info.append(
                dict(
                    seed=seed,
                    estimand=f"{label} marginal prediction",
                    method=GAUSSIAN,
                    **result,
                )
            )
            calls[label, "marginal"] = result["lineage_null_p"] <= 0.05
    if classification_only:
        return info, calls
    for label, source in (("Epigenetic", EPI), ("Background", BG)):
        if label == "Epigenetic":
            info.extend(
                {**r, "estimand": "Epigenetic common-target forward"}
                for r in tuple(info)
                if r["estimand"] == "Epigenetic forward"
            )
            continue
        fam = CmiFamily(
            "common",
            COMMON_Y,
            COMMON_Z,
            (SourceBlock("background", source),),
            (("common", ("background",)),),
            "",
        )
        result = information_fit(table, fam, n_perm, n_boot, rng)
        name = "Background common-target forward"
        info.append(dict(seed=seed, estimand=name, method=GAUSSIAN, **result))
        scores, _ = grouped_log_gains(
            table, COMMON_Y, COMMON_Z, [(source,)], splits, cache
        )
        info.append(regression_row(seed, name, scores[0], table["meta"].unit_id))
    return info, calls


def continuous_traits(data, config):
    life = data["full_time_series"]["life_history"]
    traits = np.stack([life[:, :, -1, 0], life[:, :, -1, 1]], axis=2)
    taus = range(config.source_tau_start, config.source_tau_stop + 1)
    return (
        np.vstack([traits[:, tau] for tau in taus]),
        np.vstack([traits[:, tau + 1] for tau in taus]),
    )


def quantitative(seed, data, table, config, splits, calls):
    parent, child = continuous_traits(data, config)
    meta = table["meta"]
    base = np.column_stack([parent, generation_design(meta)])
    epi, eco, bg = [table[k] for k in (EPI, ECO, BG)]
    both = np.column_stack([base, epi, eco, bg])
    # The last entries of each segment are the two/three reproductive coordinates.
    products = (epi[:, -2:, None] * eco[:, None, -3:]).reshape(len(meta), -1)
    designs = {
        "Parent traits": base,
        "All factor blocks": both,
        "All factor blocks + interaction": np.column_stack([both, products]),
        "Without epigenetic": np.column_stack([base, eco, bg]),
        "Without ecological": np.column_stack([base, epi, bg]),
        "Without background": np.column_stack([base, epi, eco]),
    }
    base_fit = heldout_r2(child, base, splits)
    full_fit = heldout_r2(child, both, splits)
    rows = []
    for name, design in designs.items():
        r2, loss = (
            base_fit
            if name == "Parent traits"
            else (
                full_fit
                if name == "All factor blocks"
                else heldout_r2(child, design, splits)
            )
        )
        for j, trait in enumerate(("Final maturation", "Final growth")):
            rows.append(
                dict(
                    seed=seed,
                    method=name,
                    trait=trait,
                    r2=r2[j],
                    rmse=np.sqrt(loss[:, j].mean()),
                    delta_r2_vs_parent=r2[j] - base_fit[0][j],
                    delta_r2_vs_full=r2[j] - full_fit[0][j],
                )
            )
        if name in ("Without epigenetic", "Without background"):
            gain = ((loss - full_fit[1]) / child.var(axis=0)).mean(axis=1)
            calls[name.split()[-1].capitalize(), "traits"] = (
                cluster_interval(gain, meta.unit_id)[1] > 0
            )
    centered = parent - parent.mean(axis=0)
    slopes = (centered * (child - child.mean(axis=0))).sum(axis=0) / (
        centered**2
    ).sum(axis=0)
    for j, trait in enumerate(("Final maturation", "Final growth")):
        rows.append(
            dict(
                seed=seed,
                method="Unadjusted parent–offspring slope",
                trait=trait,
                slope=slopes[j],
            )
        )
    return rows


def decisions(seed, calls):
    rows = []
    for label in ("Epigenetic", "Background"):
        results = {
            "Marginal MI": calls[label, "marginal"],
            "Forward TE (original permutations)": calls[label, "Forward", "row"],
            "Forward TE (lineage permutations)": calls[label, "Forward", "lineage"],
            "Trait regression": calls[label, "traits"],
            "Reciprocal TE (original permutations)": calls[label, "Forward", "row"]
            and calls[label, "Reverse", "row"],
            "Reciprocal TE (lineage permutations)": calls[label, "Forward", "lineage"]
            and calls[label, "Reverse", "lineage"],
            "Forward Gaussian regression": calls[label, "Forward", "regression"],
            "Reciprocal Gaussian regression": calls[label, "Forward", "regression"]
            and calls[label, "Reverse", "regression"],
        }
        if (label, "Forward", "ridge") in calls:
            results["Forward regularized Gaussian regression"] = calls[
                label, "Forward", "ridge"
            ]
            results["Reciprocal regularized Gaussian regression"] = (
                calls[label, "Forward", "ridge"] and calls[label, "Reverse", "ridge"]
            )
        rows.extend(
            dict(
                seed=seed,
                factor=label,
                hereditary=label == "Epigenetic",
                method=name,
                predicted_hereditary=bool(prediction),
            )
            for name, prediction in results.items()
        )
    return rows


def kwii_and_phenotype(seed, table, splits, cache, config):
    family = FAMILIES[4]
    target, condition = table[family.target_key], table[family.condition_key]
    epi, eco = table[EPI], table[ECO]
    meta = table["meta"]
    events = table["variant_label"] == OTHER
    rows = []
    sources = [(EPI,), (ECO,), (EPI, ECO)]
    for label, y, event in (
        ("Next-generation ELC", target, None),
        ("Phenotype (0,0)", events[:, None].astype(float), events),
    ):
        residual_y, residual_e, residual_o = conditional_residuals_for_pid(
            y, epi, eco, condition, meta
        )
        pid = _run_delta_g_pid(residual_y, residual_e, residual_o, config)
        gaussian = [
            _gaussian_mi_from_residuals(residual_y, s, 0)
            for s in (residual_e, residual_o, np.column_stack([residual_e, residual_o]))
        ]
        net = pid["synergy_bits"] - pid["redundancy_bits"]
        identity = (
            pid["matched_joint_information_bits"]
            - pid["source_1_information_bits"]
            - pid["source_2_information_bits"]
        )
        if abs(net - identity) > 1e-8:
            raise ValueError("PID marginal information is inconsistent with its atoms")
        scores, _ = grouped_log_gains(
            table,
            family.target_key,
            family.condition_key,
            sources,
            splits,
            cache,
            event=event,
        )
        kwii, lo, hi, _ = cluster_interval(
            scores[2] - scores[0] - scores[1], meta.unit_id
        )
        rows.append(
            dict(
                seed=seed,
                target=label,
                **pid,
                pid_synergy_minus_redundancy=net,
                gaussian_kwii=gaussian[2] - gaussian[0] - gaussian[1],
                matched_identity_error=identity - net,
                heldout_kwii=kwii,
                heldout_kwii_low=lo,
                heldout_kwii_high=hi,
                heldout_epi_bits=scores[0].mean(),
                heldout_eco_bits=scores[1].mean(),
                heldout_joint_bits=scores[2].mean(),
            )
        )
    event = table["variant_label"] == FOCAL
    gains, focal = grouped_log_gains(
        table, None, COMMON_Z, [(EPI,)], splits, cache, event=event
    )
    phenotype = []
    for name, values, groups in (
        ("Binary log-score gain", gains[0], meta.unit_id),
        (
            "Log probability ratio among (1,1)",
            focal[0, event],
            meta.unit_id.to_numpy()[event],
        ),
    ):
        est, lo, hi, se = cluster_interval(values, groups)
        phenotype.append(
            dict(seed=seed, quantity=name, estimate_bits=est, low_bits=lo, high_bits=hi)
        )
    return rows, phenotype


def inter_elc_analysis(seeds, config, output):
    # C13 calibration output, fixed before the published additional-parent evaluation.
    source_means = InterELCSourceMeans(
        epigenetic=(0.27358190962659645, -0.05532906019137241),
        log_microbiome=(
            0.4961786289660367,
            -0.09192945761771547,
            -0.7752253358844494,
            -0.6546056937442907,
            -0.0010349915793699972,
        ),
        ecological=(1.1122048159788398, 0.7622953428408888, 0.933770156469645),
    )
    inputs = []
    for seed in seeds:
        data = simulate_inter_elc_seed(
            seed, config, scaled_epigenetic_B(0.5), source_means
        )
        table = build_inter_elc_table([data], config)
        _, child = continuous_traits(data, config)
        keys = [
            f"source_dprime_{level}"
            for level in (
                "development",
                "microbiome",
                "life_history",
                "epigenetic",
                "ecological",
            )
        ]
        whole = np.column_stack([table[key] for key in keys])
        inputs.append(
            (
                child,
                table["history_full_elc"],
                generation_design(table["meta"]),
                table["source_dprime_epigenetic"],
                whole,
            )
        )
    y, history, gen, epi, whole = [np.vstack(x) for x in zip(*inputs)]
    ids = np.repeat(seeds, len(inputs[0][0]))
    splits = [
        (np.flatnonzero(ids != seed), np.flatnonzero(ids == seed)) for seed in seeds
    ]
    designs = {
        "Focal ELC history": np.column_stack([history, gen]),
        "Focal history + additional epigenetics": np.column_stack([history, gen, epi]),
        "Focal history + additional complete ELC": np.column_stack(
            [history, gen, whole]
        ),
    }
    rows = []
    for name, x in designs.items():
        _, loss = heldout_r2(y, x, splits)
        for seed in seeds:
            for j, trait in enumerate(("Final maturation", "Final growth")):
                selected = ids == seed
                mse = loss[selected, j].mean()
                rows.append(
                    dict(
                        seed=seed,
                        method=name,
                        trait=trait,
                        r2=1 - mse / y[selected, j].var(),
                        rmse=np.sqrt(mse),
                    )
                )
    pd.DataFrame(rows).to_csv(output / "additional_parent_prediction.csv", index=False)
    gains = []
    for seed, (train, test) in zip(seeds, splits):
        yt, yv = normal_scores(y[train], y[test])
        ht, hv = normal_scores(history[train], history[test])
        ht, hv = np.column_stack([ht, gen[train]]), np.column_stack([hv, gen[test]])
        baseline = gaussian_scores(yt, yv, ht, hv)
        for name, block in (
            ("Additional epigenetics", epi),
            ("Additional complete ELC", whole),
        ):
            st, sv = normal_scores(block[train], block[test])
            score = gaussian_scores(
                yt, yv, np.column_stack([ht, st]), np.column_stack([hv, sv])
            )
            gains.append(
                dict(
                    seed=seed,
                    added_block=name,
                    heldout_gain_bits=(score - baseline).mean(),
                )
            )
    pd.DataFrame(gains).to_csv(output / "additional_parent_log_scores.csv", index=False)


def reference_analysis(seeds, config, output):
    families = (
        *PRIMARY,
        CmiFamily(
            "common",
            COMMON_Y,
            COMMON_Z,
            (SourceBlock("background", BG),),
            (("common", ("background",)),),
            "",
        ),
    )
    names = (
        "Epigenetic forward",
        "Background forward",
        "Epigenetic reverse",
        "Background reverse",
        "Background common-target forward",
    )
    records = [[] for _ in families]
    slices_list = []
    for seed in seeds:
        data = simulate_final_seed(seed, config)
        table = build_analysis_table([data], config)
        del data
        slices_list = []
        for family, covariance in zip(families, records):
            cov, slices = normal_covariance(table, family)
            covariance.append(cov)
            slices_list.append(slices)
        del table
        print(f"Reference seed {seed} complete", flush=True)
    rows = []
    for name, family, covariance, slices in zip(names, families, records, slices_list):

        def estimate(cov):
            return next(iter(_family_estimates_from_cov(cov, slices, family).values()))

        n = len(covariance)
        total = sum(covariance)
        point = estimate(total / n)

        def jackknife(block):
            n_block = len(block)
            total_block = sum(block)
            raw = estimate(total_block / n_block)
            loo = np.array([estimate((total_block - c) / (n_block - 1)) for c in block])
            se = np.sqrt((n_block - 1) / n_block * np.sum((loo - loo.mean()) ** 2))
            return raw + (n_block - 1) * (raw - loo.mean()), se

        reference, se = jackknife(covariance)
        rows.append(
            dict(
                estimand=name,
                reference_type="Gaussian projection Monte Carlo",
                reference=reference,
                reference_mc_se=se,
                reference_n_seeds=n,
                uncorrected_reference=point,
                first_half=jackknife(covariance[: n // 2])[0],
                second_half=jackknife(covariance[n // 2 :])[0],
            )
        )
    rows.append(dict(rows[0], estimand="Epigenetic common-target forward"))
    rows.append(
        dict(
            estimand="Background reverse",
            reference_type="Analytic CMI",
            reference=0.0,
            reference_mc_se=0.0,
        )
    )
    pd.DataFrame(rows).to_csv(output / "references.csv", index=False)


def replicate(task):
    seed, config, output, n_perm, n_boot, classification_only = task
    dest = output / "replicates" / str(seed)
    if (dest / "runtime.csv").is_file():
        return
    with threadpool_limits(limits=2):
        dest.mkdir(parents=True, exist_ok=True)
        start = perf_counter()
        data = simulate_final_seed(seed, config)
        print(f"Seed {seed}: simulated in {perf_counter()-start:.1f} s", flush=True)
        table = build_analysis_table([data], config)
        table["empty"] = np.empty((len(table["meta"]), 0))
        splits = folds(table["meta"])
        keys = [
            key
            for family in FAMILIES[:5]
            for key in (
                family.target_key,
                family.condition_key,
                *[s.key for s in family.sources],
            )
        ]
        cache = score_inputs(table, keys, splits)
        information, calls = primary_analysis(
            seed,
            table,
            splits,
            cache,
            n_perm,
            n_boot,
            classification_only=classification_only,
        )
        traits = quantitative(seed, data, table, config, splits, calls)
        results = [
            ("information", information),
            ("classification", decisions(seed, calls)),
            ("traits", traits),
        ]
        if not classification_only:
            kwii, phenotype = kwii_and_phenotype(seed, table, splits, cache, config)
            results.extend([("kwii_pid", kwii), ("phenotype_prediction", phenotype)])
        for name, rows in results:
            pd.DataFrame(rows).to_csv(dest / f"{name}.csv", index=False)
        elapsed = perf_counter() - start
        runtime = dest / "runtime.csv"
        temporary = runtime.with_suffix(".tmp")
        temporary.write_text(f"seconds\n{elapsed:.2f}\n", encoding="utf-8")
        temporary.replace(runtime)
        gc.collect()
        print(f"Seed {seed}: complete in {elapsed:.1f} s", flush=True)


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    seeds = seed_list(args.replicates, 1, args.seed_offset)
    config = config_for(seeds)
    if (
        level_segment_indices(config.pilot_config(seeds[0]))["background"][-1]
        != reproductive_indices(config.pilot_config(seeds[0]))["background"]
    ):
        raise ValueError(
            "The analytic zero requires the reproductive state in the conditioning segment"
        )
    settings = simulator_settings(config)
    settings.update(
        n_boot=str(args.bootstrap),
        n_permutations=str(args.permutations),
        classification_only=str(args.classification_only),
    )
    settings_path = output / "settings.csv"
    seeds_path = output / "seeds.csv"
    if (
        settings_path.exists()
        and read_settings(settings_path) != settings
        or seeds_path.exists()
        and read_seeds(seeds_path) != seeds
    ):
        raise ValueError(
            f"Existing run settings differ in {output}. Use another output directory."
        )
    write_settings(settings_path, settings)
    write_seeds(seeds_path, seeds)
    if args.reference:
        reference_seeds = seed_list(args.reference, 2)
        write_seeds(output / "reference_seeds.csv", reference_seeds)
        reference_analysis(reference_seeds, config, output)
    if args.reference_only:
        return
    if args.additional_parent:
        parent_seeds = seed_list(min(args.replicates, 5), 3)
        write_seeds(output / "additional_parent_seeds.csv", parent_seeds)
        inter_elc_analysis(parent_seeds, config, output)
    if args.additional_parent_only:
        return
    tasks = [
        (
            seed,
            config,
            output,
            args.permutations,
            args.bootstrap,
            args.classification_only,
        )
        for seed in seeds
    ]
    if args.workers == 1:
        for task in tasks:
            replicate(task)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for _ in pool.map(replicate, tasks):
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--replicates", type=int, default=5)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--classification-only", action="store_true")
    parser.add_argument("--permutations", type=int, default=500)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--reference", type=int, default=0)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--additional-parent", action="store_true")
    parser.add_argument("--additional-parent-only", action="store_true")
    args = parser.parse_args()
    if (
        args.replicates < 1
        or args.workers < 1
        or args.permutations < 19
        or (
            args.bootstrap < 2
            and not (args.classification_only and args.bootstrap == 0)
        )
        or 0 < args.reference < 4
    ):
        parser.error(
            "Require at least one replicate, 19 permutations, two bootstrap draws, and four reference seeds when used."
        )
    with threadpool_limits(limits=2):
        run(args)

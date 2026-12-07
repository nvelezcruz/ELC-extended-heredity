from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtri
from scipy.stats import norm, rankdata, t
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.corrected_numerical_audit import (
    _cluster_summaries_from_joint,
    _cov,
    _family_estimates_from_cov,
    _family_residual_joint,
    _ranked_joint_arrays,
    generation_design,
)


def folds(meta):
    groups = meta.unit_id.to_numpy()
    return list(GroupKFold(5).split(groups, groups=groups))


def normal_scores(train, test):
    sorted_train = np.sort(train.T, axis=1)
    train_rank = rankdata(train, axis=0) - 0.5
    test_rank = np.column_stack(
        [
            (
                np.searchsorted(col, values, side="left")
                + np.searchsorted(col, values, side="right")
            )
            / 2
            for col, values in zip(sorted_train, test.T)
        ]
    )
    n = len(train)
    return [
        ndtri(np.clip(rank / n, 0.5 / n, 1 - 0.5 / n))
        for rank in (train_rank, test_rank)
    ]


def score_inputs(table, keys, splits):
    return {
        key: [
            normal_scores(table[key][train], table[key][test]) for train, test in splits
        ]
        for key in dict.fromkeys(keys)
    }


def gaussian_scores(y_train, y_test, x_train, x_test, *, ridge=0.0):
    design, prediction = linear_predict(
        y_train, x_train, x_test, fitted=True, ridge=ridge
    )
    residual = y_train - design
    cov = residual.T @ residual / len(residual)
    chol = np.linalg.cholesky(cov + 1e-10 * np.eye(cov.shape[0]))
    errors = solve_triangular(chol, (y_test - prediction).T, lower=True)
    return -(np.log(np.diag(chol)).sum() + (errors**2).sum(axis=0) / 2) / np.log(2)


def linear_predict(y, x, x_test, *, fitted=False, ridge=0.0):
    x1 = np.column_stack([np.ones(len(x)), x])
    x2 = np.column_stack([np.ones(len(x_test)), x_test])
    gram = x1.T @ x1
    penalty = np.full(len(gram), 1e-8 + ridge * len(x))
    penalty[0] = 1e-8
    coef = np.linalg.solve(gram + np.diag(penalty), x1.T @ y)
    prediction = x2 @ coef
    return (x1 @ coef, prediction) if fitted else prediction


def cluster_interval(values, groups):
    ids, index = np.unique(groups, return_inverse=True)
    mean = float(np.mean(values))
    summed = np.bincount(index, weights=values - mean)
    se = np.sqrt((summed @ summed) * len(ids) / (len(ids) - 1)) / len(values)
    return (
        mean,
        mean - t.ppf(0.975, len(ids) - 1) * se,
        mean + t.ppf(0.975, len(ids) - 1) * se,
        se,
    )


def grouped_log_gains(
    table, y_key, z_key, source_sets, splits, cache, *, event=None, ridge=0.0
):
    meta = table["meta"]
    gen = generation_design(meta)
    scores = np.zeros((len(source_sets), len(meta)))
    focal = np.zeros_like(scores)
    for k, (train, test) in enumerate(splits):
        z_train, z_test = cache[z_key][k]
        z_train = np.column_stack([z_train, gen[train]])
        z_test = np.column_stack([z_test, gen[test]])
        if event is None:
            y_train, y_test = cache[y_key][k]
        for j, keys in enumerate([(), *source_sets]):
            x_train = np.column_stack([z_train, *[cache[key][k][0] for key in keys]])
            x_test = np.column_stack([z_test, *[cache[key][k][1] for key in keys]])
            if event is None:
                score = gaussian_scores(y_train, y_test, x_train, x_test, ridge=ridge)
            else:
                scale = StandardScaler().fit(x_train)
                model = LogisticRegression(C=0.35, max_iter=900)
                model.fit(scale.transform(x_train), event[train])
                p = np.clip(
                    model.predict_proba(scale.transform(x_test))[:, 1], 1e-12, 1 - 1e-12
                )
                score = np.log2(np.where(event[test], p, 1 - p))
                if j == 0:
                    base_logp = np.log2(p)
                else:
                    focal[j - 1, test] = np.log2(p) - base_logp
            if j == 0:
                baseline = score
            else:
                scores[j - 1, test] = score - baseline
    return scores, focal


def permuted_null(resid, split, meta, n_perm, rng):
    a, b = resid[:, :split].copy(), resid[:, split:].copy()
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    a = solve_triangular(np.linalg.cholesky(a.T @ a), a.T, lower=True)
    b = solve_triangular(np.linalg.cholesky(b.T @ b), b.T, lower=True).T
    if a.shape[0] < b.shape[1]:

        def statistic(cross):
            return -np.linalg.slogdet(np.eye(cross.shape[0]) - cross @ cross.T)[1] / (
                2 * np.log(2)
            )

    else:

        def statistic(cross):
            return -np.linalg.slogdet(np.eye(cross.shape[1]) - cross.T @ cross)[1] / (
                2 * np.log(2)
            )

    lineages = meta.lineage_id.to_numpy()
    n = len(np.unique(lineages))
    assert np.array_equal(lineages, np.tile(np.arange(n), len(meta) // n))
    index = np.arange(len(meta)).reshape(-1, n)
    phases = [np.arange(i, n, 37) for i in range(37)]
    blocked = np.zeros(n_perm)
    original = np.zeros(n_perm)

    def cross(order):
        if a.shape[0] >= b.shape[1]:
            return a @ b[order]
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        return a[:, inverse] @ b

    for i in range(n_perm):
        order = np.arange(n)
        for g in phases:
            order[g] = rng.permutation(g)
        row_order = rng.permuted(index, axis=1).ravel()
        original[i] = statistic(cross(row_order))
        blocked[i] = statistic(cross(index[:, order].ravel()))
    return original, blocked


def information_fit(table, family, n_perm, n_boot, rng, *, marginal=False):
    meta = table["meta"]
    joint, slices, _ = _ranked_joint_arrays(
        table, family, include_generation=not marginal
    )
    value = next(iter(_family_estimates_from_cov(_cov(joint), slices, family).values()))
    residual, _ = _family_residual_joint(joint, slices, family)
    row_null, blocked_null = permuted_null(
        residual, slices["target"].stop, meta, n_perm, rng
    )
    boot_seed = int(rng.integers(2**32))
    se = np.nan
    if n_boot:
        boot = bootstrap_values(
            residual, slices["target"].stop, meta, n_boot, seed=boot_seed
        )
        se = np.std(boot, ddof=1)
    result = {
        "estimate": value,
        "ci_low": value - norm.ppf(0.975) * se,
        "ci_high": value + norm.ppf(0.975) * se,
    }
    for name, null in (("row", row_null), ("lineage", blocked_null)):
        result[f"{name}_null_mean"] = null.mean()
        result[f"{name}_null_p"] = (1 + np.count_nonzero(null >= value)) / (
            1 + len(null)
        )
    return result


def bootstrap_values(residual, split, meta, n_boot, seed):
    # The original residual bootstrap, with covariance products evaluated in batches.
    ids, counts, sums, crosses = _cluster_summaries_from_joint(residual, meta)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot
    ).astype(float)
    d = residual.shape[1]
    result = []
    for start in range(0, n_boot, 64):
        w = weights[start : start + 64]
        n = w @ counts
        s = w @ sums
        cov = (w @ crosses.reshape(len(ids), d * d)).reshape(-1, d, d)
        cov -= s[:, :, None] * s[:, None, :] / n[:, None, None]
        # A common scale cancels in the three log determinants.
        determinants = [
            np.linalg.slogdet(c)[1]
            for c in (cov[:, :split, :split], cov[:, split:, split:], cov)
        ]
        result.extend(
            (determinants[0] + determinants[1] - determinants[2]) / (2 * np.log(2))
        )
    return np.array(result)


def normal_covariance(table, family):
    joint, slices, _ = _ranked_joint_arrays(table, family)
    return _cov(joint), slices


def heldout_r2(y, design, splits):
    prediction = np.zeros_like(y)
    for train, test in splits:
        scale = StandardScaler().fit(design[train])
        prediction[test] = linear_predict(
            y[train], scale.transform(design[train]), scale.transform(design[test])
        )
    sq_loss = (y - prediction) ** 2
    r2 = 1 - sq_loss.mean(axis=0) / y.var(axis=0)
    return r2, sq_loss

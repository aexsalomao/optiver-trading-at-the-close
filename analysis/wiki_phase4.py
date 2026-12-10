"""Reproduce the Phase 4 shrinkage, dependence and geometry benchmarks."""

import json

import numpy as np
from numpy.typing import NDArray
from sklearn.covariance import GraphicalLasso, LedoitWolf
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestNeighbors

type FloatArray = NDArray[np.float64]


def gaussian_nll(values: FloatArray, covariance: FloatArray) -> float:
    """Mean Gaussian negative log likelihood per coordinate for centered test values."""
    factor = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(factor, values.T)
    dimension = covariance.shape[0]
    log_determinant = 2 * np.log(np.diag(factor)).sum()
    quadratic = np.square(whitened).sum(axis=0).mean()
    return float(0.5 * (np.log(2 * np.pi) + (log_determinant + quadratic) / dimension))


def covariance_benchmark() -> dict[str, object]:
    """Compare three estimates on common independent samples in two regimes."""
    dimension = 40
    positions = np.arange(dimension)
    separation = np.abs(positions[:, None] - positions[None, :])
    populations = {
        "correlated_equal_variance": 0.6**separation,
        "independent_unequal_variance": np.diag(np.geomspace(0.1, 10, dimension)),
    }
    results = {}
    for seed, (regime, population) in enumerate(populations.items(), start=4001):
        rng = np.random.default_rng(seed)
        factor = np.linalg.cholesky(population)
        true_norm = np.linalg.norm(population, ord="fro")
        errors: dict[str, list[float]] = {"sample": [], "diagonal": [], "ledoit_wolf": []}
        nll: dict[str, list[float]] = {"diagonal": [], "ledoit_wolf": []}
        ranks = []
        shrinkage = []
        for _ in range(32):
            train = rng.standard_normal((24, dimension)) @ factor.T
            test = rng.standard_normal((256, dimension)) @ factor.T
            sample = train.T @ train / len(train)
            shrinkage_model = LedoitWolf(assume_centered=True).fit(train)
            estimates = {
                "sample": sample,
                "diagonal": np.diag(np.diag(sample)),
                "ledoit_wolf": shrinkage_model.covariance_,
            }
            ranks.append(np.linalg.matrix_rank(sample))
            shrinkage.append(shrinkage_model.shrinkage_)
            for name, estimate in estimates.items():
                errors[name].append(
                    float(np.linalg.norm(estimate - population, ord="fro") / true_norm)
                )
            for name in nll:
                nll[name].append(gaussian_nll(test, estimates[name]))
        np.testing.assert_equal(ranks, np.full(32, 24))
        results[regime] = {
            "sample_rank": int(max(ranks)),
            "ledoit_wolf_mean_shrinkage": float(np.mean(shrinkage)),
            "mean_relative_frobenius_error": {
                name: float(np.mean(values)) for name, values in errors.items()
            },
            "mean_test_nll_per_coordinate": {
                "sample": None,
                **{name: float(np.mean(values)) for name, values in nll.items()},
            },
        }
    return results


def partial_correlations(precision: FloatArray) -> FloatArray:
    """Convert off-diagonal precision entries to partial correlations."""
    scale = np.sqrt(np.diag(precision))
    return -precision / np.outer(scale, scale)


def edge_counts(found: NDArray[np.bool_], truth: NDArray[np.bool_]) -> dict[str, int | float]:
    """Score edge recovery over unique unordered pairs with a known graph."""
    true_positive = int(np.sum(found & truth))
    false_positive = int(np.sum(found & ~truth))
    false_negative = int(np.sum(~found & truth))
    return {
        "true_positives": true_positive,
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "f1": 2 * true_positive / (2 * true_positive + false_positive + false_negative),
    }


def dependence_benchmark() -> dict[str, object]:
    """Recover a Gaussian chain, then test a relationship outside that model."""
    dimension = 16
    positions = np.arange(dimension)
    separation = np.abs(positions[:, None] - positions[None, :])
    population = 0.65**separation
    factor = np.linalg.cholesky(population)
    rng = np.random.default_rng(4003)
    train = rng.standard_normal((160, dimension)) @ factor.T
    tuning = rng.standard_normal((256, dimension)) @ factor.T
    test = rng.standard_normal((256, dimension)) @ factor.T
    centered = train - train.mean(axis=0)
    sample = centered.T @ centered / len(train)
    models = [
        GraphicalLasso(alpha=alpha, assume_centered=True).fit(centered)
        for alpha in (0.01, 0.03, 0.06, 0.10, 0.20)
    ]
    tuning_centered = tuning - train.mean(axis=0)
    selected = min(models, key=lambda model: gaussian_nll(tuning_centered, model.covariance_))

    pairs = np.triu_indices(dimension, k=1)
    truth = separation[pairs] == 1
    population_partial = partial_correlations(np.linalg.inv(population))
    np.testing.assert_array_equal(np.abs(population_partial[pairs]) >= 0.10, truth)
    scores = {
        "pearson_as_edge_screen": np.corrcoef(train, rowvar=False),
        "unpenalized_partial": partial_correlations(np.linalg.inv(sample)),
        "graphical_lasso_partial": partial_correlations(selected.precision_),
    }
    test_centered = test - train.mean(axis=0)
    edge_recovery = {
        name: edge_counts(np.abs(matrix[pairs]) >= 0.10, truth) for name, matrix in scores.items()
    }

    rng = np.random.default_rng(4004)
    a = rng.standard_normal(640)
    b = a**2 - 1 + rng.normal(0, 0.2, len(a))
    predictors = {"linear": a.reshape(-1, 1), "quadratic": np.column_stack((a, a**2))}
    nonlinear_mse = {}
    for name, design in predictors.items():
        model = LinearRegression().fit(design[:320], b[:320])
        nonlinear_mse[name] = float(np.mean((b[320:] - model.predict(design[320:])) ** 2))

    return {
        "chain": {
            "selected_alpha": selected.alpha,
            "absolute_edge_threshold": 0.10,
            "true_edges": int(truth.sum()),
            "edge_recovery": edge_recovery,
            "test_nll_per_coordinate": {
                "unpenalized": gaussian_nll(test_centered, sample),
                "graphical_lasso": gaussian_nll(test_centered, selected.covariance_),
            },
        },
        "nonlinear_failure": {
            "train_pearson": float(np.corrcoef(a[:320], b[:320])[0, 1]),
            "test_mse": nonlinear_mse,
        },
    }


def local_energy_curve(
    reference: FloatArray, queries: FloatArray, scales: tuple[int, ...]
) -> FloatArray:
    """Fraction of neighborhoods with at least 90% local variance on one axis."""
    search = NearestNeighbors(n_neighbors=max(scales), algorithm="kd_tree").fit(reference)
    neighbors = reference[search.kneighbors(queries, return_distance=False)]
    fractions = []
    for count in scales:
        local = neighbors[:, :count, :]
        centered = local - local.mean(axis=1, keepdims=True)
        eigenvalues = np.linalg.eigvalsh(np.swapaxes(centered, 1, 2) @ centered)
        total_energy = eigenvalues.sum(axis=1)
        if np.any(total_energy <= 0):
            raise ValueError("Local variance is zero; this neighborhood has no resolved geometry.")
        energy = eigenvalues[:, -1] / total_energy
        fractions.append(float(np.mean(energy >= 0.9)))
    return np.array(fractions)


def permute_columns(values: FloatArray, rng: np.random.Generator) -> FloatArray:
    """Keep each sample marginal and independently exchange rows within each coordinate."""
    return np.column_stack([rng.permutation(column) for column in values.T])


def geometry_benchmark() -> dict[str, object]:
    """Calibrate multiscale local linearity against matched coordinate marginals."""
    scales = (8, 32, 96, 320)
    rng = np.random.default_rng(4005)
    theta = rng.uniform(0, 2 * np.pi, 640)
    circle = np.column_stack((np.cos(theta), np.sin(theta), np.zeros(len(theta))))
    circle += rng.normal(0, 0.02, circle.shape)
    independent = np.column_stack((rng.uniform(-1, 1, 640), rng.normal(0, 0.02, (640, 2))))
    results = {}
    for values, name in ((circle, "noisy_circle"), (independent, "independent_anisotropic")):
        reference, queries = values[:512], values[512:]
        observed = local_energy_curve(reference, queries, scales)
        null_curves = np.array(
            [
                local_energy_curve(
                    permute_columns(reference, rng), permute_columns(queries, rng), scales
                )
                for _ in range(99)
            ]
        )
        null_maxima = null_curves.max(axis=1)
        singular_values = np.linalg.svd(reference - reference.mean(axis=0), compute_uv=False)
        results[name] = {
            "global_first_axis_fraction": float(
                singular_values[0] ** 2 / np.sum(singular_values**2)
            ),
            "local_one_axis_fraction": observed.tolist(),
            "matched_null_mean_fraction": null_curves.mean(axis=0).tolist(),
            "null_max_95_percentile": float(np.quantile(null_maxima, 0.95, method="higher")),
            "max_curve_monte_carlo_p": float(
                (1 + np.sum(null_maxima >= observed.max())) / (1 + len(null_maxima))
            ),
        }
    return {"neighborhood_sizes": list(scales), "queries": 128, "results": results}


def main() -> None:
    results = {
        "covariance": covariance_benchmark(),
        "structured_dependence": dependence_benchmark(),
        "geometry": geometry_benchmark(),
    }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

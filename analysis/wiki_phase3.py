"""Reproduce the Phase 3 measurement, representation and monitoring cases."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

AGREEMENT_TOLERANCE = 0.05


def measured_wafer_case(data: Path) -> dict[str, object]:
    """Compare two study probes at the same wafer and run, not individual days."""
    lines = data.read_text(encoding="ascii").splitlines()
    header = next(
        (
            index
            for index, line in enumerate(lines)
            if line.split()[:3] == ["RUN", "WAFER", "PROBE"]
        ),
        None,
    )
    if header is None:
        raise ValueError("Could not locate the NIST MPC61.DAT measurement table.")
    values = np.loadtxt(lines[header + 2 :], usecols=(0, 1, 2, 7))
    readings = (
        pl.DataFrame(values, schema=["run", "wafer", "probe", "resistivity"], orient="row")
        .with_columns(pl.col("run", "wafer", "probe").cast(pl.Int64))
        .filter(pl.col("probe").is_in([1, 2362]))
        .group_by("run", "wafer", "probe")
        .agg(pl.col("resistivity").mean(), pl.len().alias("occasions"))
    )
    if readings.height != 20 or not (readings["occasions"] == 6).all():
        raise ValueError("Expected six occasions per wafer, run and selected probe.")
    pairs = (
        readings.pivot(on="probe", index=["run", "wafer"], values="resistivity")
        .sort(["run", "wafer"])
        .with_columns((pl.col("2362") - pl.col("1")).alias("difference"))
    )
    run_one = pairs.filter(pl.col("run") == 1)
    run_two = pairs.filter(pl.col("run") == 2)
    if run_one["wafer"].to_list() != run_two["wafer"].to_list():
        raise ValueError("The probes must be comparable for the same wafers across both runs.")
    training_difference = run_one["difference"].to_numpy()
    difference = run_two["difference"].to_numpy()
    if (
        len(difference) != 5
        or not np.isfinite(np.concatenate((training_difference, difference))).all()
    ):
        raise ValueError("Expected five complete, finite paired wafer means per run.")

    offset = float(training_difference.mean())
    other_wafer_offset = (training_difference.sum() - training_difference) / (
        len(training_difference) - 1
    )
    corrections = {
        "no_offset": difference,
        "run_one_same_wafers": difference - offset,
        "run_one_other_wafers": difference - other_wafer_offset,
    }
    return {
        "wafer_ids": run_two["wafer"].to_list(),
        "daily_averages": int(readings["occasions"].sum()),
        "run_two_correlation": float(np.corrcoef(run_two["1"], run_two["2362"])[0, 1]),
        "run_one_offset": offset,
        "tolerance_ohm_cm": AGREEMENT_TOLERANCE,
        "run_two": {
            name: {
                "mean_absolute_difference": float(np.mean(np.abs(errors))),
                "largest_absolute_difference": float(np.max(np.abs(errors))),
                "within_tolerance": int(np.sum(np.abs(errors) <= AGREEMENT_TOLERANCE)),
            }
            for name, errors in corrections.items()
        },
    }


def representation_case() -> dict[str, object]:
    """Test raw and PCA neighborhoods on row and parent-image partitions."""
    originals, labels = load_digits(return_X_y=True)
    rng = np.random.default_rng(2026)
    jitter = rng.normal(0, 0.35, size=(len(originals), 3, originals.shape[1]))
    views = np.concatenate((originals[:, None, :], originals[:, None, :] + jitter), axis=1)
    features = np.clip(views, 0, 16).reshape(-1, originals.shape[1])
    parent = np.repeat(np.arange(len(originals)), 4)
    targets = np.repeat(labels, 4)

    row_train, row_test = train_test_split(
        np.arange(len(features)), test_size=0.25, random_state=42, stratify=targets
    )
    parent_train, parent_test = train_test_split(
        np.arange(len(originals)), test_size=0.25, random_state=42, stratify=labels
    )
    grouped_train = np.flatnonzero(np.isin(parent, parent_train))
    grouped_test = np.flatnonzero(np.isin(parent, parent_test))
    np.testing.assert_array_equal(np.intersect1d(parent[grouped_train], parent[grouped_test]), [])

    results = {}
    for name, train, test in (
        ("row_split", row_train, row_test),
        ("parent_split", grouped_train, grouped_test),
    ):
        pca = PCA(n_components=16, svd_solver="full").fit(features[train])
        raw = KNeighborsClassifier(n_neighbors=1).fit(features[train], targets[train])
        encoded = KNeighborsClassifier(n_neighbors=1).fit(
            pca.transform(features[train]), targets[train]
        )
        held_out = pca.transform(features[test])
        neighbors = encoded.kneighbors(held_out, return_distance=False).ravel()
        seen = np.isin(parent[test], parent[train])
        results[name] = {
            "training_rows": len(train),
            "test_rows": len(test),
            "test_parents": len(np.unique(parent[test])),
            "test_rows_with_parent_seen": int(seen.sum()),
            "pca_test_nearest_same_parent": int((parent[train[neighbors]] == parent[test]).sum()),
            "raw_1nn_accuracy": float(raw.score(features[test], targets[test])),
            "pca_1nn_accuracy": float(encoded.score(held_out, targets[test])),
            "pca_training_variance_fraction": float(pca.explained_variance_ratio_.sum()),
        }
    return results


def delayed_label_case() -> dict[str, object]:
    """Compare cohort outcomes with fixed inputs and partially available labels."""
    population = 2000
    selected = np.arange(population) < 100
    reference = (np.arange(population) < 14) | (
        (np.arange(population) >= 100) & (np.arange(population) < 106)
    )
    recent = (np.arange(population) < 6) | (
        (np.arange(population) >= 100) & (np.arange(population) < 114)
    )
    available_day = np.full(population, 14)
    for group, early_count in (
        (selected & recent, 2),
        (selected & ~recent, 70),
        (~selected & recent, 4),
        (~selected & ~recent, 1410),
    ):
        available_day[np.flatnonzero(group)[:early_count]] = 7
    observed = available_day <= 7
    early_positives = int((observed & recent).sum())
    early_true_positives = int((observed & selected & recent).sum())
    pending_selected = int((~observed & selected).sum())
    pending_unselected = int((~observed & ~selected).sum())
    recall_bounds = (
        early_true_positives / (early_positives + pending_unselected),
        (early_true_positives + pending_selected) / (early_positives + pending_selected),
    )
    event_rate_bounds = (
        early_positives / population,
        (early_positives + pending_selected + pending_unselected) / population,
    )

    mature = {}
    for name, target in (("reference", reference), ("recent", recent)):
        true_positives = int((selected & target).sum())
        false_positives = int((selected & ~target).sum())
        false_negatives = int((~selected & target).sum())
        mature[name] = {
            "positives": int(target.sum()),
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "precision": true_positives / int(selected.sum()),
            "recall": true_positives / int(target.sum()),
            "cost_per_1000": 1000 * (false_positives + 10 * false_negatives) / population,
            "no_alert_cost_per_1000": 1000 * 10 * int(target.sum()) / population,
        }
    np.testing.assert_allclose(
        [mature["reference"]["recall"], mature["recent"]["recall"]], [0.7, 0.3]
    )
    np.testing.assert_equal(
        [int(observed.sum()), early_positives, pending_selected, pending_unselected],
        [1486, 6, 28, 486],
    )
    np.testing.assert_allclose(event_rate_bounds, [0.003, 0.26])
    np.testing.assert_allclose(recall_bounds, [2 / 492, 30 / 34])
    return {
        "cases_per_cohort": population,
        "alerts_per_cohort": int(selected.sum()),
        "mature": mature,
        "day_seven": {
            "labels_available": int(observed.sum()),
            "positive_labels_available": early_positives,
            "observed_true_positives": early_true_positives,
            "pending_alerted": pending_selected,
            "pending_unalerted": pending_unselected,
            "event_rate_bounds": event_rate_bounds,
            "recall_bounds": recall_bounds,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wafer-data", type=Path, help="Local NIST MPC61.DAT measurement file")
    args = parser.parse_args()
    results = {"representation": representation_case(), "delayed_label": delayed_label_case()}
    if args.wafer_data is not None:
        results["measurement"] = measured_wafer_case(args.wafer_data)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

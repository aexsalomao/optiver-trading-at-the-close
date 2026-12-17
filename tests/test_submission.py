"""Offline checks for the private Optiver ensemble. No competition files are required."""

from types import SimpleNamespace

import numpy as np
import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("catboost")

from analysis import auction_states as states  # noqa: E402
from analysis.submission_api import run_auction  # noqa: E402
from analysis.submission_package import FILES, sources  # noqa: E402
from analysis.submission_targets import daily, day_profile, leaves, tree_arrays  # noqa: E402
from analysis.target_features import daily_calibration  # noqa: E402


def test_delayed_labels_and_rolling_calibration():
    rng = np.random.default_rng(2026)
    y, p = rng.normal(size=(2, 121, 55, 3))
    y[119, 4, 0] = np.nan
    history = {j: daily(y[j], p[j]) for j in range(121)}
    profile = day_profile(history, 120, np.ones(3))
    for v, k in (("main", 20), ("alt", 5), ("slow", 60)):
        b, s = daily_calibration(y.reshape(-1, 3), p.reshape(-1, 3), k)
        np.testing.assert_allclose(b[0], profile[f"f25_{v}_bias"])
        np.testing.assert_allclose(s[0], profile[f"f25_{v}_slope"])
    history[120].fill(1000)
    updated = day_profile(history, 120, np.ones(3))
    for key in profile:
        np.testing.assert_array_equal(updated[key], profile[key])


def test_empty_history_does_not_use_later_days():
    profile = day_profile({3: np.ones((6, 3))}, 2, np.ones(3))
    assert np.isnan(profile["f03_main_level"]).all()
    assert not profile["f25_main_bias"].any()


def test_api_maps_predictions_by_row_id():
    import pandas as pd

    test = pd.DataFrame({"row_id": ["a", "b"], "stock_id": [1, 2]})
    sample = pd.DataFrame({"row_id": ["b", "a"], "target": [0, 0]})
    results = []
    env = SimpleNamespace(iter_test=lambda: [(test, None, sample)], predict=results.append)

    def predict(data, released):
        assert data["stock_id"] == [1, 2]
        assert not released
        return [1.5, -0.25]

    run_auction(predict, env)
    assert results[0]["target"].tolist() == [-0.25, 1.5]


def test_portable_tree_matches_sklearn():
    from sklearn.tree import DecisionTreeRegressor

    rng = np.random.default_rng(17)
    train = rng.normal(size=(400, 4))
    model = DecisionTreeRegressor(max_depth=4, random_state=4).fit(train, train[:, 0] * train[:, 2])
    x = rng.normal(size=(60, 4))
    np.testing.assert_array_equal(leaves(tree_arrays(model), x), model.apply(x))


def test_sequences_reset_on_side_gap_and_day():
    frame = pl.DataFrame(
        {
            "date_id": [1, 1, 1, 1, 1, 2],
            "stock_id": [0] * 6,
            "seconds_in_bucket": [0, 10, 20, 40, 50, 0],
            states.SIDE: [1, 1, -1, -1, -1, -1],
            states.REV: [None, 0.2, -0.3, -0.4, -0.1, None],
        }
    )
    out = states.sequences(frame)
    assert out["run"].to_list() == [1, 2, 1, 1, 2, 1]
    assert out["flow_run"].to_list() == [0, 1, 1, 1, 2, 0]


def test_package_uses_only_inference_source_and_model_parameters():
    files = sources()
    assert all(k.endswith(".py") and k.startswith(("analysis/", "optiver/")) for k in files)
    assert "analysis/submission_predict.py" in files
    assert "analysis/submission_replay.py" not in files
    assert "analysis/submission_train.py" not in files
    assert len(FILES) == 11 and all(k.endswith((".pt", ".cbm", ".bin")) for k in FILES)


def test_only_previous_date_is_revealed():
    pytest.importorskip("torch")
    from analysis.submission_predict import Predictor

    obj = Predictor.__new__(Predictor)
    obj.day = 481
    obj.arrays = {"baseline": np.zeros((55, 200))}
    obj.targets = SimpleNamespace(days={}, begin=lambda *_: None)
    obj.reset(
        482,
        dict(
            revealed_date_id=[481, 482, 480],
            stock_id=[0, 0, 0],
            seconds_in_bucket=[0, 10, 20],
            revealed_target=[2.0, 101.0, 115.0],
        ),
    )
    assert set(obj.targets.days) == {481}
    assert obj.targets.days[481][0, 0] == 2.0
    assert not obj.present.any()
    assert not obj.context.any()


def test_normalization_and_unknown_states():
    pytest.importorskip("torch")
    from analysis.submission_predict import categorical, numeric

    data = {"x": np.array([1.0, np.nan, 50.0]), "flag": np.array([0, 3, 6])}
    norm = {
        "chunks": [(["x"], np.array([1.0]), np.ones(1), np.array([True]))],
        "levels": {"flag": (1, np.array([0, 6]))},
    }
    np.testing.assert_array_equal(numeric(data, norm), [[0, 0], [0, 1], [6, 0]])
    np.testing.assert_array_equal(categorical(data, norm), [[1], [0], [2]])

"""Optiver JEPA chronology, objective and measurement controls on synthetic panels."""

from copy import deepcopy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("polars")
pytest.importorskip("catboost")

from analysis.jepa_data import CLOCK, STOCKS, TICKS, scatter  # noqa: E402
from analysis.jepa_models import (  # noqa: E402
    BOOK,
    PRICES,
    D,
    Encoder,
    Predictor,
    aggregate,
    mask_view,
    objective,
    pairs,
    regularize,
    update_teacher,
)
from analysis.jepa_probe import effective_rank, history_features, moments  # noqa: E402
from analysis.jepa_report import comparison  # noqa: E402
from analysis.jepa_train import Trial, design  # noqa: E402


def grid():
    torch.manual_seed(77)
    x = torch.randn(TICKS, STOCKS, 22)
    x[..., 11:] = 0
    c = torch.empty(TICKS, STOCKS, 0, dtype=torch.long)
    ok = torch.ones(TICKS, STOCKS, dtype=torch.bool)
    graph = torch.eye(STOCKS).roll(1, dims=1)
    return x, c, ok, graph


def test_grid_rejects_duplicate_or_off_grid_cells():
    v = np.array([3.0, 4.0])
    a = scatter(v, np.array([CLOCK - 1, CLOCK]), 2)
    assert a[0, -1, -1] == 3 and a[1, 0, 0] == 4 and np.count_nonzero(a) == 2
    for ids in ([0, 0], [1, 0], [-1, 0], [0, CLOCK * 2]):
        with pytest.raises(ValueError):
            scatter(v, np.array(ids), 2)


def test_60_second_pairs_never_use_tomorrow_or_drop_the_last_valid_tick():
    a, b = pairs("future", 6, "cpu")
    assert len(a) == 49 and a[-1] == 48 and b[-1] == 54
    assert torch.all(b - a == 6)
    for task, end in [("release", 30), ("placebo", 24)]:
        a, b = pairs(task, 6, "cpu")
        assert a.tolist() == list(range(end - 6, end))
        assert b.tolist() == [end] * 6
    with pytest.raises(ValueError):
        pairs("future", TICKS, "cpu")


@pytest.mark.parametrize("kind", ["tcn", "graph", "auction", "transformer"])
def test_future_mutation_cannot_change_current_forecast(kind):
    x, c, ok, graph = grid()
    net = Encoder(kind, 22).eval()
    with torch.inference_mode():
        reference = net(x, c, ok, graph)[0]
        x[30:, :, :11] += 100
        after = net(x, c, ok, graph)[0]
    torch.testing.assert_close(reference[:30], after[:30], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(reference[30:], after[30:])


@pytest.mark.parametrize("family", [BOOK, PRICES])
def test_masks_remove_values_and_their_missingness_flags(family):
    x = torch.zeros(1, 2, 22)
    x[..., :11] = torch.arange(1, 12)
    for keep in (True, False):
        first = mask_view(x, family, keep)
        changed = x.clone()
        hidden = [i for i in range(11) if (i in family) != keep]
        changed[..., hidden] = -999
        changed[..., [11 + i for i in hidden]] = 1
        torch.testing.assert_close(first, mask_view(changed, family, keep))
        assert torch.all(first[..., [11 + i for i in hidden]] == 1)
    torch.testing.assert_close(
        mask_view(x, family, True)[..., :11] + mask_view(x, family, False)[..., :11],
        x[..., :11],
    )


def test_hidden_stocks_cannot_leak_into_any_message():
    x, c, ok, graph = grid()
    ok[:, ::4] = False
    net = Encoder("graph", 22)
    with torch.inference_mode():
        before = net(x, c, ok, graph)[0]
        x[:, ::4] += 999
        after = net(x, c, ok, graph)[0]
    torch.testing.assert_close(before, after)
    v = torch.tensor([[[1.0], [4.0], [99.0]]])
    adjacency = torch.tensor([[0.0, 2.0, 3.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    valid = torch.tensor([[True, True, False]])
    torch.testing.assert_close(
        aggregate(v, valid, adjacency), torch.tensor([[[4.0], [0.0], [2.5]]])
    )
    torch.testing.assert_close(aggregate(v, valid), torch.tensor([[[2.5]]]))


@pytest.mark.parametrize(
    ("kind", "task"),
    [
        ("tcn", "multi"),
        ("auction", "hierarchy"),
        ("graph", "peer"),
        ("tcn", "views"),
        ("tcn", "relative"),
        ("tcn", "shuffle"),
        ("tcn", "raw"),
        ("tcn", "release"),
    ],
)
def test_training_sends_gradients_to_context_and_predictor_only(kind, task):
    x, c, ok, graph = grid()
    model = Encoder(kind, 22)
    teacher = deepcopy(model.stem)
    pred = Predictor()
    if task == "hierarchy":
        pred.levels = torch.nn.Linear(D, 3 * D)
    ok[:, 1] = False
    loss = objective(task, model, teacher, pred, x, c, ok, graph, 1)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    for net in (model, pred):
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        assert all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0
    old = next(teacher.parameters()).clone()
    with torch.no_grad():
        next(model.stem.parameters()).add_(1.0)
    update_teacher(teacher, model.stem)
    torch.testing.assert_close(next(teacher.parameters()), old + 0.01)


def test_collapse_and_masked_regularizer():
    z = torch.zeros(2, 10, D)
    keep = torch.ones(2, 10, dtype=torch.bool)
    keep[:, 0] = False
    first = regularize(z, keep)
    assert float(first) == pytest.approx(0.49)
    z[:, 0] = 999
    torch.testing.assert_close(regularize(z, keep), first)
    assert effective_rank(np.zeros((10, D))) == (0.0, 0.0, 0.0)
    rank, share, _ = effective_rank(np.eye(4))
    assert rank == pytest.approx(3) and share == pytest.approx(1 / 3)


def test_stock_clock_baselines_and_lagged_probes_do_not_look_ahead():
    a = np.ones((4, TICKS, 2, 4), dtype=np.float32)
    valid = np.ones(a.shape[:-1], bool)
    valid[:, :, 1] = False
    a[2:] = 500
    np.testing.assert_allclose(moments(a, valid, 2), 1.0)
    v = history_features(a)
    assert np.isfinite(v).all()
    assert v[2, 0, 0, 7] == 1 and v[2, 0, 0, 3] == 0
    assert not v[2, 0, 0, 8:12].any()
    a[2, 30:] = 1000
    changed = history_features(a)
    np.testing.assert_array_equal(changed[2, :30], v[2, :30])
    np.testing.assert_array_equal(changed[3], v[3])


def test_validation_uses_finite_outcomes_including_tails_and_paired_blend_controls():
    n = 30 * CLOCK
    y = np.zeros(n)
    y[0] = np.nan
    y[-1] = 100
    one = np.ones(n)
    d = comparison(y, one, one * 2, one * 3, one * 4, 20.0)
    assert d["n"].sum() == n - 1
    assert d["tail_n"].sum() == 1 and d["tail_gain"].sum() == -1.0
    assert d["gain"].sum() == n - 3
    assert d["blend_scratch"].sum() == pytest.approx((n - 3) * 0.1)
    assert d["blend_long"].sum() == pytest.approx((n - 3) * 0.2)
    assert d["release_n"].sum() == d["late_n"].sum() == 36000


def test_design_contains_paired_controls_for_each_panel_and_architecture():
    trials = design()
    assert len(set(trials)) == len(trials) == 30
    assert {t.size for t in trials} == {13, 101, 1384}
    for t in trials:
        for task in ("scratch", "long", "future"):
            assert Trial(t.kind, task, t.size) in trials

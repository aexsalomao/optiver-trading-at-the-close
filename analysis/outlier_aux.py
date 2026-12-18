"""Forward-only multi-outcome risk estimates on blocks of 30 dates."""

import numpy as np
import polars as pl

from analysis.index_history import STORE
from analysis.optiver_catboost import write_parquet
from analysis.outlier_common import KEY, TIME, phase, read
from analysis.outlier_inventory import LOCAL

RISKS = ("tail", "positive", "magnitude", "shock", "stress", "large_error")


def rates(cells, y, n, strength=80):
    """Empirical cell rates shrunk toward that block's past unconditional means."""
    out = []
    for v in y:
        obs = np.isfinite(v[:n])
        count = np.bincount(cells[:n][obs], minlength=cells.max() + 1)
        tot = np.bincount(cells[:n][obs], weights=v[:n][obs], minlength=len(count))
        prior = np.mean(v[:n][obs])
        out.append(((tot + strength * prior) / (count + strength))[cells[n:]])
    return np.column_stack(out)


def block(start):
    path = LOCAL / f"risk_{start}.parquet"
    if path.exists():
        return
    frame = read(start - 60, start + 29)
    n = int((frame["date_id"] < start).sum())
    # All event labels are defined strictly within earlier dates. Future rows are prediction-only.
    train = frame.head(n)
    v = train["target"].to_numpy()

    def event(x, t):
        return np.where(np.isfinite(x), x > t, np.nan)

    tail = event(abs(v), 20)
    pos = event(v, 20)
    nxt = train.select(
        pl.col("auction_share_revision_10s", "spread_bps").shift(-1).over("stock_id", "date_id")
    )
    assert nxt.filter(train[TIME] == 540)["spread_bps"].null_count() == (train[TIME] == 540).sum()
    r = abs(nxt["auction_share_revision_10s"].to_numpy())
    spread = nxt["spread_bps"].to_numpy()
    shock = event(r, np.nanquantile(r, 0.99))
    stress = event(spread, np.nanquantile(spread, 0.99))
    oof = [
        pl.read_parquet(STORE / f"oof_{j}.parquet", columns=[*KEY, "baseline"])
        for j in range(max(210, start - 60), start, 30)
    ]
    error = tail
    if oof:
        old = train.select(*KEY).join(
            pl.concat(oof), on=KEY, how="left", maintain_order="left", validate="1:1"
        )
        error = event(abs(v - old["baseline"].to_numpy()), 20)
    targets = (tail, pos, abs(v), shock, stress, error)
    clock = phase(frame[TIME].to_numpy())
    loc = frame["stock_id"].to_numpy() * 3 + clock

    def tier(name):
        a = abs(frame[name].to_numpy())
        q = np.nanquantile(a[:n], [0.5, 0.9, 0.99])
        return np.where(np.isfinite(a), np.searchsorted(q, a), 4)

    risk = 5 * tier("spread_bps") + tier("wap_return_10s")
    flow = 5 * tier("auction_share_revision_10s") + tier("log_depth")
    coarse = rates(loc, targets, n)
    # Two low-dimensional partitions reduce sparsity versus one Cartesian product.
    fine = (rates(loc * 25 + risk, targets, n) + rates(loc * 25 + flow, targets, n)) / 2
    score = 0.35 * coarse + 0.65 * fine
    result = (
        frame.slice(n).select(KEY).hstack(pl.DataFrame(score, schema=list(RISKS), orient="row"))
    )
    write_parquet(path, result)
    print(start, n, len(result), flush=True)


if __name__ == "__main__":
    LOCAL.mkdir(exist_ok=True, parents=True)
    for s in range(210, 451, 30):
        block(s)

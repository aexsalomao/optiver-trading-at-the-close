"""Screen numerical, categorical, label, peer and conditional-risk treatments."""

import argparse
import gc
import time

import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]
from threadpoolctl import threadpool_limits

from analysis.index_screen import center
from analysis.outlier_aux import RISKS
from analysis.outlier_balance import balanced
from analysis.outlier_common import BASE, KEY, XCOLS, Fold
from analysis.outlier_inventory import STARTS
from analysis.outlier_labels import LOSSES, interventions
from analysis.outlier_model import Trial, gpu, standardized, train_quantiles
from analysis.outlier_signals import MULTI, PEERS, SCOPES, SOURCES

SHAPE = ("global", "stock", "cell", "clock", "rolling", "xs", "isolation", "mcd", "autoencoder")


def transforms(t, run):
    n = t.n
    cols = [BASE.index(k) for k in XCOLS]
    c = t.std[:, cols]
    q = [0.0001, 0.001, 0.005, 0.01, 0.25, 0.5, 0.75, 0.99, 0.995, 0.999, 0.9999]
    cuts = train_quantiles(t.x, n, q)
    for k in range(4):
        a = t.x.clip(cuts[k], cuts[-1 - k])
        run(f"x_winsor{q[k]}", x=standardized(a, n))
    med = cuts[5]
    mad = 1.4826 * train_quantiles(abs(t.x - med), n, [0.5])[0]
    iqr = (cuts[6] - cuts[4]) / 1.349
    for label, scale in (("mad", mad), ("iqr", iqr)):
        # Fall back to ordinary standardization for a degenerate robust scale.
        a = torch.where(scale > 1e-6, (t.x - med) / scale.clamp_min(1e-6), t.std).nan_to_num()
        run("x_" + label, x=a.clip(-6, 6))
    for k in (3, 4, 6, 8, 12):
        run(f"x_cap{k}", x=t.std.clip(-k, k))
    for scale in (1, 3, 6):
        run(f"x_asinh{scale}", x=scale * torch.asinh(t.std / scale))
        run(f"x_tanh{scale}", x=scale * torch.tanh(t.std / scale))
    x = t.std
    run("x_log", x=x.sign() * x.abs().log1p())
    run("x_power", x=x.sign() * x.abs().sqrt())
    yj = torch.where(x >= 0, 2 * ((1 + x.abs()).sqrt() - 1), -((1 + x.abs()) ** 1.5 - 1) / 1.5)
    run("x_yeo", x=standardized(yj, n))
    # Midranks at 255 empirical cuts. Keep ties at their interval midpoint.
    boundaries = train_quantiles(t.x, n, np.arange(1, 256) / 256).T.contiguous()
    rows = t.x.nan_to_num().T.contiguous()
    left = torch.searchsorted(boundaries, rows)
    right = torch.searchsorted(boundaries, rows, right=True)
    u = ((left + right + 1) / 512).T
    run("x_rank", x=((u - 0.5) * np.sqrt(12)).masked_fill(t.x.isnan(), 0))
    run("x_gauss", x=torch.special.ndtri(u).masked_fill(t.x.isnan(), 0))
    for k in (3, 6):
        mid = c.clip(-k, k)
        excess = c - mid
        indicator = excess.sign()
        patched = t.std.clone()
        patched[:, cols] = mid
        run(f"flag{k}", extra=indicator)
        run(f"split{k}", x=patched, extra=torch.cat((indicator, torch.asinh(excess)), 1))


def contextual(t, sig, run):
    z = t.z

    def values(keys):
        return gpu(sig.select(keys).to_numpy()[z.keep])

    def scaled(keys):
        return standardized(values(keys), t.n).clip(-6, 6)

    loc = values([f"local_{j}" for j in range(len(XCOLS))]).nan_to_num()
    ix = [BASE.index(k) for k in XCOLS]
    x = t.std.clone()
    x[:, ix] = loc.clip(-6, 6)
    run("x_cell", x=x)
    run("x_cell_add", extra=loc.clip(-6, 6))
    run(
        "x_cell_split",
        extra=torch.cat(
            (loc.clip(-6, 6), loc.sign() * (loc.abs() > 6), torch.asinh(loc - loc.clip(-6, 6))), 1
        ),
    )
    run("duration", extra=scaled(["cell", "exceed_count", "run", "since"]))
    run("balanced", extra=scaled(["balanced", "breadth", "severity"]))
    scores = values([*SCOPES, *MULTI])
    levels = train_quantiles(scores, t.n, [0.95, 0.99, 0.999])
    for j, k in enumerate((95, 99, 999)):
        run(f"state{k}", extra=(scores > levels[j]).float())
    run("scope", extra=scaled(SCOPES))
    run("joint", extra=scaled(MULTI))
    run("risk_scores", extra=scaled(SHAPE))
    for key in MULTI:
        run("det_" + key, extra=scaled([key]))
    b = sig["balanced"].to_numpy()
    hi = (b > np.quantile(b[: z.n], 0.99))[z.tr]
    run("drop_x", w=z.w * ~hi)
    run("random_x", w=z.w * ~np.random.default_rng(z.s).permutation(hi))
    for method in PEERS:
        market = values([f"peer_{method}_{j}" for j in range(len(SOURCES))])
        own = values_from_base(t)
        features = torch.cat((market, own - market), 1)
        run("peer_" + method, extra=standardized(features, t.n).clip(-6, 6))
        if method in ("median", "winsor", "index"):
            run("peer_delta_" + method, extra=standardized(own - market, t.n).clip(-6, 6))
    risks = scaled(RISKS)
    run("risk_all", extra=risks)
    run("risk_tail", extra=risks[:, :3])
    run("risk_liquidity", extra=risks[:, 3:5])
    run("risk_error", extra=risks[:, 5:])
    prob = sig["tail"].to_numpy()[z.keep]
    for quantile in (0.8, 0.95):
        q = np.quantile(prob[: t.n], quantile)
        mass = prob >= q
        high = run(f"upper{quantile}", w=z.w * mass[: t.n])
        low = run(f"lower{quantile}", w=z.w * ~mass[: t.n])
        if high is not None and low is not None:
            p = prob[t.n :]
            soft = np.clip((p - 0.5 * q) / q, 0, 1)
            for label, alpha in (("hard", mass[t.n :]), ("soft", soft)):
                mixture = alpha * high + (1 - alpha) * low
                t.store(f"{label}{quantile}", center(mixture, t.mass))
    # Predefined interaction study. X is +/- 6, Y is a training-only 30 bp cap.
    for name, xcut, ycut, flag, robust in (
        ("xy", True, True, False, False),
        ("xf", True, False, True, False),
        ("xyf", True, True, True, False),
        ("xyfr", True, True, True, True),
    ):
        run(
            "mix_" + name,
            x=t.std.clip(-6, 6) if xcut else t.std,
            y=np.clip(z.y[z.tr], -30, 30) if ycut else None,
            extra=(t.std[:, ix] - t.std[:, ix].clip(-6, 6)).sign() if flag else None,
            kind="huber" if robust else "mae",
            delta=2.0,
        )


def values_from_base(t):
    return t.x[:, [BASE.index(k) for k in SOURCES]]


def experiment(s, seed, keep=None):
    z = Fold(s)
    t = Trial(z, seed)

    def run(name, **kwargs):
        if keep is None or name in keep or name == "base":
            return t.trial(name, **kwargs)
        return None

    run("base")
    for name, y, w in interventions(z):
        run(name, y=y, w=w)
    for family in LOSSES:
        for d in (2, 6):
            run("loss_" + family + str(d), kind=family, delta=float(d))
    transforms(t, run)
    while not (z.path / "signals.parquet").exists():
        time.sleep(10)
    sig, _ = balanced(pl.read_parquet(z.path / "signals.parquet"), z.n)
    assert sig.select(KEY).equals(z.f.select(KEY))
    contextual(t, sig, run)
    print("completed", s, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dates", type=int, nargs="+", default=STARTS[:-1])
    p.add_argument("--seeds", type=int, nargs="+", default=[2026])
    p.add_argument("--keep", nargs="+")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    with threadpool_limits(limits=1, user_api="blas"):
        for s in args.dates:
            for seed in args.seeds:
                experiment(s, seed, args.keep)
                gc.collect()
                torch.cuda.empty_cache()

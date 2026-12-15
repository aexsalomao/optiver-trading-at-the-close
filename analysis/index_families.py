"""Benchmark-aware numerical and nominal features for catalogue 01-19."""

import numpy as np

from analysis.index_grid import (
    HISTORY,
    Grid,
    bins,
    change,
    divide,
    grouped,
    lag,
    mass,
    mean,
    moments,
    pair,
    peers,
    positive,
    quantiles,
    rank,
    ret,
    sd,
    sign,
    state,
    total,
    window,
)


def foundations(g: Grid) -> None:
    w, q, u, d = g.w, g.q, g.u, g.depth_ratio
    tier = np.searchsorted(np.unique(w), w).astype(float) + 1
    size = 1.0 + (w >= 0.02) + (w >= 0.04)
    depth = bins(d)
    g.add(
        1,
        "main",
        dict(weight=w, share=divide(w, total(g.visible * w)), depth=w * d),
        dict(tier=tier, tier_depth=pair(tier, depth), heavy=1.0 + (w >= 0.02)),
    )
    g.add(1, "identity", dict(weight=w), dict(tier=tier))
    g.add(
        1, "coarse", dict(size=size, depth=size * d), dict(size=size, tier_depth=pair(size, depth))
    )
    g.add(1, "local", dict(depth=d), dict(depth=depth))
    g.flush(1)
    for tag, a in (("main", w), ("equal", g.equal)):
        m, s = mean(q, a), sd(q, a)
        low, med, high = quantiles(q, a, 0.2, 0.5, 0.8)
        mad = quantiles(abs(q - med), a, 0.5)[0]
        midrank = rank(q, a)
        pct = np.where(np.isfinite(midrank), np.minimum(5, 1 + np.floor(midrank * 5)), 0)
        g.add(
            2,
            tag,
            dict(
                center=m,
                scale=s,
                median=med,
                mad=mad,
                q20=low,
                q80=high,
                skew=mean(divide(q - m, s) ** 3, a),
                rank=midrank,
            ),
            dict(quintile=pct, dispersion=bins(s), direction=sign(m)),
        )
        if tag == "main":
            g.add(
                2, "moments", dict(center=m, scale=s), dict(dispersion=bins(s), direction=sign(m))
            )
            eq = mean(q, g.equal)
            g.add(2, "contrast", dict(diff=m - eq), dict(agreement=pair(sign(m), sign(eq))))
    g.flush(2)
    x = g.gap
    for tag, a in (("main", w), ("equal", g.equal)):
        dev = x - mean(x, a)
        z = divide(dev, sd(x, a))
        g.add(
            3,
            tag,
            dict(delta=dev, z=z, rank=rank(x, a), depth=divide(d, mean(d, a))),
            dict(side=sign(dev), extreme=state(z, -1.5, 1.5)),
        )
    med = quantiles(x, w, 0.5)[0]
    robust = divide(x - med, quantiles(abs(x - med), w, 0.5)[0])
    g.add(3, "robust", dict(z=robust), dict(extreme=state(robust, -1.5, 1.5)))
    g.add(3, "local", dict(gap=x), dict(side=sign(x), bucket=bins(x)))
    g.add(3, "center", dict(gap=x, center=mean(x, w)), dict(side=sign(x), market=sign(mean(x, w))))
    g.flush(3)
    for tag, a in (("main", w), ("equal", g.equal), ("inclusive", w)):
        center = mean(u, a) if tag == "inclusive" else peers(u, a)
        contribution = u * a
        v = divide(abs(contribution), total(abs(contribution)))
        g.add(
            4,
            tag,
            dict(peer=center, residual=u - center, contribution=contribution, share=v),
            dict(
                agreement=pair(sign(u), sign(center)),
                outlier=bins(u - center, 0.05),
                dominant=np.where(np.isfinite(v), 1.0 + (v > 0.05), 0),
            ),
        )
    g.flush(4)
    typical = np.nanmedian(g.depth[:HISTORY], axis=0)
    liquidity = np.searchsorted(np.quantile(typical, np.arange(1, 7) / 7), typical)
    for tag, groups, a in (
        ("main", tier[0], w),
        ("equal", tier[0], g.equal),
        ("liquidity", liquidity.astype(float), w),
        ("coarse", size[0], w),
    ):
        center, scale, pct = grouped(q, groups, a)
        spread = mean(q, a * (w >= 0.02)) - mean(q, a * (w < 0.02))
        g.add(
            5,
            tag,
            dict(peer=center, dispersion=scale, rank=pct, residual=q - center, spread=spread),
            dict(bucket=state(pct, 0.2, 0.8), lead=pair(sign(center), sign(spread))),
        )
    g.flush(5)


def prices(g: Grid) -> None:
    w, u, q = g.w, g.u, g.q
    for tag, a, k, x in (
        ("main", w, 6, g.wap),
        ("equal", g.equal, 6, g.wap),
        ("mid", w, 6, g.mid),
        ("ref", w, 6, g.ref),
        *((f"t{i * 10}", w, i, g.wap) for i in (1, 2, 3, 12, 18)),
    ):
        r = ret(x, k)
        m = mean(r, a)
        g.add(
            6,
            tag,
            dict(market=m, relative=r - m, rank=rank(r, a)),
            dict(
                direction=pair(sign(r), sign(m)),
                relative=sign(r - m),
                horizons=pair(sign(r), sign(ret(x, 3))),
            ),
        )
    g.add(6, "local", dict(local=g.r60), dict(direction=sign(g.r60)))
    g.flush(6)
    wedge = 10000 * divide(g.near - g.far, g.ref)
    gap = 10000 * divide(g.near - g.mid, g.mid)
    published = np.where(g.t < 300, 1.0, 2.0 + np.isfinite(g.near) + 2 * np.isfinite(g.far))
    for tag, a in (("main", w), ("equal", g.equal), ("local", w), ("reference", w)):
        num = {}
        cats = {}
        for name, x in (("wedge", wedge), ("near", gap), ("ref", g.gap)):
            if tag == "reference" and name != "ref":
                continue
            m = mean(x, a)
            if tag == "local":
                num[name] = x
                cats[name] = sign(x)
            else:
                num[name] = x - m
                num[name + "_sd"] = sd(x, a)
                cats[name] = pair(sign(x), sign(m))
        if tag != "reference":
            cats["publication"] = published
        g.add(7, tag, num, cats)
    g.flush(7)
    for tag, a, x in (
        ("main", w, u),
        ("equal", g.equal, u),
        ("sign", w, g.side),
        ("notional", w, g.side * g.i),
    ):
        m = mean(x, a)
        g.add(
            8,
            tag,
            dict(pressure=x, market=m, residual=x - m, conflict=x * m),
            dict(agreement=pair(sign(x), sign(m)), tail=bins(x, 0.05)),
        )
    g.add(8, "local", dict(pressure=u), dict(side=sign(u), tail=bins(u, 0.05)))
    g.flush(8)
    for tag, a, k in (("main", w, 1), ("equal", g.equal, 1), ("t30", w, 3), ("t60", w, 6)):
        growth = change(np.log1p(g.h), k)
        decline = -change(np.log1p(g.i), k)
        revision = change(u, k)
        prior = lag(u, k)
        resolution = np.where(
            np.isfinite(revision),
            np.select(
                [u * prior < 0, (u == 0) & (prior != 0), abs(u) > abs(prior), abs(u) < abs(prior)],
                [1.0, 2.0, 3.0, 4.0],
                default=5.0,
            ),
            0.0,
        )
        g.add(
            9,
            tag,
            dict(
                revision=revision - mean(revision, a),
                market=mean(revision, a),
                matching=mean(growth, a),
                local=growth - mean(growth, a),
                decay=decline - mean(decline, a),
                fraction=divide(g.h, g.i + g.h),
            ),
            dict(
                event=resolution,
                growth=bins(growth),
                agreement=pair(sign(revision), sign(mean(revision, a))),
            ),
        )
    g.flush(9)
    location = divide(10000 * (g.wap - g.mid), g.spread * g.mid)
    for tag, a, x in (("main", w, q), ("equal", g.equal, q), ("wap", w, 2 * location)):
        m = mean(x, a)
        g.add(
            10,
            tag,
            dict(center=m, local=x - m, agreement=u * x),
            dict(queue=sign(x), conflict=pair(sign(x), sign(u)), alignment=pair(sign(x), sign(m))),
        )
    g.add(
        10,
        "local",
        dict(queue=q, agreement=u * q),
        dict(queue=sign(q), conflict=pair(sign(q), sign(u))),
    )
    g.flush(10)


def liquidity(g: Grid) -> None:
    w, d, u = g.w, g.depth_ratio, g.u
    stress = divide(g.spread, d)
    cap = np.nanquantile(stress[:HISTORY], 0.99)
    for tag, a, k in (("main", w, 1), ("equal", g.equal, 1), ("t60", w, 6), ("uncapped", w, 1)):
        x = stress if tag == "uncapped" else np.minimum(stress, cap)
        shock = change(x, k)
        g.add(
            11,
            tag,
            dict(
                spread=g.spread,
                depth=d,
                stress=x,
                market=mean(shock, a),
                shock=shock - mean(shock, a),
            ),
            dict(
                state=pair(bins(g.spread), bins(d)), stress=pair(bins(shock), bins(mean(shock, a)))
            ),
        )
    g.flush(11)
    for tag, a, k in (("main", w, 6), ("equal", g.equal, 6), ("t120", w, 12)):
        p = lag(u)
        var, _, cov = moments(p, g.r, k)
        slope = divide(cov, var + 1e-4)
        response = divide(g.r * np.sign(p), np.where(abs(p) >= 0.05, abs(p), np.nan))
        g.add(
            12,
            tag,
            dict(
                slope=slope,
                adjusted=slope - mean(slope, a),
                response=response,
                depth=divide(g.r, lag(d)),
            ),
            dict(
                sensitivity=bins(slope),
                response=pair(sign(p), sign(g.r)),
                absorption=pair(bins(abs(p)), bins(abs(g.r))),
            ),
        )
    g.add(12, "simple", dict(response=lag(u) * g.r), dict(direction=pair(sign(lag(u)), sign(g.r))))
    g.flush(12)


def agreement(g: Grid) -> None:
    w = g.w
    for tag, a, r in (("main", w, g.r60), ("equal", g.equal, g.r60), ("t10", w, g.r)):
        up = mean(positive(r), a)
        down = mean(positive(-r), a)
        flat = np.maximum(1 - up - down, 0)
        entropy = -np.add.reduce([x * np.log(np.maximum(x, 1e-12)) for x in (up, down, flat)])
        buy = mean(positive(g.u), a)
        sell = mean(positive(-g.u), a)
        g.add(
            13,
            tag,
            dict(
                up=up,
                down=down,
                buy=buy,
                sell=sell,
                entropy=entropy,
                gap=up - mean(positive(r), g.equal),
            ),
            dict(
                breadth=state(up - down, -0.3, 0.3),
                rally=pair(sign(mean(r, a)), sign(up - down)),
                auction=state(buy - sell, -0.3, 0.3),
            ),
        )
    g.flush(13)
    for tag, a, k in (("main", w, 5), ("equal", g.equal, 5), ("top1", w, 1), ("top10", w, 10)):
        c = g.r60 * a
        v = divide(abs(c), total(abs(c)))
        top = np.partition(np.nan_to_num(v), -k, axis=1)[:, -k:].sum(axis=1, keepdims=True)
        top = np.where(total(abs(c)) > 0, top, np.nan)
        hhi = np.where(total(abs(c)) > 0, total(v * v), np.nan)
        heavy = total(c * (w >= 0.02))
        rest = total(c * (w < 0.02))
        g.add(
            14,
            tag,
            dict(contribution=c, top=top, hhi=hhi, heavy=heavy, rest=rest),
            dict(
                top=bins(top),
                dominance=state(v, 0.01, 0.05),
                divergence=np.where(np.isfinite(top), pair(sign(heavy), sign(rest)), 0),
            ),
        )
    g.flush(14)
    for tag, a, k in (("main", w, 6), ("equal", g.equal, 6), ("t120", w, 12), ("t180", w, 18)):
        m = mean(g.r, a)
        vx, vy, cov = moments(g.r, m, k)
        local, market = np.sqrt(vx), np.sqrt(vy)
        corr = divide(cov, local * market)
        disp = sd(g.r, a)
        g.add(
            15,
            tag,
            dict(
                vol=market,
                constituent=mean(local, a),
                dispersion=disp,
                relative=divide(local, market),
                corr=corr,
            ),
            dict(vol=pair(bins(market), bins(disp)), correlation=bins(corr)),
        )
    g.flush(15)


def dynamics(g: Grid) -> None:
    w = g.w
    for tag, a, k in (("main", w, 6), ("equal", g.equal, 6), ("t30", w, 3), ("t120", w, 12)):
        m = mean(g.u, a)
        x = g.u - m
        prev = lag(x)
        run = np.where(np.isfinite(x), 1.0, np.nan)
        for t in range(1, 55):
            run[t::55] = np.where((x[t::55] * x[t - 1 :: 55]) > 0, run[t - 1 :: 55] + 1, run[t::55])
        g.add(
            16,
            tag,
            dict(
                acceleration=change(change(x)),
                slope=change(x, k) / k,
                market=change(m, k),
                average=window(x, k) / k,
                run=run * np.sign(x),
                momentum=g.r - ret(g.wap, k) / k,
            ),
            dict(
                transition=pair(sign(prev), sign(x)),
                persistence=pair(sign(x), state(run, 1, 3)),
                reversal=pair(sign(change(x)), sign(change(x, k))),
            ),
        )
    g.flush(16)
    phase = np.select(
        [g.t < 240, g.t == 240, g.t < 300, g.t <= 480], [1.0, 2.0, 3.0, 4.0], default=5.0
    )
    for tag, a, clock in (
        ("main", w, phase),
        ("equal", g.equal, phase),
        ("minutes", w, 1 + g.t // 60),
        ("release", w, 1.0 + (g.t >= 300)),
    ):
        pressure = g.u - mean(g.u, a)
        r = g.r60 - mean(g.r60, a)
        g.add(
            17,
            tag,
            dict(
                pressure=clock * pressure,
                momentum=clock * r,
                spread=clock * g.spread,
                heavy=clock * w,
                remaining=540 - g.t,
            ),
            dict(
                side=pair(clock, sign(pressure)),
                momentum=pair(clock, sign(r)),
                heavy=pair(clock, 1.0 + (w >= 0.02)),
            ),
        )
    g.add(17, "clock", dict(clock=g.t), dict(clock=phase))
    g.flush(17)
    for tag, a, p in (
        ("main", w, 0.05),
        ("equal", g.equal, 0.05),
        ("p10", w, 0.10),
        ("p01", w, 0.01),
    ):
        r = g.r60
        low, high = quantiles(r, a, p, 1 - p)
        left, right = np.nanquantile(r[:HISTORY], [p, 1 - p])
        upside = mean(positive(r - right), a)
        downside = mean(positive(left - r), a)
        x = r - mean(r, a)
        asym = mean(x * abs(x), a)
        g.add(
            18,
            tag,
            dict(
                upper=high,
                lower=low,
                up=upside,
                down=downside,
                asymmetry=asym,
                distance=np.maximum(low - r, r - high),
            ),
            dict(
                dominance=sign(asym), extreme=pair(state(r, left, right), bins(upside + downside))
            ),
        )
    g.flush(18)
    x = 10000 * divide(g.near - g.far, g.ref)
    for tag, a in (("main", w), ("equal", g.equal), ("fixed", w), ("coverage", w)):
        covered = mass(x, a)
        missing = total((~g.visible) * a * (w >= 0.02))
        feature = total(x * a) if tag == "fixed" else mean(x, a)
        feature = np.where(covered > 0, feature, np.nan)
        num = dict(
            visible=total(g.visible * a),
            missing=missing,
            count=total(~g.visible),
            near=mass(g.near, a),
            far=mass(g.far, a),
            joint=covered,
        )
        cat = dict(
            partial=1.0 + (total(g.visible) < 200),
            major=1.0 + (missing > 0),
            pattern=np.where(g.t < 300, 1.0, 2.0 + (covered > 0.95) + (covered > 0.999999)),
        )
        if tag != "coverage":
            num["wedge"] = feature
            cat["wedge"] = state(feature, -0.1, 0.1)
        g.add(19, tag, num, cat)
    g.flush(19)


if __name__ == "__main__":
    from analysis.synthetic_index import FOLDS

    for start in FOLDS:
        grid = Grid(start)
        foundations(grid)
        prices(grid)
        liquidity(grid)
        agreement(grid)
        dynamics(grid)

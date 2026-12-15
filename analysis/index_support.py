"""Aggregate support of the primary features without publishing competition rows."""

import json

import polars as pl

from analysis.index_history import PUBLIC, STORE
from analysis.index_screen import sample
from analysis.synthetic_index import FOLDS

C = pl.col


def main() -> None:
    PUBLIC.mkdir(exist_ok=True, parents=True)
    num = []
    categories = []
    manifest = []
    for start in FOLDS:
        folder = STORE / str(start)
        catalog = json.loads((folder / "recipes.json").read_text(encoding="utf8"))
        data = sample(start)
        n = int((data["split"] == "train").sum())
        valid = data.slice(n).select("date_id", "target", "baseline")
        for tag, blocks in catalog.items():
            if start == FOLDS[0]:
                for mode, cols in blocks.items():
                    manifest.append(dict(recipe=tag, mode=mode, inputs=" ".join(cols)))
        for i in range(1, 26):
            tag = f"{i:02}_main"
            block = catalog[tag]
            labels = block["N"] + block["C"]
            frame = pl.read_parquet(folder / f"block_{i:02}.parquet", columns=labels)
            if frame.height != data.height:
                raise ValueError("Features and baseline differ in length.")
            for col in block["N"]:
                train = frame[col].head(n).fill_nan(None)
                here = frame[col].slice(n).fill_nan(None)
                num.append(
                    dict(
                        start=start,
                        feature=col,
                        train_finite=n - train.null_count(),
                        valid_finite=here.len() - here.null_count(),
                        distinct=here.drop_nulls().n_unique(),
                        p20=train.quantile(0.2),
                        p80=train.quantile(0.8),
                        median=here.median(),
                    )
                )
            for col in block["C"]:
                train = frame.head(n).group_by(col).len("train_rows")
                cells = (
                    valid.with_columns(frame[col].slice(n))
                    .group_by(col)
                    .agg(
                        pl.len().alias("valid_rows"),
                        C("date_id").n_unique().alias("days"),
                        C("target").count().alias("scored"),
                        C("target").quantile(0.1).alias("p10"),
                        C("target").median().alias("median"),
                        C("target").quantile(0.9).alias("p90"),
                        (C("target") - C("baseline")).median().alias("median_error"),
                    )
                    .join(train, on=col, how="full", coalesce=True)
                    .with_columns(
                        pl.lit(start).alias("start"),
                        pl.lit(col).alias("feature"),
                        C("train_rows", "valid_rows", "days", "scored").fill_null(0),
                    )
                    .sort(col)
                    .rename({col: "code"})
                )
                categories.append(
                    cells.select(
                        "start",
                        "feature",
                        "code",
                        "train_rows",
                        "valid_rows",
                        "days",
                        "scored",
                        "p10",
                        "median",
                        "p90",
                        "median_error",
                    )
                )
        print(f"Support checked {start}", flush=True)
    pl.DataFrame(num).write_csv(PUBLIC / "numerical.csv", float_precision=10)
    pl.DataFrame(manifest).write_csv(PUBLIC / "designs.csv")
    pl.concat(categories).write_csv(PUBLIC / "categories.csv", float_precision=8)


if __name__ == "__main__":
    main()

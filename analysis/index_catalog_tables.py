"""Refresh measured results inside the hand-reviewed catalogue."""

import re
from pathlib import Path

import polars as pl

from analysis.index_history import PUBLIC
from analysis.synthetic_index import FOLDS

PAGE = Path("docs/wiki/Synthetic-Index-Catalog.md")
C = pl.col


def table(rows: pl.DataFrame) -> str:
    lines = [
        "| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows.iter_rows(named=True):
        name = r["model"].split("_")[-1].replace("NC", "N+C")
        lines.append(
            f"| {name} | {r['mae']:.6f} | {r['gain']:+.6f} | "
            f"[{r['lo']:+.6f}, {r['hi']:+.6f}] | {r['wins']}/4 | "
            f"{r['centered_gain']:+.6f} |"
        )
    return "\n".join(lines)


def update(doc: str, key: str, content: str) -> str:
    start = f"<!-- {key} start -->"
    end = f"<!-- {key} end -->"
    if doc.count(start) != 1 or doc.count(end) != 1:
        raise ValueError(f"Missing or duplicate section {key}")
    return re.sub(f"{start}.*?{end}", lambda _: f"{start}\n\n{content}\n\n{end}", doc, flags=re.S)


def main() -> None:
    data = pl.read_csv(PUBLIC / "scores.csv")
    doc = PAGE.read_text(encoding="utf8")
    for i in range(1, 26):
        key = f"{i:02}"
        rows = data.filter(C("model").str.starts_with(f"{key}_main_"))
        assert rows.height == 3
        doc = update(doc, f"index {key}", table(rows))
    joint = data.filter(C("model").str.starts_with("joint_"))
    lines = [
        table(joint),
        "",
        "| Full refit | " + " | ".join(f"{s}-{s + 29}" for s in FOLDS) + " |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in joint.iter_rows(named=True):
        name = r["model"].split("_")[-1].replace("NC", "N+C")
        lines.append(f"| {name} | " + " | ".join(f"{r[f'gain_{s}']:+.6f}" for s in FOLDS) + " |")
    doc = update(doc, "index joint", "\n".join(lines))
    centered = pl.read_csv(PUBLIC / "centered-refits.csv")
    follow_up = [
        "| Refit | MAE | Gain | Paired 95% interval | 330-359 | 360-389 | 390-419 | 420-449 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, results in (("Direct", data), ("Centered", centered)):
        row = results.filter(C("model") == "lead_N").row(0, named=True)
        values = " | ".join(f"{row[f'gain_{s}']:+.6f}" for s in FOLDS)
        follow_up.append(
            f"| {name} | {row['mae']:.6f} | {row['gain']:+.6f} | "
            f"[{row['lo']:+.6f}, {row['hi']:+.6f}] | {values} |"
        )
    doc = update(doc, "lead refit", "\n".join(follow_up))
    PAGE.write_text(doc, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()

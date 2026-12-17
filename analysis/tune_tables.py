"""Markdown tables from checked aggregate metrics. No row-level forecasts in the wiki."""

import polars as pl

from analysis.tune_models import PROFILES
from analysis.tune_panels import LATER
from analysis.tune_report import MODELS, NAMES, PUBLIC


def metric(x):
    return f"{x:.6f}"


def gain(x):
    return f"{x:+.6f}"


def row(*values):
    return "| " + " | ".join(str(x) for x in values) + " |"


def phase_table(phases):
    lines = [
        row("Dates", "Seconds", "Labels", "Original gain", "A5 gain", "Prior choice gain"),
        row("---", "---", "---:", "---:", "---:", "---:"),
    ]
    for label, frame in (
        ("330 to 449", phases.filter(pl.col("start") < LATER)),
        ("450 to 479", phases.filter(pl.col("start") == LATER)),
    ):
        summary = (
            frame.group_by("phase")
            .agg(
                pl.col("labels").sum(),
                *(
                    (
                        ((pl.col("tree") - pl.col(name)) * pl.col("labels")).sum()
                        / pl.col("labels").sum()
                    ).alias(name)
                    for name in ("original", "a5", "tuned")
                ),
            )
            .sort("phase")
        )
        for phase, count, original, a5, tuned in summary.iter_rows():
            lines.append(row(label, phase, f"{count:,}", gain(original), gain(a5), gain(tuned)))
    return "\n".join(lines)


def render():
    curve = pl.read_csv(PUBLIC / "curves.csv")
    forward = pl.read_csv(PUBLIC / "forward.csv")
    mixes = pl.read_csv(PUBLIC / "forward_blends.csv")
    later = pl.read_csv(PUBLIC / "confirmation.csv")
    checks = pl.read_csv(PUBLIC / "later_blends.csv")
    result = {}
    lines = [row("Model", "A", "B", "C", "D", "E"), row("---", *(["---:"] * 5))]
    for k in MODELS:
        models = curve.filter(pl.col("model") == k)
        scores = [
            models.filter((pl.col("profile") == a) & (pl.col("epoch") == p.epochs))["mae"].item()
            for a, p in PROFILES.items()
        ]
        lines.append(
            row(NAMES[k], *[f"**{metric(x)}**" if x == min(scores) else metric(x) for x in scores])
        )
    result["terminal"] = "\n".join(lines)
    lines = [
        row("Model", "330", "360", "390", "420", "A5", "Stop only", "Tuned", "Locked for 450"),
        row("---", "---", "---", "---", "---", "---:", "---:", "---:", "---"),
    ]
    for d in forward.to_dicts():
        lines.append(
            row(
                NAMES[d["model"]],
                *[d[f"choice{s}"] for s in (330, 360, 390, 420)],
                metric(d["reference"]),
                metric(d["early_reference"]),
                metric(d["mae"]),
                d["choice450"],
            )
        )
    result["selection"] = "\n".join(lines)
    lines = [
        row(
            "Neural component", "A5", "Stop only", "Tuned", "Tuned gain vs original", "95% interval"
        ),
        row("---", "---:", "---:", "---:", "---:", "---:"),
    ]
    for k in MODELS:
        scores = {d["role"]: d for d in mixes.filter(pl.col("model") == k).to_dicts()}
        s = scores["selected"]
        lines.append(
            row(
                NAMES[k],
                *(metric(scores[a]["mae"]) for a in ("reference", "stop", "selected")),
                gain(s["improvement"]),
                f"{gain(s['lower'])} to {gain(s['upper'])}",
            )
        )
    result["mixes"] = "\n".join(lines)
    replay = pl.read_csv(PUBLIC / "replay_windows.csv")
    totals = pl.read_csv(PUBLIC / "replay.csv")
    lines = [
        row("Dates", "Original blend", "Updated A5 blend", "Earlier choice", "Updated tuned blend"),
        row("---", "---:", "---:", "---", "---:"),
    ]
    for start in replay["start"].unique().sort():
        rows = {d["role"]: d for d in replay.filter(pl.col("start") == start).to_dicts()}
        ref, test = rows["reference"], rows["selected"]
        lines.append(
            row(
                f"{start} to {start + 29}",
                metric(ref["original"]),
                metric(ref["blend"]),
                test["setting"],
                metric(test["blend"]),
            )
        )
    lines.append(
        row(
            "Pooled",
            metric(totals["reference"][0]),
            metric(totals.filter(pl.col("role") == "reference")["mae"].item()),
            "—",
            metric(totals.filter(pl.col("role") == "selected")["mae"].item()),
        )
    )
    result["replay"] = "\n".join(lines)
    result["phases"] = phase_table(pl.read_csv(PUBLIC / "phases.csv"))
    for v in ("full", "clean"):
        lines = [
            row(
                "Model",
                "Setting",
                "A5",
                "Stop only",
                "Tuned",
                "Blend A5",
                "Blend stop",
                "Blend tuned",
                "Tuned gain vs original blend",
            ),
            row("---", "---", *["---:"] * 7),
        ]
        for d in later.filter(pl.col("panel") == v).to_dicts():
            mix = checks.filter((pl.col("panel") == v) & (pl.col("model") == d["model"]))
            by_role = {r["role"]: r for r in mix.to_dicts()}
            lines.append(
                row(
                    NAMES[d["model"]],
                    d["choice"],
                    metric(d["reference"]),
                    metric(d["early_reference"]),
                    metric(d["mae"]),
                    *(metric(by_role[a]["mae"]) for a in ("reference", "stop", "selected")),
                    gain(by_role["selected"]["improvement"]),
                )
            )
        result[v] = "\n".join(lines)
    return result


if __name__ == "__main__":
    from pathlib import Path

    page = Path("docs/wiki/Neural-Configuration-Study.md")
    text = page.read_text(encoding="utf8")
    for name, table in render().items():
        marker = f"<!-- {name} -->"
        end = f"<!-- end {name} -->"
        if text.count(marker) != 1 or text.count(end) != 1:
            raise ValueError(name)
        text = text.split(marker)[0] + marker + "\n\n" + table + "\n\n" + end + text.split(end)[1]
    page.write_text(text, encoding="utf8")

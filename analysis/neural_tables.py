"""Render measured Markdown sections from the public neural aggregates."""

from pathlib import Path

import polars as pl

from analysis.neural_metrics import FOLDS, MODELS, NAMES, PUBLIC, SEEDS, TREES

PAGE = Path("docs/wiki/Deep-Learning-Models.md")
ORDER = (*MODELS, "five")
TREE_LABEL = {"wide": "101 inputs", "compact": "109 inputs", "tree": "1,384 inputs"}


def table(head: list[str], lines: list[list[str]]) -> str:
    def row(values: list[str]) -> str:
        if len(values) != len(head):
            raise ValueError("Wrong table width")
        return "| " + " | ".join(values) + " |"

    return "\n".join(
        [row(head), row(["---", *(["---:"] * (len(head) - 1))]), *(row(v) for v in lines)]
    )


def report() -> dict[str, str]:
    scores = {r["design"]: r for r in pl.read_csv(PUBLIC / "scores.csv").to_dicts()}
    windows = {(r["design"], r["start"]): r for r in pl.read_csv(PUBLIC / "windows.csv").to_dicts()}
    cost = pl.read_csv(PUBLIC / "fits.csv")

    def val(tag: str, key: str = "mae") -> str:
        v = scores[tag][key]
        return f"{v:+.6f}" if key.startswith("gain_") else f"{v:.6f}"

    def ci(tag: str) -> str:
        return f"[{scores[tag]['lo_tree']:+.6f}, {scores[tag]['hi_tree']:+.6f}]"

    result = {}
    leading = ["wide", "compact", "tree", "tree+tcn_all@25", "tree+tcn_clean@25"]
    result["candidate"] = table(
        [
            "Dates",
            "101",
            "109",
            "Full tree",
            "25% full TCN",
            "25% independent TCN",
            "Gain vs full tree¹",
        ],
        [
            [
                f"{day}-{day + 29}",
                *[f"{windows[key, day]['mae']:.6f}" for key in leading],
                f"{windows[leading[-1], day]['gain_tree']:+.6f}",
            ]
            for day in FOLDS
        ]
        + [["Pooled", *[val(key) for key in leading], val(leading[-1], "gain_tree")]],
    )
    result["trees"] = table(
        ["CatBoost", "Raw MAE", "Centered MAE", "Gain vs 101", "Windows ahead"],
        [
            [
                TREE_LABEL[t],
                val(t, "raw_mae"),
                val(t),
                val(t, "gain_wide") if t != "wide" else "—",
                f"{scores[t]['wins_wide']}/4" if t != "wide" else "—",
            ]
            for t in TREES
        ],
    )
    individual = []
    fixed = []
    adaptive = []
    costs = []
    subgroups = []
    for m in ORDER:
        key = m + "_all"
        pair = "tree+" + key
        half = pair + "@50"
        past = pair + "@past"
        individual.append(
            [
                NAMES[m],
                val(m + "_clean"),
                val(key, "raw_mae"),
                val(key),
                val(key, "gain_wide"),
                val(key, "gain_tree"),
                f"{scores[key]['wins_tree']}/4",
            ]
        )
        fixed.append(
            [
                NAMES[m],
                val("wide+" + key + "@50"),
                val("compact+" + key + "@50"),
                val(f"tree+{m}_clean@50"),
                val(half),
                val(half, "gain_tree"),
                ci(half),
                f"{scores[half]['wins_tree']}/4",
            ]
        )
        independent = f"tree+{m}_clean"
        adaptive.append(
            [
                NAMES[m],
                val(independent + "@25"),
                val(independent + "@past"),
                f"{scores[independent + '@past']['wins_tree']}/4",
                val(pair + "@25"),
                val(past),
                f"{scores[past]['wins_tree']}/4",
            ]
        )
        subgroups.append((NAMES[m], half))
        if m != "five":
            seeds = [scores[f"{key}_{s}"]["mae"] for s in SEEDS]
            t = cost.filter(pl.col("design").str.starts_with(key + "_"))
            costs.append(
                [
                    NAMES[m],
                    *[f"{v:.6f}" for v in seeds],
                    val(key),
                    f"{t['seconds'].median():.1f}",
                    f"{t['inference'].median():.2f}",
                ]
            )
    result["individual"] = table(
        [
            "Network",
            "Independent MAE",
            "Full raw MAE",
            "Full centered MAE",
            "Gain vs 101",
            "Gain vs 1,384",
            "Wins vs 1,384",
        ],
        individual,
    )
    result["fixed"] = table(
        [
            "50% partner",
            "With 101",
            "With 109",
            "With 1,384 (independent NN)",
            "With 1,384",
            "Gain vs 1,384",
            "Paired 95% interval",
            "Wins",
        ],
        fixed,
    )
    result["adaptive"] = table(
        [
            "Partner",
            "25% independent",
            "Adaptive independent",
            "Wins",
            "25% full",
            "Adaptive full",
            "Wins",
        ],
        adaptive,
    )
    subgroups.append(("25% independent TCN", "tree+tcn_clean@25"))
    result["slices"] = table(
        [
            "Partner",
            "Ordinary",
            "Large",
            "Before 300 s",
            "From 300 s",
            "After 480 s",
            "Ten heaviest",
        ],
        [
            [
                name,
                *[
                    f"{scores['tree'][k] - scores[tag][k]:+.6f}"
                    for k in ("ordinary", "tail", "early", "late", "last", "heavy")
                ],
            ]
            for name, tag in subgroups
        ],
    )
    result["cost"] = table(
        ["Network", "Seed 2026", "Seed 2027", "Seed 2028", "Averaged MAE", "Fit (s)", "Score (s)"],
        costs,
    )
    return result


def main() -> None:
    text = PAGE.read_text(encoding="utf8")
    for key, body in report().items():
        start, end = f"<!-- neural {key} -->", f"<!-- end neural {key} -->"
        if text.count(start) != 1 or text.count(end) != 1:
            raise ValueError(f"Table marker missing for {key}")
        left, right = text.split(start)
        _, after = right.split(end)
        text = left + start + "\n\n" + body + "\n\n" + end + after
    PAGE.write_text(text, encoding="utf8")


if __name__ == "__main__":
    main()

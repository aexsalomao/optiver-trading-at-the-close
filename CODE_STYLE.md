# Code style

These are the project's coding conventions. Apply them to new code and changes to
existing modules, including research code intended to become part of the pipeline.

## Polars over pandas

- Use **Polars** for internal tabular data loading, transformations, feature
  engineering, and analysis. Use the conventional `import polars as pl` alias.
- Express column operations with `select`, `filter`, `with_columns`, and `group_by`.
  Prefer native Polars expressions over Python row loops or per-row callbacks.
- Use lazy scans when they help control a larger query or data volume. Keep a small,
  straightforward eager operation eager when that is easier to understand.
- Convert to NumPy or pandas only at an external-library boundary that requires it.
  For example, keep Kaggle's supplied prediction frame at the API boundary and use
  Polars for the project's internal transformations.
- Make keys, sorting, null handling, and prediction row order explicit. Distinguish
  missing values from numerical zero, and consider both nulls and NaNs where relevant.

For example, a small feature transformation should look like this:

```python
import polars as pl


def add_spread(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns((pl.col("ask_price") - pl.col("bid_price")).alias("spread"))
```

The initial baseline currently uses pandas. Migrate its internal dataframe work in
focused changes when updating those modules, preserving feature values, chronological
splits, and prediction alignment. This guide establishes the convention; it does not
claim the existing implementation has already been migrated.

Reference: [Polars guidance for pandas users](https://docs.pola.rs/user-guide/migration/pandas/).

## Simple over complex

Follow the [Zen of Python](https://peps.python.org/pep-0020/), especially
“Simple is better than complex.”

- Write small functions with clear names and one understandable purpose.
- Prefer straightforward control flow and explicit inputs and outputs.
- Add abstractions when they remove concrete duplication or clarify an existing
  requirement. Keep speculative frameworks and unnecessary class hierarchies out.
- Name intermediate results when they make a calculation easier to review.
- Use comments to explain assumptions, units, timing, or surprising decisions.
  Let clear code express routine mechanics.
- Raise useful errors when required inputs are missing or invalid; avoid hiding
  failures behind a broad exception handler.

## Typing with native Python syntax

Annotate function parameters and return values. Prefer Python's built-in collection
types and union syntax over their older `typing` equivalents.

| Prefer | Instead of |
| --- | --- |
| `list[str]` | `typing.List[str]` |
| `dict[str, float]` | `typing.Dict[str, float]` |
| `tuple[int, int]` | `typing.Tuple[int, int]` |
| `set[str]` | `typing.Set[str]` |
| `float \| None` | `typing.Optional[float]` |
| `int \| str` | `typing.Union[int, str]` |

Use concrete parameters for containers, rather than bare `list` or `dict` annotations.
Use `-> None` for functions without a return value. Let obvious local values be
inferred; annotate them when doing so adds useful information.

```python
def select_features(
    frame: pl.DataFrame,
    feature_names: list[str],
) -> pl.DataFrame:
    return frame.select(feature_names)
```

Import from `typing` only when the required construct has no suitable native
equivalent, such as `Literal`, `Protocol`, or `TypedDict`. Avoid `Any` when the actual
structure can be described simply. Use standard-library types such as `pathlib.Path`
where they express the input more clearly.

## Plots and documentation

- Build figures with `import plotly.graph_objects as go` and `go.Figure`.
- Use Polars for plot preparation. Export PNG previews for GitHub and HTML for interactivity.
- Publish aggregate statistics rather than raw competition rows.
- Prefer plots, tables, and short captions. Keep prose brief.
- Explain each EDA plot's terms, axes, row grouping, computation pseudocode, and interpretation limits.

## Existing tooling

Use the project's Python version and configuration in `pyproject.toml`. Ruff formats
and checks code with a 100-character line length; ty checks production types.

```powershell
uv run ruff format .
uv run ruff check .
uv run ty check src
```

When a code change affects behavior, run the relevant tests with `uv run pytest`.

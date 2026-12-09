# Getting started

1. Clone `https://github.com/aexsalomao/optiver-trading-at-the-close.git`.
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
3. Run `uv sync --locked` and `uv run pytest`.
4. Sign in to Kaggle, read and accept the competition rules, then download the data.
5. Extract the files under `data/raw/` and run
   `uv run optiver-train --validation-days 30`.
6. Review `artifacts/baseline/metrics.json` and the validation predictions.

## Access

- Public code and wiki can be read without GitHub authentication.
- Repository maintainers need write access to push code and edit the wiki.
- Project contributors need the appropriate GitHub Project role to update the roadmap.
- Kaggle data access is separate: use your account and accept the competition terms.
  Configure any Kaggle API credential locally; never commit it or paste it into an issue.
- GitHub Actions checks require no Kaggle credentials.

## Wiki maintenance

The canonical text is versioned in `docs/wiki/` in the main repository. GitHub hosts the
rendered wiki in the separate `optiver-trading-at-the-close.wiki.git` repository.
After changing these Markdown files, copy them into a clone of the wiki repository,
review its diff, commit, and push. Update the source here if you edit through GitHub's UI.

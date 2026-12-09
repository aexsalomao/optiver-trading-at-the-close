# Getting started

[← Project overview](Home.md)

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

The documentation is published as Markdown in `docs/wiki/` in the main repository.
Links between these files include `.md` so they work in GitHub's repository viewer and
local Markdown previews. Update these files and push the changes to maintain the documentation.

The separate GitHub Wiki still needs its first page initialized before these pages can
be published there. When copying the pages to its `optiver-trading-at-the-close.wiki.git`
repository, adapt the relative `.md` links to the hosted wiki's page URLs.

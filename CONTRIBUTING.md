# Contributing

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,ml,app]"
pre-commit install
```

## Making changes (no pull requests)

Every task lives in its own branch created from an up-to-date `main`:

```bash
git switch main && git pull
git switch -c feat/short-name      # feat/ fix/ exp/ docs/ chore/
# ... work, commit ...
git push -u origin feat/short-name
```

GitHub Actions (`.github/workflows/ci.yml`) takes it from there:

1. `lint` (Ruff) and `test` (pytest on Python 3.11 and 3.12) run on the push.
2. If everything is green, the branch is **merged into `main` automatically** and deleted.
3. If a check fails, nothing reaches `main`. Fix it and push again.
4. If the branch conflicts with `main`, run `git pull origin main` in your branch, resolve the conflict and push again.

After the merge: `git switch main && git pull`.

Before pushing, it helps to run the checks locally: `ruff check . && ruff format --check . && pytest`.

## Commits

Format: `<type>: <description>` with type `feat`, `fix`, `docs`, `refactor`, `test`, `chore` or `exp`.

Each team member commits from their **own GitHub account**: the course assesses individual
contribution through the version history.

## Data and models

- Datasets live in `data/raw/` and are never committed (see [data/README.md](data/README.md)).
- Model weights are saved to `models/`, also outside git.
- Notebooks go to `notebooks/`; their outputs are stripped by the `nbstripout` pre-commit hook.
- Reused code, data and models must be cited.

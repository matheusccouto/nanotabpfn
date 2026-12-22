# AGENTS.md

## Race rules

- Read `MISSION.md` before changing code.
- Work only on your assigned branch. Do not read, copy from, merge, or push to
  the other participant's branch or to `main`.
- Implement the baseline and exactly one experimental change on your branch.
- Keep the comparison honest: same evaluation protocol, paired seeds and
  splits, and no seed or dataset cherry-picking.

## Verification

Run before finishing any change:

```bash
uv run ruff format --check
uv run ruff check
uv run ty check
uv run pytest
```

## Rules

- Do not weaken `ruff` or `ty` rules in `pyproject.toml` or add `# noqa` /
  `# type: ignore` suppressions without a specific reason.
- Prefer readable, minimal changes and few comments.
- Download code and data only from official project, course, dataset, or
  package sources. Record the source and license for anything adapted.

## Docs

- Mission: `MISSION.md`
- uv: https://docs.astral.sh/uv/llms.txt
- ruff: https://docs.astral.sh/ruff/llms.txt
- ty: https://docs.astral.sh/ty/llms.txt
- pytest: https://docs.pytest.org/en/stable/_sources/index.rst.txt
- GitHub Actions: https://docs.github.com/api/article/body?pathname=/en/actions/

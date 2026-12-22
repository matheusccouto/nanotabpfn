# nanotabpfn

Train a tiny TabPFN, change one thing, and compare the result honestly.

This repository is the shared starting line for two isolated attempts at
[Door 22 of the Advent of TabPFN-4](https://platform.priorlabs.ai/advent/day/22).
The `main` branch contains only the project skeleton, the mission, and the
common evaluation rules. It intentionally contains no nanoTabPFN baseline.

Each attempt lives on its own branch:

- `claude/nanotabpfn`
- `gemini-neon/nanotabpfn`

Read [MISSION.md](MISSION.md) before working on either branch. Do not read,
copy from, merge, or push to the other participant's branch.

## Checks

```bash
uv sync
uv run ruff format --check
uv run ruff check
uv run ty check
uv run pytest
```

## Starting point

The Python skeleton was adapted from
[`matheusccouto/fastmcp-template`](https://github.com/matheusccouto/fastmcp-template),
with all FastMCP-specific code and configuration removed.

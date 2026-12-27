---
quadrant: how-to
---

# Working in this repository

## Choose an issue

Follow the execution order in roadmap issue #296. Pick the first open issue
with closed dependencies, giving priority to P0 work. Check its assignee and
linked PRs before starting. Coordinate ownership on the issue if another
contributor could be working on it. Keep each branch and PR focused on one issue.

## Build and verify

From the repository root, run the locked CPU checks.

```bash
uv sync --frozen --group dev
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest --cov
uv run mkdocs build --strict
```

Use Apple Silicon for work labeled `needs-metal`.

```bash
uv sync --frozen --group dev --extra metal
MBI_REQUIRE_METAL=1 uv run pytest -m metal
uv run mbi bench --quick --out runs/ops.json
```

Keep pure logic importable without MLX so the Ubuntu suite can exercise it.
A kernel change needs a stock case that demonstrates the problem, the same
case passing with the replacement, a measured cost, and a design note.
Compare stored bits with the same row run alone. Reserve numerical tolerances
for comparisons to an independent oracle. For padded tiles, poison the
padding in a test and verify that every real row still matches.

For each published measurement, record the chip, shape, dtype, package
versions, and source revisions that identify the run. Distinguish release-tag
references from verified build commits. Use a physical Mac for performance
claims. Report skipped configurations and checks alongside the ones that ran.
[CI jobs and backend coverage](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/CONTRIBUTING.md#tests)

## Prepare the pull request

Use a neutral branch such as `fix/prompt-length`. Keep working revisions
local and publish one reviewed commit per issue. Use an imperative,
conventional subject such as `fix(prompts): preserve token length`.

The maintainer who commits and pushes from this repository uses the personal
identity below. Set it on the maintainer's clone with these repository-local
commands.

```bash
git config --local user.name lxyuan
git config --local user.email lxyuan0420@gmail.com
git config --local commit.gpgsign false
```

After committing, verify the commit itself.

```bash
git log -1 --format='%an <%ae> | %cn <%ce> | %G?'
```

Both identity fields must match the maintainer. The signature field must be
`N`. Omit trailers, co-author lines, and tool attribution from published work.

Start the PR description with `This PR is:` and two to four bullets beginning
with `To`. Include `Closes #N`, the checked acceptance criteria, and the
verification commands and results. For GPU work, include the hardware and
Metal test output. Update user-facing docs and the changelog when applicable.

Refer to upstream work through the numbered background items in roadmap #296.
Keep upstream repository names in code spans. Keep upstream URLs and
cross-repository issue references out of PRs, commits, issues, and comments
to avoid creating backlinks. The maintainer decides what to send upstream.

Self-review the complete diff and resolve review findings. Check the PR's
Ubuntu and macOS results, including the required Metal job. Merge the verified
head as one commit on the default branch and confirm the linked issue closed.

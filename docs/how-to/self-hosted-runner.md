---
quadrant: how-to
---

# Run Metal checks on a self-hosted Mac

Use a self-hosted Apple Silicon runner available to your repository. In GitHub Actions, open **Runners** and check which labels the runner advertises. A job must match every label in its `runs-on` list. A runner with the default labels for Apple Silicon can match this selector.

```yaml
runs-on: [self-hosted, macOS, ARM64]
```

In a maintainer-triggered job, check out the reviewed revision and install `uv`. Run these commands from that checkout with a Metal device available to the runner process.

```bash
uv sync --frozen --extra metal --group dev
MBI_REQUIRE_METAL=1 uv run pytest -m metal --junitxml=runs/metal-tests.xml
uv run mbi bench --quick --out runs/metal-bench.json
```

Keep the JUnit file and benchmark JSON with the job. A successful device probe and completed Metal tests establish what that runner executed. The repository's regular Metal CI uses GitHub-hosted hardware. [GitHub runner labels](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/use-in-a-workflow)

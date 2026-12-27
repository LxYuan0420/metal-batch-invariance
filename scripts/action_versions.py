"""List external GitHub Actions refs and their latest published stable release."""

from __future__ import annotations

import subprocess
from pathlib import Path

import yaml


def action_refs(workflows: Path) -> list[tuple[str, str]]:
    """Collect remote actions and reusable workflows from the checked-in workflow files."""
    refs = set()
    for path in sorted(workflows.iterdir()):
        if path.suffix not in {".yml", ".yaml"}:
            continue
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job in document["jobs"].values():
            for item in (job, *job.get("steps", ())):
                uses = item.get("uses", "")
                if "@" in uses and not uses.startswith(("./", "docker://")):
                    name, ref = uses.rsplit("@", 1)
                    repo = "/".join(name.split("/")[:2])
                    refs.add((repo, ref))
    return sorted(refs)


if __name__ == "__main__":
    print("Repository | Workflow ref | Latest stable release", flush=True)
    print("--- | --- | ---", flush=True)
    for repo, ref in action_refs(Path(".github/workflows")):
        tag = subprocess.check_output(
            [
                "gh",
                "release",
                "view",
                "--repo",
                f"github.com/{repo}",
                "--json",
                "tagName",
                "--jq",
                ".tagName",
            ],
            text=True,
            timeout=30,
        ).strip()
        print(f"{repo} | {ref} | {tag}", flush=True)

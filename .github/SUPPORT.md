# Project support

Use [GitHub Issues](https://github.com/LxYuan0420/metal-batch-invariance/issues)
for usage questions, bug reports and measurement results. Report a suspected
vulnerability through the [private security contact](SECURITY.md).

## Which versions receive fixes?

| Version | Fix policy |
| --- | --- |
| Current `main` | Development fixes land here. Include the commit SHA when reporting from a checkout. |
| Latest stable minor line, once published | Receives applicable bug and security fixes in patch releases. Use the latest patch in that line. |
| Earlier minor lines and prereleases | Upgrade to the current stable line, or reproduce on `main` during development. |

A stable minor line reaches end of life when the next stable minor or major
line is released. Prereleases do not end support for the current stable line.
At the time this policy was introduced, development was on `0.1.0.dev0` and
the project had no published stable release. [Published releases](https://github.com/LxYuan0420/metal-batch-invariance/releases)
· [API compatibility](../docs/reference/api-stability.md)

## Report a bug

Use the [bug template](https://github.com/LxYuan0420/metal-batch-invariance/issues/new?template=bug.md).
Include the command, expected and observed results, and a small reproducer.
For inference, add the model revision, batch sizes, slot and chip. For a
completed run, extract its manifest from the first JSONL record.

```sh
head -n 1 run.jsonl > manifest.json
```

Review the manifest for private paths, model identifiers and environment
values before attaching it. If the command failed before it wrote a run file,
include the package versions and the error message. For a successful run
that shows batch-dependent output, use the [measurement template](https://github.com/LxYuan0420/metal-batch-invariance/issues/new?template=measurement.md).

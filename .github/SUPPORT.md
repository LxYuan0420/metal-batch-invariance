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

Use the [bug form](https://github.com/LxYuan0420/metal-batch-invariance/issues/new?template=bug.yml)
for a failure or regression. Use the [measurement form](https://github.com/LxYuan0420/metal-batch-invariance/issues/new?template=measurement.yml)
to share a completed comparison.

Maintainers aim to review new reports within a week. See
[issue triage](../docs/maintainers/triage.md) for priorities and follow-up.

Use only synthetic or public inputs. Include a command others can run, the
observed result, hardware and software versions. You can copy version numbers
from the first JSONL record. Keep raw manifests, archives, credentials and
private paths out of public issues.

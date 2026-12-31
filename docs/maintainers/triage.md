---
quadrant: how-to
---

# Triage an issue

Start with [unanswered reports](https://github.com/LxYuan0420/metal-batch-invariance/issues?q=is%3Aissue+is%3Aopen+comments%3A0+-label%3Aroadmap+-label%3Aepic+sort%3Acreated-asc).
Aim to acknowledge new reports within a week. Give a reproduction result
or the next check. A response does not set a fix date.

## Review the evidence

1. Check for a duplicate and link the original report. Keep new hardware
   or version evidence in the discussion. Direct security reports to the
   [private reporting instructions](https://github.com/LxYuan0420/metal-batch-invariance/security/policy).
2. Reproduce with a public input and the reported versions. For generation,
   compare the prompt alone and in the reported slot. Repeat the same batch
   to separate run-to-run variation from a batch effect. For a slowdown,
   [check paired times and emitted token counts](../how-to/measure-performance.md).
3. Use `bug` for a failure and the closest `area/*` label for the owner.
   Use `area/verification` for measurement reports. Add `needs-metal` if
   the next check needs an Apple GPU. Record the missing chip or version.

## Work queues

These views use the labels on each issue. Assign the issue when work starts.

| Queue | Use it for |
| --- | --- |
| [P0](https://github.com/LxYuan0420/metal-batch-invariance/issues?q=is%3Aopen+is%3Aissue+label%3Apriority%2Fp0) | A wrong verdict, a release blocker or a broken supported path with no workaround. |
| [P1](https://github.com/LxYuan0420/metal-batch-invariance/issues?q=is%3Aopen+is%3Aissue+label%3Apriority%2Fp1) | A reproducible gap with a workaround. |
| [P2](https://github.com/LxYuan0420/metal-batch-invariance/issues?q=is%3Aopen+is%3Aissue+label%3Apriority%2Fp2) | A lower-impact improvement or investigation. |
| [Needs Metal](https://github.com/LxYuan0420/metal-batch-invariance/issues?q=is%3Aopen+is%3Aissue+label%3Aneeds-metal) | Hardware evidence still needed. |

## Follow up

If a report needs more information, ask for the smallest missing detail.
After 30 days without a reply, follow up once. If another 14 days pass
and the problem still cannot be reproduced, a maintainer can close it
with instructions to reopen. Keep confirmed defects open. Never close
`roadmap` or `epic` issues for inactivity.

Once a year, [review the plan](https://github.com/LxYuan0420/metal-batch-invariance/issues/new?template=yearly-plan.md)
against measured results. Link decisions from the
[roadmap](https://github.com/LxYuan0420/metal-batch-invariance/issues/296)
and keep the original issue numbers for work that carries over.

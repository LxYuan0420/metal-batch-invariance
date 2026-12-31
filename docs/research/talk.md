---
quadrant: how-to
---

# Would your old regression test still pass?

## Five-minute abstract

A greedy language model should give the same answer when another request
joins the batch. What happens to answers that already agreed when we fix
the ones that changed? On an Apple M2 Max, we ran 100 prompts through
a quantized Qwen worker, first alone and then with 31 neighbors. Eighteen
answers changed. One example shows two candidate tokens trading places
after 53 identical choices. Fixing the projection and attention schedules
made all 100 answers repeat across batch sizes. It also replaced four
answers that had been stable. In this live demonstration we use recorded
Metal runs to separate consistency from preservation. We start with a
deliberate failure, check the two workers, and inspect the changed answers.
The demonstration runs offline on a laptop with Python. You can take
the same checks back to your serving stack and decide which changes
belong in a regression test before changing worker settings.

## Twenty-five-minute abstract

A model server can change a greedy completion simply by processing an
unrelated request alongside it. A fix can make every measured completion
repeatable across batch sizes and still break a customer's regression
test. How should an engineer check both properties before changing the
worker?

We follow one prompt through a quantized Qwen2.5 worker on Apple
Silicon. The solo and batched runs share their first 53 generated token
IDs. At the next step two candidates swap rank. We inspect their
reported probabilities, identify what the trace establishes, and show
why the first differing intermediate value alone cannot assign blame to
a kernel. Then we examine how the number of activation rows can affect
a packed matrix multiply and how an attention kernel combines partial
results across a paged cache.

A controlled experiment runs four worker configurations on the same
prompts. With the stock worker, 82 of 100 complete sequences match.
Fixing both schedules brings that count to 100. Comparing all four
placements reveals that four previously stable answers changed. On a
second corpus, every configuration agrees on all token IDs, yet the
stock worker reproduces only 35 of 512 chosen scores. We explain why
this distinction matters when a trainer evaluates sampled tokens.

The final section compares the costs of two projection schedules. We
separate the total time for a corpus from a paired estimate on a
single batch and examine the cost paid by solo requests. An offline
demonstration checks the original archives without installing a model
server or downloading weights. Participants leave with a practical
procedure for auditing a serving change, including which records to
retain, which checks can fail a build, and how to describe results
without claiming correctness on hardware or workloads they have never
tested. A short checklist ties each claim to its source data.

## Run the demonstration

Use a checkout and Python 3.11 or newer. Run this command before the
session and leave the terminal open in the repository root. It also
works with networking disabled.

```sh
python3 -S -u -m examples.worker_study
```

Read out the three numbered steps. The two failure messages are part of
the demonstration. Stop if the command exits nonzero. If the laptop has
no Python installation, use the [recorded counts](worker-study.md) and
describe this as a walkthrough of saved results.

## Slide order and timing

Use the headings below as slide titles. The visual and the question on
each slide are the audience view. The speaker notes give the transition.

| Slide | Five minutes | Twenty-five minutes |
| --- | ---: | ---: |
| 1. One prompt | 0–1 min | 0–3 min |
| 2. First changed token | — | 3–6 min |
| 3. Reduction order | — | 6–10 min |
| 4. Change one operation | — | 10–13 min |
| 5. Offline demonstration | 1–3 min | 13–16 min |
| 6. Four changed answers | 3–4 min | 16–19 min |
| 7. Score agreement | — | 19–22 min |
| 8. Cost and decision | 4–5 min | 22–25 min |

---

### 1. One prompt, two placements

```text
Alone       [p003]                       → 64 generated tokens
Slot zero   [p003][p004] … [p034]        → 64 tokens for p003
```

**Should the other requests change what the first user reads?**

Speaker notes. Keep the checkpoint, prompt and greedy policy fixed.
Ask for a prediction. The [worker record](worker-study.md#3-experiment-and-controls)
uses 100 targets and a fixed rule for picking neighbors. In the short
version, go straight to the demo.

---

### 2. The first 53 choices agree

| At output index 53 | Solo | With neighbors |
| --- | ---: | ---: |
| Logprob of ID 5512 minus logprob of ID 3070 | +0.015625 | −0.03125 |
| Selected token ID | 5512 | 3070 |

**What can the sign tell us?**

Speaker notes. A positive gap favors 5512. A negative gap favors 3070.
Both choices have the same preceding tokens. After this point, a new
token also changes the input. Show the [other interventions](worker-study.md#2-from-a-score-difference-to-a-token-change).
A reported tie alone does not tell us how the sampler broke it.

---

### 3. A neighbor can change the order of addition

```text
FP32 with a = 16,777,216
(a + 1) − a   →   0
(a − a) + 1   →   1
```

**Where does a batch enter the calculation?**

Speaker notes. The first addition rounds to the nearest representable
value. Trace the row count into the packed multiply and the partition
choice into [paged attention](../explanation/rca-paged-attention.md).
Keep the 513-token operator example separate from the much shorter
prompt on slide 2.

---

### 4. Change one operation at a time

| Paged decode | Quantized projection | Sequences matching solo |
| --- | --- | ---: |
| Stock | Stock | 82/100 |
| Fixed | Stock | 87/100 |
| Stock | Fixed | 83/100 |
| Fixed | Fixed | 100/100 |

**Would either change suffice here?**

Speaker notes. Follow the [four configurations](worker-study.md#which-operations-are-necessary-on-this-sample).
Each row has its own solo reference. The last row says nothing yet
about preserving the first row's answers.

---

### 5. Run the offline check

```text
1   Inject a known failure       0 / 2 identical
2   Compare within each mode    82 / 100  →  100 / 100
3   Compare across modes       174 / 200 identical
```

**Why is the last denominator 200?**

Speaker notes. Run `python3 -S -u -m examples.worker_study`. Point to
the two expected failures and the final success message. The third check
includes both placements of every prompt. Those are 200 comparisons
of 100 targets. They are not independent trials.

---

### 6. Four previously stable answers changed

![Out of 82 stable answers 78 stayed the same and four changed. The remaining 18 split 11 to seven.](answer-changes.svg)

**Which answers need human review?**

Speaker notes. Start with the four orange squares. The new worker agreed
with itself while changing a result the old worker produced twice. The
[answer comparison](../how-to/read-a-report.md#did-the-new-run-preserve-the-old-answers)
measures equality. No part of this chart grades the answers.

---

### 7. Identical answers can carry different scores

| 512-token prompts | Sequences | Exact chosen scores |
| --- | ---: | ---: |
| Stock | 32/32 | 35/512 |
| Both operations fixed | 32/32 | 512/512 |

**What should a trainer check before using a sampled token?**

Speaker notes. Compare the probability assigned to the same token under
the same prefix. Use the [separate teacher experiment](worker-study.md#5-a-second-use-for-score-comparisons)
to explain why rescoring can differ. Neither test measures learning.

---

### 8. Choose what to protect before changing the default

| Total time for 100 calls | Solo | Batch 32 |
| --- | ---: | ---: |
| Stock | 62.57 s | 122.49 s |
| Fixed 32-row worker | 160.47 s | 160.60 s |

**Which cost matters for the traffic you serve?**

Speaker notes. Show the [timing methods](worker-study.md#4-generation-cost).
The batch total rose by 31.1%. Solo time rose to 2.56 times stock.
Finish with three checks. Keep a record of old solo outputs, compare
the new worker in both placements and time the workload that users run.

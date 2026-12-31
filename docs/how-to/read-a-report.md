---
quadrant: how-to
---

# How to read a report

Use `mbi run --batch-sizes 1,8 --out run.jsonl --report report.md` to
compare each prompt alone and in a batch of eight. To read the same run
again, use `mbi report run.jsonl --report report.md`. Both commands compare
each larger batch with the solo answer for that prompt.

Use `mbi compare A B --report comparison.md` for two runs, for example
before and after enabling invariant mode. Check the pair count first.
With zero pairs the agreement rate is unavailable. Markdown shows `n/a`
and the JSON field `summary.pct_identical` is `null`.

## Use the report in a regression test

```sh
mbi report run.jsonl --require-identical --report result.md
```

Both `report` and `compare` accept `--require-identical`. They write the
reports and exit with status 3 if any answer differs, a selected row
has no reference, or no pairs were compared. A successful check returns
0. Input and runtime errors keep their usual exit codes. The check uses
the recorded token IDs, token pieces or text. Score differences and
repeat controls remain separate measurements.

## Compare decoded answers

Use `--text` when one server returns only text or when token IDs have
different meanings across models. The default rejects mixed evidence.

```sh
mbi compare runs/direct.jsonl runs/served.jsonl --text --report runs/answers.md
```

This checks the exact saved strings, including spaces, line breaks and
empty answers. It works with `--against-solo` and `--require-identical`.
The report omits token positions, score gaps and KL. Repeat counts still
describe the original calls. Each engine counts tokens in its own units.
Check prompt formatting and stop settings before interpreting differences.

## Compare with a solo reference

To check whether new batches preserve the original solo answers, use

```sh
mbi compare stock.jsonl candidate.jsonl --against-solo --report comparison.md
```

If both files contain batches of one and eight, this compares only the
original solo answers with the new batches of eight, across all slots.
Both runs must use the same prompt file and `--max-tokens`. A shorter
token limit can cut off an otherwise identical answer. Every batched
candidate prompt needs a solo reference.

By default, when the reference file contains several batch sizes, compare uses only the
prompt IDs, batch sizes and slots present in both files. A missing width or
slot is skipped, even if that prompt has a batch-one reference elsewhere.
If any candidate rows have no match, the terminal, Markdown and JSON show
how many matched. For example, with sizes `1,2` versus `1,8`, even 100%
agreement covers only solo answers. Use `--against-solo` to check the
batches of eight. In JSON, compare `summary.n_pairs` with
`summary.n_candidates`, the count after selection and before matching.

The Markdown header describes the reference run. If the backend, model
or quantization labels differ, the terminal, Markdown and JSON `warnings`
list show both values. Token IDs can mean different things across models.
The default comparison also warns about different prompt file checksums
or `--max-tokens`. Check the prompt text and token limit before attributing
a change to batching.

When both runs used local MLX-LM or vLLM-Metal, the same warnings show
differences in the recorded chip, MLX and MLX-LM revisions. Two vLLM-Metal
runs also compare vLLM and vLLM-Metal. An unspecified value means the file
has no revision or chip name. These warnings use only the saved runs and
do not change the answer check. HTTP files describe the client machine,
so the comparison skips these checks when either run used a server.

A reference file with a single batch size can serve other batch sizes. A batch-one
baseline always uses slot zero. A larger reference batch must contain the
candidate's slot. The Cells table shows both widths. For a same-shape
timing comparison, use the same grid in both files. Both report commands require
one measurement per prompt, batch size and slot.

Use `--repeat-control 3` to repeat each unchanged batch three times.
**Target** counts how often the selected row matched its first result.
**Whole batch** requires every row to match. If the target matches 3/3
and the batch matches 2/3, a neighbor changed on one repeat. Both checks
include available token scores, even when the text stays the same.
Older recordings show `n/a` for the target because they saved only the
whole-batch count.

Identical means the token ids match, including length. The first divergence
is the earliest index that differs, or the shorter length when one sequence
is a prefix of the other. The max abs logprob is over the chosen token on
aligned positions through the shorter sequence. After the first mismatch,
the two chosen tokens can differ. A sequence can also stay identical while
its logprobs move. Partial KL uses only the top-k ids the backend returned,
renormalized, with missing ids at a floor of -80. It is not the full
vocabulary KL.

Latency is the wall time of the `generate` call that contained the prompt.
The slowdown is mean candidate latency divided by mean reference latency.
Token ids from the fake backend do not depend on that clock.

The three plots are the histogram of first-divergence indexes, the percent
of identical sequences by candidate batch size, and the mean latency by
candidate batch size.

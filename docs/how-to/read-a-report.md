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

## How fast was the target?

**Target tokens/s** counts only the selected prompt's output over the time
for the whole batch. If four prompts each generate four tokens in half a
second, the report shows 8 target tokens/s. The batch produced 32 tokens/s.
In JSON, `summary.token_rate_scope` is `"target"` for both
`tokens_per_s_ref` and `tokens_per_s_cand`.

Use `mbi perf` to measure aggregate throughput on a local backend. A run
does not record neighbors' lengths. They can stop at different times,
so multiplying the target rate by the batch size can give a wrong answer.

## Did the new run preserve the old answers?

Try the two archived Metal runs from the repository root. This comparison
works on CPU without model weights.

```bash
mbi compare results/acceptance/off.jsonl.gz \
  results/projection-schedules/tile32.jsonl.gz \
  --report runs/changes.md --json runs/changes.json
```

Read **Answer changes** (`answer_changes` in JSON) for each batch and slot.
The candidate matched its own solo result on all 100 prompts at batch 32.
Among 82 prompts where the reference already agreed, 78 kept their answer
and four changed in both placements. Among 18 where the reference differed,
the candidate matched the old solo answer 11 times and the old batch answer
seven times. These counts measure agreement. They do not grade the answers.

**Neither** counts stable candidates that match neither reference answer.
**Candidate differs** counts candidates whose own solo and batch answers
disagree. The table requires all four answers on the same comparison basis
with matching prompt checksums and token limits. It omits incomplete targets
and is unavailable with `--against-solo`.

## Check a model in CI

`mbi check --model "$MODEL"` uses MLX-LM. Use `--backend vllm-metal` in a
Metal worker environment. The default check uses ten bundled prompts,
slot zero, batches 1 and 8, up to 16 greedy tokens, and one repeat of each
full batch. It requires identical token IDs and chosen scores across widths.
Repeats also compare text, neighbors and available alternatives. A mismatch
returns 3. Run and input errors return 1 or 2. No file is written by default.

To reproduce a failure for one prompt, keep the rest of the file as
neighbors. For example, save these two lines in `cases.jsonl`.

```jsonl
{"index":0,"prompt_id":"total","category":"short","text":"Calculate 12 + 8 * 2."}
{"index":1,"prompt_id":"capital","category":"short","text":"What is the capital of Peru?"}
```

```sh
mbi check --model "$MODEL" --prompts cases.jsonl --target capital \
  --batch-sizes 2,8 --slots 0,mid,last --repeat-control 2 --json check.json
```

Solo is automatic. The middle and last seats coincide at width two, so
this checks five distinct batched placements. Two additional repeats
per placement, including solo, bring the total to 18 generation calls.
Use `--limit` instead of `--target` to check the first N prompts.

On an M2 Max with Qwen2.5-0.5B-Instruct-4bit, MLX 0.32.5 and MLX-LM
0.32.2, all five placements produced identical tokens. All five changed
chosen scores, so the command returned 3. To try the same comparison,
add `--out stock.jsonl` to the command above. Then replace that option
with `--reference stock.jsonl --ops solo_qmm,unpad` and choose a new
JSON path. In this example the second run matched all six saved-solo
comparisons, including the current solo answer.

The JSON contains `passed`, separate verdicts under `checks`, pair metrics
and repeat counts. The saved-solo verdict is null without a reference.
A repeat can change a neighbor while the target still matches. Compare
`matches` with `target_matches` to tell them apart. The file includes prompt
IDs but omits prompt text and completions. It is written on exit 0 or 3.
Use the exit code to detect errors before reading a result from a prior run.

A change that affects both widths equally can pass the within-run check.
Save a trusted run before upgrading, then use its solo rows as a reference.

```sh
mbi check --model "$MODEL" --out before.jsonl
mbi check --model "$MODEL" --reference before.jsonl
```

The first command preserves the original run even when it detects drift.
Use the same backend, model identifier, prompt file and sampling settings.
Keep the model revision pinned separately. To compare a fix with stock,
add `--ops solo_qmm,unpad` on the second MLX-LM call for affine Q4 models.
A recording contains model paths and completions. Keep it local unless
you have checked what it contains.

To run this probe in another repository, use an Apple Silicon runner
with Python 3.11 or newer and the selected backend installed. This step
uses the caller's interpreter and model. It does not install dependencies
or upload files. Pin the action to the reviewed commit for reproducible CI.

```yaml
- uses: LxYuan0420/metal-batch-invariance/.github/actions/check@main
  with:
    python: .venv/bin/python
    backend: vllm-metal
    model: mlx-community/Qwen2.5-0.5B-Instruct-4bit
```

To test one request in a downstream project, add these optional fields
under `with`. Use the same prompt file and token limit as your baseline.

```yaml
    prompts: cases.jsonl
    target: capital
    batch-sizes: "2,8"
    slots: "0,last"
    repeat-control: "2"
    max-tokens: "16"
    json: runs/check.json
```

A mismatch fails the step and still writes the verdict. Read it in a later
step with `if: failure()`. A setup error can leave an old file in place,
so use a fresh path on persistent runners.

Use `reference` to supply a workspace-relative file. Use `backend: fake`
with `model: smoke` to verify the wiring on Linux without a GPU.

## Repeat one prompt with the same neighbors

Use the prompt ID from your report. The following example makes one call
and seven more with the same inputs. It needs the same worker setup and
model snapshot as your original run. Keep the engine capacity, sampling,
batch size, slot and prompt corpus unchanged.

```sh
mbi run --backend vllm-metal --model "$MODEL" --target p003 \
  --batch-sizes 32 --slots 0 --max-tokens 64 --repeat-control 7 \
  --out runs/p003.jsonl
mbi report runs/p003.jsonl --require-repeatable target --report runs/p003.md
```

`--target` selects one ID from the full prompt file. Its original index
still determines the neighbors, including wraparound. Use the same
`--prompts` path for a custom corpus. Replay restores the selection and
checks the entire file. Choose either `--target` or `--limit`.
The Markdown report names the target and the JSON report records it in
`target_id`, even when the run contains only one batch size.

`target` checks the selected output against the first call, including the
recorded scores. Use `--require-repeatable batch` to include all neighbors.
Both work without a solo row and return 3 if any requested repeat differs
or the evidence is incomplete. Older files may have whole-batch counts
only. These checks compare repeats within a run. Use `mbi compare` to
check a new run against the earlier one.

### Reproduce a change in worker scheduling

An offline call with eight requests can start by processing just one prompt.
Run these commands from the checkout in a vLLM-Metal environment. Set
`MODEL` to a local `mlx-community/Qwen2.5-0.5B-Instruct-4bit` snapshot.

```sh
python -m examples.worker_admission --model "$MODEL"
python -m examples.worker_admission --model "$MODEL" --invariant
```

The example starts with `p000` and adds `p001` through `p007` one step
later. It then starts with two, three and eight requests before repeating
the first split. It checks the actual worker steps in process. **Token changes**
lists prompts whose generated IDs changed. **Other changes** means the IDs
matched but the text or scores differed. The invariant command exits 3 for
either kind of change. This controlled test uses the bundled prompts and
does not reconstruct the scheduler history of a saved run.

For a two-request reproducer, see
[the standalone worker test](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/patches/vllm-metal-e9015f6c-greedy-neighbor.md).
It checks that both requests actually ran together before comparing the
target's tokens and scores.

#### Locate the first change

Add `--trace p001` to follow one request from prefill through decode.
Add `--rollover` to finish the lead request after two tokens and admit the last prompt
while the middle six requests decode. The worker must actually schedule
the replacement alongside the six survivors. The largest initial group
is seven for this test.

```sh
python -m examples.worker_admission --model "$MODEL" --trace p007 --rollover
python -m examples.worker_admission --model "$MODEL" --trace p007 --rollover \
  --ops solo_qmm,solo_paged
```

Token 0 is the prediction from prefill. The trace follows the request ID
when its slot changes and checks each decode input against the previous
prediction. It compares fingerprints of Qwen2 layer norms and projections
only while the token prefixes match. A changed input can come from an
earlier operation outside the trace. Keep tracing off for timings.

For example, on an M2 Max with engine source `e9015f6c`, `p007` had a
matching prefill. Starting seven requests instead of one changed its
scores during rollover. The first observed difference was
`token 13 (packed rows 7 to 1)   layer 0 gate_proj output on identical input`.
The IDs still matched. With `--ops solo_qmm`, all observed operations
and scores matched.

In the same environment, starting two requests together
changed the first query projection of `p001` on identical input and
changed its generated tokens. With the original two arrival groups,
`--ops solo_qmm` alone restored every completion. `--ops solo_paged`
alone left that change in place. Both controls together also preserved
the answers and scores during rollover. These comparisons use the same
worker settings for each reference and replay. Use `mbi check --reference`
to test against separately recorded stock answers.

## Use the report in a regression test

```sh
mbi report run.jsonl --require-identical --report result.md
```

Both `report` and `compare` accept `--require-identical`. They write the
reports and exit with status 3 if any answer differs, the selected
placements are incomplete, a selected row has no reference, or no
pairs were compared. A successful check returns
0. Input and runtime errors keep their usual exit codes. The check uses
the recorded token IDs, token pieces or text. Score differences and
repeat controls remain separate measurements.

For example, a file can end after three matching batch rows even though
the manifest requested 100. The report shows the three observed pairs
and warns about missing placements. A strict check fails. A smaller run
declared with `--limit` or `--target` is valid. With `--against-solo`,
only the candidate's declared batches larger than one need coverage.

Use `--require-identical-scores` to check both the answer and every chosen
token's logprob. It returns 3 after saving the reports if any answer differs,
any score differs or either run lacks a complete, nonempty score sequence.
It also checks coverage. This needs token IDs or token pieces, so omit `--text`.

**Equal scores** counts matches among identical answers with every score
present. For example, `45/93` means 48 of the 93 fully scored matching
answers changed at least one logprob. Missing scores do not count as a
match or a difference. The JSON summary and cells give `n_identical_scores`
and `n_scored`. Each pair's `scores_identical` is `null` when scores cannot
be compared. Equality is numerical, so positive and negative zero match.

## Check an MLX upgrade

Set `MODEL` to the same local checkpoint directory for both runs. From the
checkout on Apple Silicon, try four prompts first.

```sh
for mlx in 0.32.4 0.32.5; do
  uv run --isolated --no-project --python 3.12 \
    --with "mlx==$mlx" --with "mlx-metal==$mlx" \
    --with mlx-lm==0.32.2 --with transformers==5.26.0 \
    python -m mbi run --backend mlx-lm --model "$MODEL" --quantization 4bit \
    --batch-sizes 1,32 --slots 0 --max-tokens 64 --limit 4 \
    --out "runs/$mlx.jsonl" --report "runs/$mlx.md" || exit 1
done
uv run --frozen mbi compare runs/0.32.4.jsonl runs/0.32.5.jsonl \
  --require-identical-scores --report runs/upgrade.md --json runs/upgrade.json
```

The two individual reports compare batches against their own solo answers.
In `upgrade.md`, read the 1 vs 1 row first. Those changes occurred with
no neighbors. The 32 vs 32 row compares the same batch across releases.

On an M2 Max with Qwen2.5-0.5B-Instruct-4bit (`a5339a4`), removing
`--limit 4` gave 93/100 matching solo answers across these releases.
Only 45 of those 93 also matched on every score. At batch 32, all 100
answers and scores matched across releases. Repeating both runs with
`--ops qmm,unpad` gave 100/100 matches on answers and scores within each
release. Across releases, 89/100 solo answers matched and none of those
89 had identical scores. Keep a recording from before the upgrade even
when the [fixed tiles](../explanation/rca-quantized-matmul.md#why-the-mlx-version-matters)
pass the batch check.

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

When a repeat fails, each rate names the first affected prompt in
corpus order. The two IDs can differ. A neighbor can change before the
target does. Use the ID with [`--target`](#repeat-one-prompt-with-the-same-neighbors) and the
same corpus, batch size and slot to try that batch again. JSON reports
store the IDs as `first_batch_mismatch` and `first_target_mismatch`.
A null ID means the check passed or the count was unavailable. The
saved counts cannot tell which token or score changed.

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

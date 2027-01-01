---
quadrant: how-to
---

# Check Qwen sparse attention on Metal

From this repository, use the Python environment that runs vLLM-Metal on your
Mac. It needs the [Split-KV QSA launcher](https://github.com/vllm-project/vllm-metal/commit/e9015f6c69a3f068c359d06095cfce53c07455a5).
The check needs no model weights or running server.

```sh
python -m mbi qsa
```

To use trained projections, pass the local shard containing
`model.layers.3.self_attn` from `mlx-community/Qwen4-35B-A3B-4bit-text`
(revision `a273992c21ffb7ce7fdfd67c360a6497d5bb364f`). This requires
safetensors and PyTorch in the same environment. Only the Q, K, V and
normalization tensors are read. The JSON records their combined SHA-256.

```sh
python -m mbi qsa --qkv-shard "$MODEL/model-00003-of-00007.safetensors" \
  --out runs/qsa-projections.json
```

The probe applies the layer's 4-bit projections and Q/K normalization to
seeded BF16 hidden states. It isolates attention scheduling by holding the
selected groups fixed. It skips position encoding, the learned indexer
and the rest of the model. These results cannot predict generated answers.

On an M2 Max with MLX 0.32.5 and engine source `e9015f6c`, the mixed case
matched 0/32 native FP16 rows and 3/32 native BF16 rows against isolated
requests. The chunked case matched 95/111 and 97/111 respectively. The
planned schedule matched every row in both formats.

Each fraction counts query rows whose output bits match the same work in
isolation. **Native** uses the engine's batch schedule. **Planned** keeps the
split count the engine would choose for the isolated input. A changed row can
still be within the usual numerical tolerance.

The **mixed** case packs one decode token with a 31-token prefill. The
**chunked** case pairs the last 16 tokens of a 2,305-token prompt with
a new 95-token prompt. Both cases print two lines.

- **Requests** keeps each request's prefill rows together when running it
  alone. Use this comparison for a serving workload.
- **Single rows** runs each query alone. Use this comparison to isolate
  scheduling effects inside the attention operator.

The check exits unsuccessfully if the planned output drifts. To fail on
native drift as well, use `--require-invariant`. An optional JSON report
is written before the verdict.

```sh
python -m mbi qsa --timing-pairs 100 --out runs/qsa.json
```

When a replay differs, the command names the first changed row for each
schedule. For example, `native row 1 (2 words)` means two output values
changed in the second query. Row numbers start at zero.

On an M2 Max with MLX 0.32.5, native QSA used one split for the packed
chunked case. In isolation the two chunks used four and one respectively.
All 16 target rows changed while the 95 neighbor rows matched. Planning
by request restored all 111 rows in both FP16 and BF16. This check uses
the installed launcher and needs no patch.

In the JSON, `native_changed_words_by_row` and
`segmented.changed_words_by_row` compare every query with its single-row
replay. For a packed prefill, use `by_request.native_changed_words_by_row`
and `by_request.changed_words_by_row` to keep each request intact.
`direct.changed_words_by_row` uses the direct-write reference. The fields
`changed_words` and `first_difference` describe only the target at `slot`,
the final target row (15 in the chunked case).

Equal counts can hide different rows. On an M2 Max with MLX 0.32.5,
native BF16 matched 2 of 32 mixed queries in both comparisons. Rows 9
and 13 matched by request. Rows 13 and 30 matched in single-row replay.

The time ratio is the median paired planned/native latency. Timings include
host planning, device indexing and synchronization. They exclude reference
replays. Peak MiB measures extra MLX allocation above resident inputs per
warm call. The JSON includes a separate direct-write control measured
against its own direct-write baseline.

The original launcher has no split override. On that version the command
prints `diagnostic` and temporarily intercepts the selector in its own
process. Keep the diagnostic out of serving processes. Its timings include
the hook overhead.

## Check which groups the trained indexer selects

Does the target select the same groups when other requests join?
This check compares the target alone and alongside 31 short requests.
It reads five trained tensors from the same layer 3 shard as `--qkv-shard`.

Set `MODEL` to the pinned Qwen4 text snapshot above. Only `config.json`
and `model-00003-of-00007.safetensors` are needed. Set `METAL` to a
vLLM-Metal checkout at `e9015f6c` with its test dependencies installed.

```sh
PYTHONPATH="$METAL" python -m examples.qsa_indexer --model "$MODEL"
```

The target starts with 2,304 tokens and each neighbor with 64. The example
checks that the target's prefill selections match, then compares 64 decode
steps using the engine's paged indexer and a fresh cache for each run.
The control uses `solo_qmm` for the packed decode projection. Exit code 3
means the control changed a projection or group selection. Add
`--require-invariant` to treat native drift as a failure too.

On an M2 Max with MLX 0.32.5, native projections changed on 256/256 steps
across seeds 2049 to 2052. The selected groups changed on 73/256 steps.
At step 0 of seed 2049, group 31 replaced group 71. The control matched
every projection and group selection. These are seeded BF16 hidden states.
The check stops before attention and does not generate tokens.

## Check a trained next token across all 40 layers

Set `MODEL` to the full local snapshot above and `METAL` to the engine
checkout. Use its test dependencies and MLX-VLM 0.8.5. The example reads
four layers at a time and looks up only the n-gram rows the model requests.

```sh
PYTHONPATH="$METAL" python -m examples.qsa_checkpoint --model "$MODEL"
```

The target starts alone with 2,048 tokens. Its final 16 tokens arrive
alone, beside a new 95-token request or beside a new 2,112-token request.
The check repeats the solo run with fresh caches. It verifies a paged QSA
call at every sparse layer in both steps. Add `--require-invariant` to
exit with code 3 on a change in expert sets, selected group IDs or logits.
An unstable solo repeat or a routing change before the neighbor joins
invalidates the comparison.

On an M2 Max with MLX 0.32.5 and engine `e9015f6c`, all four runs picked
**token 18**. The table compares the target with its solo run. Each
routing count is the number of changed (layer, token) pairs in the final
16 positions. Log probabilities use float64 normalization of the logits.

| Schedule | Expert sets / 640 | Group lists / 160 | Changed logits / 248,320 | Chosen log probability |
| --- | ---: | ---: | ---: | ---: |
| Solo | 0 | 0 | 0 | −0.01398736 |
| Short neighbor | 400 | 57 | 246,529 | −0.01652178 |
| Long neighbor | 408 | 55 | 246,412 | −0.01313683 |
| Solo repeat | 0 | 0 | 0 | −0.01398736 |

Expert sets first changed at layer 1, position 2,052 in both batches.
Group IDs first changed at layer 3, position 2,057 for the short neighbor
and 2,058 for the long one. Indices start at zero. The expert change
precedes the first sparse layer, so isolating QSA alone cannot explain
the full difference.

The measurement used fixed token IDs, BF16 states and four-layer runs
with lossless state handoff. Peak MLX allocation was 3.41 GiB in the
largest verification run. This excludes host memory and mapped shards.
This checks one greedy prediction with the paged runtime. It does not
measure the frequency of changed answers in server traffic.

### Compare with the original solo result

```sh
PYTHONPATH="$METAL" python -m examples.qsa_checkpoint --model "$MODEL" --isolate
```

This prints both the native comparison and a control against the same
unmodified solo run. The control keeps the cache updates packed. It runs
quantized projections, expert blocks and sparse reads at each request's
own width, then reads the target's last token alone. The command exits
with code 3 if the control differs. Add `--require-invariant` to fail
on native drift as well.

On the same M2 Max replay, both neighbor schedules now matched native
solo at every expert and sparse layer. All 248,320 logits matched bit
for bit. Token 18 had the same log probability of −0.01398736.
Peak MLX allocation in the four-layer control runs was 3.54 GiB.

Why include sparse reads if the first expert change happens earlier?
In the first four layers, separating projections and expert blocks
restored the routing choices for both neighbors. The input to the
attention output projection still differed in 14 values for each.
Using the target's solo sparse schedule restored those values too.

The control uses temporary call hooks in the example process. Run it
separately from any server. It works with the stock checkout and with
the optional QSA patch below.

## Reproduce the model cases without a patch

Use a vLLM-Metal checkout at `e9015f6c` with its test dependencies,
native extension and Metal libraries installed. Set `METAL` to the checkout
path and run this command from the batch invariance repository.

```sh
PYTHONPATH="$METAL" python -m examples.qsa_model --native
```

Read the **packed** rows first. They show how the original model handles
both requests together. The **per request** rows keep projection widths
at their solo sizes while leaving attention packed. Both use the original
QSA launcher. This mode reports differences and exits successfully when
the experiment completes. It skips the planned split and one-split controls.

The model example uses private test helpers. The tested stack was vLLM
`0.36.0+cpu`, PyTorch `2.14.0`, MLX `0.32.5`, MLX-LM `0.32.3.dev12+g4cfc64784`
and MLX-VLM `0.8.5`. Use that checkout's environment for the example.
Older vLLM builds can fail on `KVCacheGroup` (0.34) or `state_alignment` (0.35).

### Compare the two native launchers

Run the same `--native` command with `METAL` pointing to the parent
revision `c897ddaf`, then to `e9015f6c`. Compare **native packed** rows
with each revision's own solo results. Keep the dependencies fixed.

To check whether the solo reference itself changed, set `PARENT` and
`SPLIT_KV` to those two checkouts. Run from this repository with the
same Python environment for both.

```sh
mkdir -p runs
PYTHONPATH="$PARENT" python -m examples.qsa_model --solo > runs/parent.txt
PYTHONPATH="$SPLIT_KV" python -m examples.qsa_model --solo > runs/split-kv.txt
diff -u runs/parent.txt runs/split-kv.txt
```

Each FP16 request prints the greedy IDs and separate SHA-256 hashes
for the seeded weights, sorted expert sets and full FP32 logits. Hashes
include array names, shapes, dtypes and bytes. A difference in the logits
alone can leave every greedy decision unchanged. On the tested M2 Max,
only the eight `logits` lines changed.

On the M2 Max, both revisions changed one of eight generated answers
across the four FP16 seeds. The affected request changed. The table
counts matching generated positions for token changes and compares
expert sets under the same solo inputs.

| Seed and observation | Parent | Split-KV |
| --- | --- | --- |
| 8092, target generation | 8/8 | 5/8, first difference at step 5 |
| 8115, neighbor input 100, layer 6 | [0, 7] → [0, 1] | Same change |
| 8145, target generation | 0/8 | 8/8 |
| 8227, target input 273, layer 7 | [6, 7] unchanged | [6, 7] → [1, 6] |

Seeded parameter bytes matched across revisions. All 62 solo token
IDs and 12,176 solo expert sets matched, though each of the eight solo
logit arrays changed. Holding projections at solo widths reversed the
8145 result to 8/8 on the parent and 0/8 with Split-KV. The controls
below separate the split decision from the other changes in that revision.

## Check the planned splits

For the full comparison, apply the patch in a **disposable** test checkout.

```sh
git -C "$METAL" apply "$PWD/patches/vllm-metal-e9015f6c-qsa.patch"
(cd "$METAL" && python -m pytest tests/attention/test_qsa_batch_invariance.py)
PYTHONPATH="$METAL" python -m mbi qsa --timing-pairs 100
PYTHONPATH="$METAL" python -m examples.qsa_model
```

The included standalone test compares first, middle and last rows with
solo replay at the same split count. It requires no checkpoint or MBI
imports. A 32-row launch normally skips the split used at batch one.

The patch leaves native scheduling as the default. The example assigns
`request_attention` to each QSA wrapper on the test model. It uses the
scheduler's request boundaries and visible lengths, groups rows that share
a split count and restores the original row order. It reuses the native
Metal shaders and leaves page tables and cache storage in place.

The example runs a seeded eight-layer Qwen4 model from the upstream test
suite. A 95-token prompt joins a 272-token prompt at the first decode step.
The command compares each request with its own native solo run. It checks
the original configuration with all eight experts and a second configuration
that selects two experts per token. Each packed configuration runs twice.

- **Replay IDs** counts matching predictions when both runs consume the
  solo tokens. The logit and expert columns use these identical inputs.
- **Generated IDs** counts matching positions when each request feeds back
  its own greedy choice. A changed token can alter every later input.

The example fails if the combined configuration changes any next-token
logit or selected expert set in either pass. All counts below use replay
unless described as generation.

The two controls address different sources of drift. Planning QSA keeps
each request's split count. Running dense projections and each mixture of
experts block per request also preserves their input widths. The model
still uses packed attention and paged state updates. Only the example's
model uses these replacements.

## What to expect on an M2 Max

With the patch above and MLX 0.32.5, the mixed request case matched 32 of
32 rows in both FP16 and BF16. Native scheduling matched 0 and 2 rows
respectively. Over 100 warm pairs, the planned call took 15% longer in
FP16 and 14% longer in BF16. Extra peak allocation rose from 0.25 to 2 MiB.

In the original FP32 case (seed 8007), every configuration matched all eight target tokens
and seven neighbor tokens. The table counts bitwise matches across the
512 next-token logits at each step.

| QSA | Projections and experts | Target (all) | Neighbor (all) | Target (top 2) | Neighbor (top 2) |
| --- | --- | ---: | ---: | ---: | ---: |
| Native | Packed | 971/4096 | 870/3584 | 992/4096 | 790/3584 |
| Planned | Packed | 958/4096 | 887/3584 | 972/4096 | 864/3584 |
| Native | Per request | 1555/4096 | 1145/3584 | 1569/4096 | 1124/3584 |
| Planned | Per request | 4096/4096 | 3584/3584 | 4096/4096 | 3584/3584 |

The per-request calls add work. In a separate timing run with two experts
per token, the median time for all eight model steps went from 148 to
164 ms. The last six steps, when both requests were decoding, went from
43 to 57 ms. These are medians across 12 alternating pairs after one warm-up
pair. Each step includes the paged forward pass and synchronized evaluation
of logits and cache updates. It excludes setup and reference runs.

## When the decisions change

The same command also runs two FP16 cases selected to expose different
failures. It records the expert IDs passed to the grouped MLP before any
internal reordering. Each comparison checks membership at one input position
and layer, including prefill. This gives 2,232 target and 808 neighbor
comparisons. Positions, layers and prediction steps start at zero.

| Seed | Native packed result against solo | Changed expert sets |
| --- | --- | --- |
| 8092 | Target step 5 picked token 407 instead of 274 | None |
| 8115 | All 15 predictions matched | Neighbor input 100, layer 6 selected [0, 1] instead of [0, 7] |

Planning QSA alone kept both differences. Running projections and expert
blocks per request restored all logits and expert sets in both FP16 cases,
with either attention plan. Matching sets leave the routing weights and
reduction order unchecked. These are small synthetic regressions. They
cannot estimate the frequency of either failure in trained checkpoints.

### Isolate a change in the attention split

The last two FP16 cases prefill the first 256 target tokens alone. The
final 16 arrive with the 95-token neighbor. Both requests now make eight
predictions. The cached prefix contributes to the expert trace only.

On the M2 Max, QSA used four KV splits for those 16 tokens alone and one
when packed. Keeping projections and expert blocks at their solo widths
exposed two different effects.

| Seed | Native QSA with per-request projections | Exact target logits | Changed target expert sets |
| --- | --- | --- | --- |
| 8145 | First prediction changed from token 309 to 201 | 2,147/4,096 | 0/2,232 |
| 8227 | All predictions matched. Input 273 at layer 7 selected [1, 6] instead of [6, 7]. | 1,965/4,096 | 1/2,232 |

For seed 8145, token 201 rose from 0.5283203125 to 0.52880859375, tying
token 309. The lower ID won. Packed projections masked this token change.
For seed 8227 the expert change also occurred with packed projections.

The one-split control runs the target alone and changes only the final
prefill chunk to one split. It reproduced every target logit and expert
set in the table's two packed runs. Keeping the solo split count and
per-request projection widths restored all 8,192 logits and 3,048 expert
sets across both requests in each case.

### What changes during generation?

| Case | Matching target predictions in replay | Matching generated tokens | Changed target expert sets during generation |
| --- | ---: | ---: | ---: |
| 8092, native QSA and packed projections | 7/8 | 5/8 | 14/2,232 |
| 8145, native QSA and per-request projections | 7/8 | 0/8 | 53/2,232 |

In the first case, generated tokens differed from step 5 onward. In the
second, the tie at step 0 changed the entire eight-token continuation.
The later expert differences include the effect of different input tokens.
Use the replay columns to isolate the original numerical change.
Both controls together restored every generated token, logit and expert
set for both requests in these cases.

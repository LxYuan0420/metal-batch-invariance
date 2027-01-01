# Changelog

## Unreleased

- Report and comparison commands now finish rendering all requested files before replacing previous results. A failed plot leaves the previous Markdown, JSON and figures intact. Benchmark JSON rejects nonfinite timings.

- Use `mbi run --target p003` to [repeat one prompt](docs/how-to/read-a-report.md#repeat-one-prompt-with-the-same-neighbors) with its original neighbors. Check the target or the whole batch with `mbi report --require-repeatable`.

- Compare archived `.jsonl.gz` runs directly with `mbi compare`. [Answer changes](docs/how-to/read-a-report.md#did-the-new-run-preserve-the-old-answers) shows when a candidate changes a previously stable answer.

- `--ops solo_qmm` shares affine 4-bit weights across decode requests on [tested MLX releases](docs/reference/invariant-mode.md#run-one-configuration). Use `mbi compare --against-solo --require-identical-scores` to check your saved stock answers and scores.

- The `metal` extra now requires MLX 0.32.4 or newer for FP32 split-K partials in quantized projections. Run `uv sync --frozen --extra metal` to use the tested stack. The base installation is unchanged.

- `--repeat-control` now shows whether the selected prompt changed when a repeated batch differed. New runs use schema 1.5. Older recordings remain readable.

- Try `--ops matmul_tile32` with MLX-LM to keep dense projections at 32 rows. The [two-prompt check](docs/reference/invariant-mode.md#check-dense-projections) compares stock and tiled generation. Existing `matmul` runs keep sequential accumulation.

- Runs and replays now use the same prompt bytes for generation and checksums. Custom prompt files need unique IDs and consecutive indices starting at zero. `--against-solo` rejects different token limits.

- Compare saved batches with another run's solo answers using `mbi compare --against-solo`. Time selected MLX-LM operations against stock with `mbi perf --compare --ops solo_qmm,unpad`.

- Run one MLX-LM configuration with `mbi run --ops solo_qmm,unpad`. The solo projection and attention experiments now also cover Qwen2, Qwen3 and full-attention Llama checkpoints.

- Test whether dense Qwen3.5 preserves solo answers with `mbi ablate --ops solo_qmm,unpad`. The report prints in the terminal and replaces the rate column with a count of prompts matching both tokens and scores.

- Use `mbi run --report PATH` to save a Markdown comparison alongside the raw run. Reports protect the input files and show `n/a` when there are no pairs. In report JSON, `summary.pct_identical` is then `null`.

- Run `mbi qsa` without a checkpoint. Compare packed requests and individual rows with native replay, including launch time and peak MLX allocation.
- Check both requests in the Qwen4 model example against native solo logits with all experts and with two selected experts per token.
- Use `mbi ablate` on dense Qwen3.5 in MLX-LM. The GLM-4 MoE Lite operation trace now distinguishes changed expert selections from changes in order or weight.

- Check every query row in the Qwen sparse attention probe. Use `--timing-pairs` to compare direct writes and segmented launches with native scheduling. The strict check now catches changes confined to a neighbor.

- Trace MLX-LM operations in Qwen3, dense Qwen3.5, Gemma 3 text and GLM-4 MoE Lite blocks with `mbi bisect --granularity op`. The M2 Max model-family study reports batch agreement and changes to solo output separately.

- Run `mbi sweep configs/kv.toml --out runs/kv` to check greedy results after prefix reuse. The sweep verifies the number of cached tokens and reports unsupported FP8 KV configurations.

- Compare MLX-LM sampler and full-sequence scores with `python -m examples.rl_parity`. The report includes exact score counts, full-vocabulary KL and synchronized timings.
- Use `mbi rl-check sampler.jsonl trainer.jsonl` to compare the probabilities assigned to the same tokens. Add `--plot ratios.png` to see which way they moved.
- Replay solo decoding shapes in one uncached Qwen2 forward with `python -m examples.teacher_forward`. The M2 Max study checks 6,400 predictions each on 4-bit and 8-bit checkpoints.

- Support expanded speculative verification rows in the fixed paged worker. Compare greedy n-gram and draft-model outputs with plain decoding using `python -m examples.spec_decode`.

- Rebuild published tables from verified measurements with `make reproduce`. The native `mbi bisect` worker now honors the vLLM memory and scheduler limits used by the other commands.

- Publish the Apple M2 Max baseline and per-cell divergence counts. Replay restores sweep bucket lengths and the recorded vLLM memory and scheduler limits.

- Compare a greedy request alone and with staggered arrivals during chunked prefill and decode. The saved worker traces can be checked on a CPU.

- Add a checkpoint-free Qwen sparse attention probe with isolated Metal replay, a fixed split-count control and an independent FP64 reference.

- Measure paired stock and invariant vLLM-Metal generation with `mbi perf --compare`. Each trial excludes worker startup, warmups and teardown.

- Enable fixed projections and one-token paged decode in eligible offline vLLM-Metal workers with `VLLM_BATCH_INVARIANT=1`. Runs and sweeps record the operations confirmed by the workers.

- Use fixed 32-row affine projections in new invariant Metal workers. Replay retains the original 16-row schedule for `vllm_metal.qmm` recordings.

- Compare estimated projection costs with measured MLX-LM decode latency using `mbi bench --compare-invariant --model MODEL`.

- Add `mbi ablate` to compare MLX-LM projection subsets with stock sampling and replay each measurement from its manifest.

- Use `mbi ablate --backend vllm-metal` to isolate fixed projections and paged decode in fresh workers. Replay restores each subset.

- Check model and weight formats before the first invariant vLLM-Metal request. Unsupported configurations require an explicit opt-in.

- Trace the target prompt's last real token at each native paged transformer block with `mbi bisect --backend vllm-metal`.

- Add a one-token paged attention prototype that merges 512-token partitions in a fixed order. Compare it with native decode on the same resident KV cache.

- Add a checkpoint-free attention padding probe and compare each MLX-LM prompt’s logical cache with its solo prefill.

- Measure greedy completions from an HTTP endpoint under client concurrency. Schema 1.4 records the server identity and the token or text evidence available for each comparison.

- Check dense Metal output bits against `sequential_fma32`, a CPU reference that rounds once per fused multiply-add.

- Compare stock Metal matmul with a fixed-order fp16 or bf16 projection through `mbi bench --op matmul --compare-locked`. Add `--repeats` for paired latency measurements.

- Locate the first differing Qwen2 or Llama prefill operation with `mbi bisect --granularity op`. The report records exact output-word agreement and the largest absolute difference at each tap.

- Measure RMSNorm, softmax, RoPE, embedding and vocabulary projection against each probe row run alone.

- Add a stock Metal attention benchmark with per-row bitwise comparisons for causal and sliding masks during prefill and decode.

- `mbi bench --op paged_decode` compares the engine's native paged attention with solo execution and records the selected dispatch for both.

- `mbi bench --op matmul` reports which dense batch shapes match standalone rows bit for bit, alongside their source-predicted MLX dispatch families.

- Add tested source patches for vLLM and vLLM-Metal 0.34.0 that preserve a request's disabled top-p filter in mixed batches.

- Fix false token differences and logprob gaps when comparing multi-batch runs. Reports now reject duplicate prompt, batch and slot measurements. Use `--repeat-control` for repeated trials.

- Publish portable dense reference vectors and a standard-library command to verify their checksums.

- Document the public API and deprecation policy. Base installs can start the CPU CLI and report missing plotting dependencies before writing output.

- `mbi perf` measures warmed batch latency, throughput, and supported first-token and memory observations. Paired stock/invariant runs report slowdown intervals and preserve raw timings.

- MLX-LM runs in invariant mode select greedy tokens from raw fp32 logits and record centered, rowwise fp32 chosen logprobs. Run manifests identify the active sampler for replay.

- `mbi.invariant` can install registered operation replacements for a process or a scoped measurement. Schema 1.3 records the effective mode and the installed operations so replay can verify them and sweeps can resume the right cells.

- Run manifests use `MAJOR.MINOR` schema versioning (`1.1`, backward-compatible with `1.0`), and `mbi replay` re-executes a saved run while verifying prompt checksums and warning on package drift.

- MLX-LM sweeps preserve prompt tokenization across batch sizes, validate shared decode admission, and report when partial KL is unavailable.

- The vLLM measurement harness records effective engine settings and package revisions. It rejects oversized batches and missing chosen-token logprobs, and reports top-logprob shortfalls.

- Repository skeleton, measurement harness, reports, MLX kernels, and the invariant mode are landing on `main`. The 0.1.0 notes are written when that set is tagged.

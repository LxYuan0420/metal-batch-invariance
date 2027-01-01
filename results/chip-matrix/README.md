# Compare two Macs

From the repository root on Apple Silicon, capture seven operators and
compare their output bits with the [M2 Max reference](m2-max.json).
No model weights or server are needed.

```sh
uv run --frozen --extra metal python -m examples.chip_matrix --out runs/chip.json --timings
uv run --frozen python -m examples.chip_matrix --compare results/chip-matrix/m2-max.json runs/chip.json
```

The second command runs on CPU. Pass any two captures in place of the
paths above. The labels A and B give the chip, macOS and MLX version
in file order. The first four verdicts compare the two machines on the same
input, first solo and then at each slot. The last two counts sum changed
words across the three placements against each machine's own solo result.
A difference is a measurement. A missing placement or different input
digest stops the comparison.

Version 2 adds `paged_decode.canonical`, which sets the order of the
query-key additions. When comparing to a v1 file, the last line
identifies the missing measurement. The optional `--timings` flag
prints the cost of the two explicit reduction trees without changing
the JSON. See [the cancellation example and costs](../../docs/explanation/fixed-paged-decode.md#control-the-query-key-sum).

Version 3 adds a 4-bit affine projection. Both calls use the same seeded
packed weights, group size 64 and native single-row reference. The
`q4.solo_qmm` probe uses the production dispatch on the current device.
On the M2 Max, changing the batch altered 358 of 896 FP16 words at each
placement in stock MLX. The solo schedule matched every word. Version 1
and 2 files lack these measurements and are still readable.

## Measured outputs

The [hosted capture](m1-virtual.json) comes from the
[Metal CI job](https://github.com/LxYuan0420/metal-batch-invariance/actions/runs/53100536251/job/164432328456).
It reported `Apple M1 (Virtual)` and `Apple Paravirtual device` with
architecture `air64_v27`. All seven solo digests and all 21 batched
placements matched the M2 Max. Relative to solo, both devices changed
three stock dense words and 358 stock Q4 words per placement. The
controlled paths matched their own solo runs. Both attention paths were stable
across slots, but their solo digests differ from each other. The virtual
device does not establish which GPU ran the work on the host.

| Chip | macOS | MLX | Operator | Words per row | Changed at first / middle / last | Solo vs M2 Max | Batched vs M2 Max |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| Apple M1 (Virtual) | 15.8.3 | 0.32.5 | `dense.stock` | 896 | 3 / 3 / 3 | same | 3/3 |
| Apple M1 (Virtual) | 15.8.3 | 0.32.5 | `dense.locked` | 896 | 0 / 0 / 0 | same | 3/3 |
| Apple M1 (Virtual) | 15.8.3 | 0.32.5 | `dense.split_k` | 896 | 0 / 0 / 0 | same | 3/3 |
| Apple M1 (Virtual) | 15.8.3 | 0.32.5 | `paged_decode.fixed` | 512 | 0 / 0 / 0 | same | 3/3 |
| Apple M1 (Virtual) | 15.8.3 | 0.32.5 | `paged_decode.canonical` | 512 | 0 / 0 / 0 | same | 3/3 |
| Apple M1 (Virtual) | 15.8.3 | 0.32.5 | `q4.stock` | 896 | 358 / 358 / 358 | same | 3/3 |
| Apple M1 (Virtual) | 15.8.3 | 0.32.5 | `q4.solo_qmm` | 896 | 0 / 0 / 0 | same | 3/3 |
| Apple M2 Max | 27.2.1 | 0.32.5 | `dense.stock` | 896 | 3 / 3 / 3 | reference | reference |
| Apple M2 Max | 27.2.1 | 0.32.5 | `dense.locked` | 896 | 0 / 0 / 0 | reference | reference |
| Apple M2 Max | 27.2.1 | 0.32.5 | `dense.split_k` | 896 | 0 / 0 / 0 | reference | reference |
| Apple M2 Max | 27.2.1 | 0.32.5 | `paged_decode.fixed` | 512 | 0 / 0 / 0 | reference | reference |
| Apple M2 Max | 27.2.1 | 0.32.5 | `paged_decode.canonical` | 512 | 0 / 0 / 0 | reference | reference |
| Apple M2 Max | 27.2.1 | 0.32.5 | `q4.stock` | 896 | 358 / 358 / 358 | reference | reference |
| Apple M2 Max | 27.2.1 | 0.32.5 | `q4.solo_qmm` | 896 | 0 / 0 / 0 | reference | reference |

One word is one FP16 output. Each row uses its own operator as the solo
reference. The last column counts batched placements matching the M2 Max
at the same slot. `make check-results` verifies the file checksum and
recomputes the table from the recorded counts and digests.

The dense case multiplies a 32 × 896 activation by a transposed 896 × 896
weight (seed 262). The final input row moves to slots 0, 16 and 31.
The decode case uses four queries, 513 tokens each, four query heads,
two KV heads, head dimension 128 and 16-token pages (seed 182). The
final query moves to slots 0, 2 and 3 with its own page table.

## More hardware needed

Please contribute captures from M1, M3, M4 and M5 Macs. Include
`runs/chip.json` and the repository commit in a PR. Inspect the file
first. It contains the chip, OS, runtime versions, shapes, word counts
and SHA-256 digests. The existing Metal CI job also saves `chip.json`
in its `metal-results` artifact. Identify virtual devices separately.

These probes cover individual operators. Full-model comparisons still
need matching checkpoints, prompts, sampling and engine settings.
[Why the distinction matters](../../docs/explanation/reduction-order.md#compare-two-macs)

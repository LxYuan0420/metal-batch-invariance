---
quadrant: explanation
---

# Fixed-partition paged decode

At 513 tokens, increasing a decode batch from 17 to 18 requests changed
the attention output of every row on the measured M2 Max. The native
planner switched from two partitions to one unsplit launch. The stock
split path rounds each partial output to fp16 before combining it.
[Measured dispatch transition](rca-paged-attention.md)

## Keep each request's reduction order fixed

`mbi.kernels.paged_decode.fixed_paged_decode` takes one query token per
request. The caller supplies populated K and V pages, an int32 block table,
int32 context lengths including the current token, a positive scale and a
host-side upper bound on context length. Queries and both caches share
fp16 or bf16. The head dimension is 64 or 128. Each physical page contains
16 or 32 tokens. Query heads form equal-sized groups per KV head.

The upper bound determines the launch grid and scratch space. The actual
length of each request determines which tokens contribute. A request of
length 513 always reads 512 tokens in the first partition and one in the
second, even alongside a request with 4,096 tokens.

1. One threadgroup processes one request, query head and 512-token
   partition. Eight SIMD groups take interleaved tokens. Each lane owns
   the same channels for every key and value. The kernel reads the block
   table directly and skips inactive tokens.
2. Each SIMD group updates a running maximum, exponential sum and weighted
   value sum. The threadgroup combines these in group order, retaining
   all three quantities in fp32.
3. The second kernel finds the largest partition maximum for this row and
   head. It rescales each partition by `exp(partition_max - row_max)`,
   adds its mass and numerator in ascending partition order, then divides
   and casts once. Empty partitions contribute nothing.

The workspace occupies `4 × rows × query_heads × ceil(max_context_len / 512)
× (head_dim + 2)` bytes. A long neighbor can increase temporary memory
and launch more idle groups. An invalid live page or out-of-range length
produces NaNs on that row so invalid metadata cannot silently select a
different token. Unused table entries can contain sentinels.

## Control the query-key sum

Pass `canonical_tree=True` to `fixed_paged_decode` to specify how the
32 lanes add their partial dot products. They exchange sums at distances
16, 8, 4, 2 and 1. Each lane gets the final score. The default still uses
Metal's `simd_sum`. Both paths use explicit FP32 fused multiply-adds and
safe compiler math.

Order matters even within one request. For the three terms
`[16777216, 1, -16777216]`, adding 1 to the first term rounds it away
in FP32. The explicit tree cancels the large terms first. In a two-key
test at scale 1/8 with values 1 and 0 on an M2 Max, the default returned
0.5 and the explicit tree returned 0.53125 in FP16.

Use the [chip comparison](https://github.com/LxYuan0420/metal-batch-invariance/tree/main/results/chip-matrix)
to compare both attention paths and the [split-K multiply](design-splitk.md)
on the same inputs. Metal still computes exponentials and division.
The explicit tree alone cannot guarantee identical outputs on every chip.

### M2 Max cost

These are median milliseconds over 12 alternating pairs on MLX 0.32.5
with resident inputs and a warm-up per arm. The last column takes the
median of the individual paired ratios.

| Baseline | Candidate | Batch | Baseline ms | Candidate ms | Paired candidate/base |
| --- | --- | ---: | ---: | ---: | ---: |
| `dense.stock` | `dense.split_k` | 32 | 0.2741 | 0.3848 | 1.404× |
| `paged_decode.fixed` | `paged_decode.canonical` | 4 | 0.3906 | 0.3909 | 0.996× |

## Verify the two claims separately

Run the bitwise and numerical checks with the Metal extra. For the native
negative control use the pinned engine environment described in the
[native decode measurement](../SPEC.md#native-paged-attention-decode).

```bash
MBI_REQUIRE_METAL=1 python -m pytest -m metal tests/test_paged_decode_invariant.py
python -m examples.bench_fixed_paged_decode > paged-decode-timings.json
```

The bitwise check compares each row with its own standalone output.
The separate float64 oracle gathers logical tokens and evaluates one
softmax per head. The timing command uses the native 0.34.0 engine and
the prototype on the same resident arrays. It alternates which goes first
in 12 timed pairs after two warmups per arm. Each sample includes dispatch
through GPU completion. The JSON records raw times, paired ratios, device
information and the native binary digest.

## Port to the engine

The following integration points refer to vLLM-Metal 0.34.0.

- In `attention/impls/sdpa.py`, keep the cache returned by
  `reshape_and_cache` as the input to `sdpa_forward`'s attention call.
  This preserves the lazy dependency on the current token's KV write.
- In `metal/paged_attention.cpp`, carry the requested mode from
  `paged_attention_primitive_fn` into `PagedAttentionPrimitive` and include
  it in `is_equivalent`. Select the fixed route in
  `select_paged_attention_route` before the occupancy and GQA decisions.
  Limit the first port to one token per request, dense floating-point KV
  pages, full context, and the supported head geometry. Reject mixed
  prefill, speculative windows, attention sinks, soft caps, sliding
  windows and quantized caches when this route is requested.
- Reuse the native block table and stride bindings in
  `dispatch_paged_attention_per_token`. Where a storage block spans
  several logical pages, address translated pages using the logical page
  size times the token stride. The Python prototype expects a cache
  reshaped into logical pages.
- In `metal/kernels_v2/pagedattention.metal`, add a producer and ordered
  reducer with fp32 partial numerators. Allocate scratch space for the
  maximum partition count once per launch. Pass each request's context
  length to both kernels and keep the normal route available for stock
  comparisons. Cover the 17-to-18 transition and mixed lengths in the
  native dispatch tests before enabling the route in serving.

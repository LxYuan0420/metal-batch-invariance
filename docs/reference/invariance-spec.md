---
quadrant: reference
---

# Kernel row invariance

A kernel passes a placement if one probe row has the same output shape, dtype
and bits when run alone and at the specified slot in a larger batch. Weights,
operator settings and the probe's operands stay fixed. Rows have zero-based
IDs. An operator with several batched operands uses the same row IDs for all of
them. Materialize the output before reading it.

For a placement of size B, remove the probe ID from the ordered input pool.
Take the first B−1 remaining rows and insert the probe at the requested slot.
The default slots are first (0), middle (floor(B/2)) and last (B−1), sorted and
deduplicated. For example, with pool [0, 1, 2, 3], probe 3 at slot 1 of B=2
produces [0, 3]. The probe's input bytes must differ from each filler's bytes.

## Two comparisons

1. **Invariance.** Within one backend, compare the probe output against its
   solo output byte-for-byte in logical element order. Preserve every stored
   bit, including signed zero and NaN payloads. Read bfloat16 as raw 16-bit
   words. A difference in dtype or shape also fails.
2. **Accuracy.** Compare the computed values with the independent numerical
   oracle. For each finite expected value, require absolute error at most
   `atol + rtol * abs(expected)`. Name the tolerances for the operation, dtype
   and input range. Infinite outputs must match sign and position. NaNs fail.
   Report the two verdicts separately. A constant output can pass row
   invariance while failing accuracy.

## Canonical dense vectors, version 1

The files exercise dense projection X[M,K] × W[K,N]. They provide exact
inputs and expected outputs for a portable implementation check.

| File | M | K | N | Group size | Seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dense-3x32x8.json` | 3 | 32 | 8 | 32 | 191 |
| `dense-4x64x16.json` | 4 | 64 | 16 | 64 | 266 |

The group size describes how the shape was selected. The weights are dense.
To reproduce the operands and reference in another language, use these steps.

1. Initialize an unsigned 32-bit state to the seed. For each element, first
   advance it to `(1664525 * state + 1013904223) mod 2^32`. Take the top
   four bits as an unsigned integer and subtract eight.
2. Fill X and then W in row-major order from that single stream. Each
   operand value is its stored integer numerator divided by eight.
3. For each row and column, sum the products of their integer numerators
   along K. Store this exact integer as the output numerator. Its denominator
   is 64. An exact zero represents positive zero. All inputs, products and
   partial sums fit exactly in binary32 and binary64 for these two cases.
4. Visit every probe ID in ascending order. For each probe, visit batch sizes
   1, 2 and M, then each default slot in ascending order. Record the probe,
   physical row IDs and slot. Look up the probe's expected row by its ID.

The top-level JSON keys and their values are defined below.

| Key | Value |
| --- | --- |
| `version`, `seed` | Integer corpus version and initial generator state. |
| `shape` | Object with integer keys `m`, `k`, `n` and `group_size` from the table above. |
| `operand_denominator`, `output_denominator` | Integer divisors of the stored operands and results. |
| `input_numerators`, `weight_numerators`, `output_numerators` | Arrays of integer rows for X[M,K], W[K,N] and Y[M,N], respectively. |
| `batches` | Ordered array of objects. Each has integer `probe` and `slot` fields and an array `rows` of integer row IDs in physical order. |

These dyadic inputs exercise placement, indexing and arithmetic. Their exact
binary32 and binary64 sums give the same answer in every K order. A lower
precision oracle comparison must account for rounding. For example, the exact
answer 257/64 in the second vector falls between two bfloat16 values.
The bitwise solo-versus-batch check still applies to that dtype.

Each JSON file uses ASCII, sorted object keys, decimal integers, compact
separators and one final LF. `SHA256SUMS` lists the lowercase digest of each
complete JSON file, two spaces, the filename and LF, sorted by filename.
The version 1 vectors have fixed bytes. A changed corpus needs a new version.
Use measured dispatch shapes and hardware runs to characterize a production kernel.

## Reproduce the files

The generator uses the Python standard library. From a checkout or base install,
verify both bundled vectors and the checksum listing with this command.

```bash
python -m mbi.spec generate --check
```

Write a copy to an explicit directory and check it there. A check reports the
first missing or changed required file, returns a nonzero exit code and leaves
the directory untouched.

```bash
python -m mbi.spec generate --out runs/invariance-v1
python -m mbi.spec generate --out runs/invariance-v1 --check
```

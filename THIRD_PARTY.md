# Kernel source provenance

The repository [license](LICENSE) covers the project code listed below.
The audit covers the source shipped under `mbi/kernels/`.

| File | Recorded origin | External source or dependency |
| --- | --- | --- |
| `__init__.py` | Package initializer added in `1ec2fda`. Public exports declared in `5948ea7`. | Project packaging code. |
| `metal_ops.py` | Original fixed-order dense projection. One Metal thread accumulates each output in ascending K order. | Uses the MLX custom-kernel API and Metal's fused multiply-add. |
| `paged_decode.py` | Original implementation of online softmax over fixed 512-token KV partitions. | Uses the MLX custom-kernel API and Metal SIMD reductions. |
| `plan.py` | The project's fixed row-tile and KV-chunk schedules in `caa262d`, brought onto main in `1ec2fda`. | Project implementation using Python integer arithmetic. The introducing change cites no external source file. |
| `quantized.py` | Original fixed-row affine projection and dense comparison. | Calls MLX for packed multiplication and dequantization. |
| `reference.py` | The fixed-order CPU matrix product in `caa262d`, brought onto main and vectorized across independent outputs in `3835bdd`. The binary32 oracle uses original integer arithmetic for exact products and nearest-even rounding. | Project implementation using the installed NumPy array API. The introducing changes contain no vendored NumPy source. |

The dispatch sources described in B6 of the project roadmap explain the behavior these references measure. The kernel files above implement CPU schedules, a numerical oracle, a dense projection and paged decode. Their recorded history contains no adapted engine or MLX implementation.

## Adding or porting a kernel

Add an SPDX license identifier and a short provenance comment at the start of each kernel source file. Record its origin in the table. For an adaptation, identify the source project, file and revision, preserve its copyright and license notices, and include the applicable license or notice text with the distribution. For a new implementation based on a published algorithm, name the design reference and describe the implementation as original.

Run `python3 scripts/check_headers.py` to check that every kernel source has both header fields. Read the actual source and notices when reviewing an origin entry.

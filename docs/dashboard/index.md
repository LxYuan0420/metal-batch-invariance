---
quadrant: reference
---

# Performance history

On Apple M2 Max, the 32-row schedule kept every batched answer equal to
its own solo answer. It took 31% longer than stock. Switching from stock
also changed 11 of the 100 solo answers.

## What did stable answers cost?

Each schedule generated 64 tokens per target with Qwen2.5-0.5B-Instruct
4-bit, MLX 0.32.4 and vLLM-Metal 0.34.0. The target occupied slot zero
in a batch of 32. Time is the sum of all 100 batch calls. A ratio of
1.0 means the same total time as stock.

<!-- workers -->

The [acceptance run](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/acceptance/README.md)
used fixed 16-row projections. The
[32-row worker](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/projection-schedules/README.md)
ran its own generations. The timing-only trial is excluded.

## Where did stock answers change?

The baseline measured nine checkpoints across six input lengths,
multiple batch sizes and several slots. Each checkpoint contributed
1,020 comparisons. The same prompt appears in multiple placements.

<!-- baseline -->

Of 101 changed answers, 99 came from Qwen2.5-3B-Instruct and two from
Qwen2.5-0.5B-Instruct. The [baseline sweep](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/baseline-2027-01/README.md)
has a different workload and no recorded measurement date or paired
timings. Its counts cannot establish a change in speed over time.

[Download the measurement summary](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/history/m2-max.json)

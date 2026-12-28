---
quadrant: explanation
---

# Why one more request can change paged attention on Apple Silicon

Give a decoder the same query and the same 513 cached tokens. Run it alone, then alongside 16 other requests. On our M2 Max, the first request produced exactly the same fp16 attention output both times. Add one more request and its output changed. The 17 peers each changed relative to their own solo run, too. Take one token out of every context, making the length 512, and the change disappears. A useful place to look for the cause is the decision the engine makes *before* the GPU starts reading the cache. [Boundary measurements](../../results/paged-decode-transition-m2-max-v0.34.0.json.gz)

## Finding one token in memory

During generation, each attention layer needs keys and values from earlier tokens. Consider two requests that arrive together. One ends after a short answer. The other continues for several thousand tokens. Reserving a contiguous array large enough for each request's possible future can leave much of that space unused. Growing a contiguous array on demand can require copying what it already holds. Paging gives the allocator a different unit of work. It can give a request another fixed-size block and add an entry to a table. The request can retain the same logical token sequence while its physical blocks are scattered across the cache. The Metal kernel takes the block table alongside the key and value arrays.[^address]

Take a deliberately small example. Each logical block holds four tokens. Number token positions from zero within the request. Its block table contains `[4, 1, 3]`. To find token 9, divide 9 by 4. The quotient 2 selects entry 2 in the table, whose value is 3. The remainder 1 selects the second position in physical page 3. Token 4 goes to page 1, offset 0. Neither lookup needs to know which request owns physical page 2. The real kernel also selects the KV head and the components of its vector. Those select locations *within* the page after lookup. This example uses four-token pages to keep the arithmetic visible. The experiment uses 16 and 32.[^address]

![Three logical blocks point to physical pages 4, 1 and 3. Token 9 is at offset 1 in page 3.](figures/paged-kv-address.png)

A physical page can contain more storage than the request has valid tokens. With 16-token pages, a length of 513 needs 33 pages. Only position zero of its last page belongs to the context. The kernel uses the request's effective context length to mask later positions. Moving a trace between requests therefore requires more than copying its query. The table and valid length must still describe the same logical keys and values. Otherwise a changed answer could be a different input presented to a perfectly repeatable operator.[^address]

## Reading the cache for one decode step

In the experiment each live request contributes one new query. Consider one query head. It scores its query against the keys at visible positions and uses those scores to weight the corresponding values. A strong score gives that token more influence on the resulting vector. The measured configuration has 14 query heads, two KV heads and 64 components per head. Seven query heads share one KV head in this arrangement. The engine also has a specialized grouped-query decoder for an enumerated set of geometries. This particular shape goes through the per-token decoder. That distinction matters when predicting which kernel a different model will reach.[^heads]

The implementation can build the answer without saving a complete probability vector for every head. While walking the blocks it maintains a maximum score, a sum of scaled exponential weights and a weighted sum of values. When a larger score changes the maximum, it rescales accumulated quantities to the new reference. This limits the magnitude of the exponentials and allows separately computed contributions to be combined. The shader expresses the scores in base-two units and uses base-two exponentials. After processing its assigned blocks it merges the lane-group contributions, normalizes the output and casts to the destination scalar type.[^arithmetic]

A **cache block** answers a storage question. A **decode partition** answers a work-assignment question. In the measured release a split uses up to 512 consecutive logical tokens per partition. At a length of 513, the first partition can visit 32 physical pages of 16 tokens or 16 pages of 32 tokens. The second partition has one valid token in both cases. Shuffling physical page numbers leaves this division of logical work intact. The one-token tail still contributes to the answer and still needs its correct softmax weight.[^address][^dispatch]

## When two launches are worth considering

One GPU threadgroup is a group of threads that can cooperate on part of a computation. In the unsplit per-token route, the engine launches a grid over heads and query positions. Fourteen heads and a single query offer only 14 of those work groups. A long context gives each group more tokens to visit, but supplies no extra query heads. Splitting the context gives groups additional, independent ranges of tokens to process. That helps explain why a scheduler might accept the cost of temporary storage and another launch for a long, lightly batched request.[^dispatch][^launch]

The release makes this choice with a concrete heuristic. The number of available partitions is the longest sequence length divided by 512, rounded up. Splitting requires at least two. For the pure decode path studied here, the number of query heads times the total number of query tokens must also be strictly less than eight times the detected GPU core count. This count estimates how much independent work the unsplit launch exposes. It is a scheduling input. The experiment did not measure what fraction of the GPU's resources was occupied.[^dispatch]

There are 30 GPU cores on the test device, giving a threshold of 240. At a length of 512 the first condition rules out a split for every batch. At a length of 513 the solo request qualifies, as does a batch of 17 because 14 × 17 gives 238. For 18 requests the product is 252, so the batch runs unsplit. The historical source revision in the project roadmap and the release used in the experiment both contain that strict comparison. A different core count or head geometry can move the boundary. Near the boundary, checking the dispatch recorded by the engine is more informative than inferring it from a small numerical difference.[^dispatch][^historical]

## What the second launch combines

Suppose all 513 positions have the same score. For one output component, let the first 512 values be one and the last value zero. Ideal attention returns 512/513. A plain average of the two partition answers would give one half. The first partition accounts for 512 times as much softmax weight as the second, even though both produced one partial output. This simple case explains why the split kernel must preserve information about the scores as well as the local answers.[^merge]

More generally, each partition has a local maximum and a sum of exponential weights measured relative to that maximum. To combine two partitions, find the larger maximum and rescale both weight sums to that common reference. Each partition's share of the combined sum determines how much its normalized output contributes. In exact arithmetic this recovers the single global weighted average. The implementation uses fp32 for the stored maxima and weight sums, and a small denominator epsilon in normalization. The split producer applies that epsilon to each partition's denominator, and the reducer applies it to the combined denominator. The unsplit route normalizes once. The producer stores the partial output vectors in the query dtype, fp16 for this experiment. A second launch reads those partials and produces the final output.[^launch][^arithmetic][^merge]

That intermediate fp16 boundary changes what the second launch can recover. Two fp32 contributions that round to the same fp16 value become indistinguishable to the reducer. Even without this cast, summing the same values in a different order can change floating-point rounding. The unsplit call completes its own reduction before writing the final vector. The switch changes the grouping, intermediate storage and normalization. The comparison establishes where the results diverge. Separating the contribution of each mechanism, or determining which route is closer to a higher-precision answer, would require another experiment.[^arithmetic][^merge]

## What the comparison held fixed

The benchmark built a seeded fp16 query, key and value set and shuffled the physical pages assigned to each logical request. It prepared those arrays once per length and block size. Before each batch comparison it had already run *each individual row* alone against the same prepared cache. A batch contains different queries. Its second row must be compared with the second query's solo answer. The adapter evaluated the native output before reading the recorded dispatch. The comparison viewed fp16 words as unsigned 16-bit integers. A row counted as changed if any head and component differed.[^probe]

![Two panels for 16- and 32-token blocks. At 512 tokens every row matches. At 513 tokens all rows change from batch size 18 onward.](figures/paged-decode-boundary.png)

The chart shows every batch size from one through 32 for both cache block sizes. The dashed line marks the change of kernel family recorded for the 513-token batch. At 512 tokens every row matched. At 513 tokens every row matched through batch size 17, then every row differed for batch sizes 18 through 32. Across the 128 measured conditions, 750 of 2,112 row comparisons changed. These are repeated comparisons of fixed inputs across batch sizes. They describe the kernel output in this experiment and give no estimate of the fraction of user prompts that will produce a different next token. To answer that question we would need to run the rest of the model, through the vocabulary projection and token selection. [Per-row results](../../results/paged-decode-transition-m2-max-v0.34.0.json.gz)

## What to preserve when changing the scheduler

For a request whose output must be independent of its peers, partition boundaries, merge order and intermediate types all belong to the numerical contract. One plausible policy would choose the route from the request's own length and keep it when new peers arrive. A mixed batch would then need to schedule the selected routes while preserving each request's reductions. Always splitting eligible requests would simplify that decision but would retain temporary buffers and a second launch even for busy batches. Always using the unsplit route gives up the additional groups available for long solo contexts. The stock measurements identify a case to test for each design. Throughput, short-context latency and temporary memory still have to be measured on any proposed replacement.[^launch]

For a first reproduction, inspect the four cases at lengths 512 and 513 and batches 17 and 18. Each row of the small probe prints the solo partition count, the batched partition count and how many outputs changed. Comparing the two lengths tests the partition boundary. Comparing the two batch sizes tests the parallel-work threshold. The accompanying study includes the runnable command and the exact output from the M2 Max. The larger archive records the native binary checksum, device, package versions, seed and row indices. [Four-case reproduction](../explanation/rca-paged-attention.md#reproduce-the-change) · [Measured grid](../../results/paged-decode-transition-m2-max-v0.34.0.json.gz)

## Source notes

The engine paths below are relative to `vllm_metal/metal/` at release 0.34.0, commit `d1447c4a539b86166ae85293d269fbdfada47753`, except where a different revision is named.

[^address]: `kernels_v2/pagedattention.metal:801–813,956–980,1012–1013,1027–1038,1053–1059,1112–1125` select the logical block range, map it through the request's table, apply the length mask, and address K and V.
[^heads]: `kernels_v2/pagedattention.metal:856–862` maps query to KV head. `ops_internal.h:48–56` and `paged_attention.cpp:835–868` define the specialized decoder's admission. The measured shape is in the linked grid.
[^arithmetic]: `kernels_v2/pagedattention.metal:1017–1039,1053–1092,1118–1126,1178–1208,1231–1242,1284–1294` covers the score units, accumulators, local merge, statistics and normalized output.
[^dispatch]: `constants.py:4`, `paged_attention.cpp:805–828`, and `paged_attention_kernels.h:314–330` give the partition width, maximum partition count and work threshold.
[^historical]: At roadmap B6 revision `576f9b226ea9aa8f0fe51887b5a08c503f0fc6be`, see `paged_attention.cpp:836–839` and `paged_attention_kernels.h:329–345`.
[^launch]: `paged_attention.cpp:1086–1104,1106–1141` dispatches the single-pass kernel or allocates the partials and dispatches the split producer and reducer.
[^merge]: `kernels_v2/pagedattention.metal:1952–2011,2065–2076` computes the global maximum and rescaled weights and combines the stored partials.
[^probe]: In this repository at commit `126078e2b46796f07f443a2097e8b9afe54934cf`, see `mbi/microbench/paged_decode.py:74–96,106–133` and `mbi/microbench/paged_native.py:84–92,123–167`.

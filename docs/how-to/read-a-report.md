# How to read a report

`mbi report` compares every batch larger than 1 to that prompt's batch-1
generation. `mbi compare A B` pairs two files. Use compare when the second
file was produced with `VLLM_BATCH_INVARIANT=1`.

Identical means the token ids match, including length. The first divergence
is the earliest index that differs, or the shorter length when one sequence
is a prefix of the other. The max abs logprob is over the chosen token on
the common prefix, so a prompt can still be identical while the logprobs
have already moved. Partial KL uses only the top-k ids the backend returned,
renormalized, with missing ids at a floor of -80. It is not the full
vocabulary KL.

Latency is the wall time of the `generate` call that contained the prompt.
The slowdown is mean candidate latency divided by mean reference latency.
Token ids from the fake backend do not depend on that clock.

The three plots are the histogram of first-divergence indexes, the percent
of identical sequences by candidate batch size, and the mean latency by
candidate batch size.

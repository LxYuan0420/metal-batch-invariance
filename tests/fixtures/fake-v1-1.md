# Batch invariance report

- Backend: `fake`
- Model: `toy-fake`
- Prompts SHA-256: `57481f728a7c32429d9a811d17d1bebfffe7ecc4f87159a3735c82e32980be27`
- Machine: `x86_64`

- Pairs: 10 counted pairs across 2 unique prompts (prompts repeat across cells)
- Identical: 0/10 (95% CI 0.0-27.8) (pooled over 10 counted pairs; 2 unique prompts repeat across cells — see per-cell CIs)
- Median first divergence: 1
- Max abs logprob: 0.5
- Mean partial KL: 19.7828
- Tokens/s reference: 4000
- Tokens/s candidate: 4000
- Slowdown: 1
- Warning: small sample (n < 100) in 5/5 physical cells; confidence intervals are wide
- Warning: pooled rate spans 10 counted pairs over 2 repeated prompts; use per-cell intervals for inference

## Cells

| Reference batch | Candidate batch | Slot | Identical | Prompts | Note |
| --- | --- | --- | --- | --- | --- |
| 1 | 2 | 0 | 0/2 (95% CI 0.0-65.8) | 2 | small sample (n < 100) |
| 1 | 2 | 1 | 0/2 (95% CI 0.0-65.8) | 2 | small sample (n < 100) |
| 1 | 4 | 0 | 0/2 (95% CI 0.0-65.8) | 2 | small sample (n < 100) |
| 1 | 4 | 2 | 0/2 (95% CI 0.0-65.8) | 2 | small sample (n < 100) |
| 1 | 4 | 3 | 0/2 (95% CI 0.0-65.8) | 2 | small sample (n < 100) |

## Divergence histogram

| Index | Count |
| --- | --- |
| 1 | 10 |

## Pairs

| Prompt | Slot | Batch | Identical | First divergence | Max abs logprob |
| --- | --- | --- | --- | --- | --- |
| p000 | 0 | 2 | no | 1 | 0.5 |
| p000 | 1 | 2 | no | 1 | 0.5 |
| p001 | 0 | 2 | no | 1 | 0.5 |
| p001 | 1 | 2 | no | 1 | 0.5 |
| p000 | 0 | 4 | no | 1 | 0.5 |
| p000 | 2 | 4 | no | 1 | 0.5 |
| p000 | 3 | 4 | no | 1 | 0.5 |
| p001 | 0 | 4 | no | 1 | 0.5 |
| p001 | 2 | 4 | no | 1 | 0.5 |
| p001 | 3 | 4 | no | 1 | 0.5 |

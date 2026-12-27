# Row operator invariance

Measured on Apple M2 Max with MLX 0.32.4 and MLX Metal 0.32.4.
Tested row counts were 1, 2, 3, 4, 8, 16, 31, 32, 33, 64, 128, 1024, 4096.

Each selected row is compared with its own M=1 output. Slots are first, middle and last.
An equal series covers only the listed shapes, dtypes and runtime.

| Operator | Hidden width | Dtype | Output width | First tested M with different bits | Unequal / compared words | Verdict |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| rms_norm | 896 | float16 | 896 | none | 0/32256 | No kernel needed for tested slots |
| softmax | 896 | float16 | 896 | none | 0/32256 | No kernel needed for tested slots |
| rope | 896 | float16 | 896 | none | 0/32256 | No kernel needed for tested slots |
| embedding | 896 | float16 | 896 | none | 0/32256 | No kernel needed for tested slots |
| lm_head | 896 | float16 | 32000 | 2 | 2521/1152000 | Different bits |
| rms_norm | 896 | bfloat16 | 896 | none | 0/32256 | No kernel needed for tested slots |
| softmax | 896 | bfloat16 | 896 | none | 0/32256 | No kernel needed for tested slots |
| rope | 896 | bfloat16 | 896 | none | 0/32256 | No kernel needed for tested slots |
| embedding | 896 | bfloat16 | 896 | none | 0/32256 | No kernel needed for tested slots |
| lm_head | 896 | bfloat16 | 32000 | 2 | 140/1152000 | Different bits |
| rms_norm | 2048 | float16 | 2048 | none | 0/73728 | No kernel needed for tested slots |
| softmax | 2048 | float16 | 2048 | none | 0/73728 | No kernel needed for tested slots |
| rope | 2048 | float16 | 2048 | none | 0/73728 | No kernel needed for tested slots |
| embedding | 2048 | float16 | 2048 | none | 0/73728 | No kernel needed for tested slots |
| lm_head | 2048 | float16 | 32000 | 2 | 3701/1152000 | Different bits |
| rms_norm | 2048 | bfloat16 | 2048 | none | 0/73728 | No kernel needed for tested slots |
| softmax | 2048 | bfloat16 | 2048 | none | 0/73728 | No kernel needed for tested slots |
| rope | 2048 | bfloat16 | 2048 | none | 0/73728 | No kernel needed for tested slots |
| embedding | 2048 | bfloat16 | 2048 | none | 0/73728 | No kernel needed for tested slots |
| lm_head | 2048 | bfloat16 | 32000 | 2 | 145/1152000 | Different bits |
| rms_norm | 4096 | float16 | 4096 | none | 0/147456 | No kernel needed for tested slots |
| softmax | 4096 | float16 | 4096 | none | 0/147456 | No kernel needed for tested slots |
| rope | 4096 | float16 | 4096 | none | 0/147456 | No kernel needed for tested slots |
| embedding | 4096 | float16 | 4096 | none | 0/147456 | No kernel needed for tested slots |
| lm_head | 4096 | float16 | 32000 | 2 | 5552/1152000 | Different bits |
| rms_norm | 4096 | bfloat16 | 4096 | none | 0/147456 | No kernel needed for tested slots |
| softmax | 4096 | bfloat16 | 4096 | none | 0/147456 | No kernel needed for tested slots |
| rope | 4096 | bfloat16 | 4096 | none | 0/147456 | No kernel needed for tested slots |
| embedding | 4096 | bfloat16 | 4096 | none | 0/147456 | No kernel needed for tested slots |
| lm_head | 4096 | bfloat16 | 32000 | 2 | 214/1152000 | Different bits |
| rms_norm | 8192 | float16 | 8192 | none | 0/294912 | No kernel needed for tested slots |
| softmax | 8192 | float16 | 8192 | none | 0/294912 | No kernel needed for tested slots |
| rope | 8192 | float16 | 8192 | none | 0/294912 | No kernel needed for tested slots |
| embedding | 8192 | float16 | 8192 | none | 0/294912 | No kernel needed for tested slots |
| lm_head | 8192 | float16 | 32000 | 2 | 7386/1152000 | Different bits |
| rms_norm | 8192 | bfloat16 | 8192 | none | 0/294912 | No kernel needed for tested slots |
| softmax | 8192 | bfloat16 | 8192 | none | 0/294912 | No kernel needed for tested slots |
| rope | 8192 | bfloat16 | 8192 | none | 0/294912 | No kernel needed for tested slots |
| embedding | 8192 | bfloat16 | 8192 | none | 0/294912 | No kernel needed for tested slots |
| lm_head | 8192 | bfloat16 | 32000 | 2 | 449/1152000 | Different bits |

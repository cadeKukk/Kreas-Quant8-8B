# Kreas

Configuration files for Kreas, an 8.19-billion-parameter language model in MLX format: the Qwen3-8B architecture with weights quantized to 8 bits (group size 64). The weights are 8.7 GB, too big for GitHub, so this repository holds the configuration, the tokenizer settings and the index of the weight files. A clone alone cannot generate text.

![Terminal capture: mlx_lm.generate answers "Why is the sky blue?" with a think block and a two-sentence answer, at 55 tokens per second and 8.8 GB peak memory](docs/demo-run.png)

*One run on a MacBook Pro (Apple M4 Max, 64 GB) with the weights in place, Nov 14 2026, mlx-lm 0.32.2. The full text is in [sample-run.txt](docs/sample-run.txt).*

## A recorded run

With the two weight shards and `tokenizer.json` in the same folder as these files:

```sh
pip install mlx-lm
mlx_lm.generate --model . --prompt "Why is the sky blue? Answer in two sentences." --max-tokens 600 --seed 0
```

Four runs of this command gave the same text each time:

| Measure | Result |
| --- | --- |
| Generation speed | 54.8 to 55.6 tokens per second |
| Peak memory | 8.77 GB |
| Output | 231 tokens: a `<think>` block, then the answer |

This is one short prompt on one machine. It shows the files load and generate; it is not a benchmark of answer quality.

The model writes its reasoning between `<think>` and `</think>` before the answer. [What the model reads](#what-the-model-reads) shows the prompt it is given.

## Inspect the configuration

```sh
python3 docs/inspect_config.py
```

This reads the committed `config.json` and needs only Python's standard library. Its saved output is in [config-output.txt](docs/config-output.txt).

```text
Architecture: Qwen3ForCausalLM
Layers: 36
Hidden size: 4096
Attention heads: 32
Key/value heads: 8
Position limit: 131072
Quantization: 8 bits
Group size: 64
Weights: not included in this repository
```

## Inspect the weights

```sh
python3 docs/inspect_weights.py /path/to/folder/with/the/shards
```

This reads the JSON header at the start of each `.safetensors` shard, so it also needs only the standard library and never loads the weights into memory. Run without a folder, it summarises the committed `model.safetensors.index.json` instead. Output for the original shards ([weights-output.txt](docs/weights-output.txt)):

```text
model-00001-of-00002.safetensors: 573 tensors, 5.32 GB, format mlx
model-00002-of-00002.safetensors: 334 tensors, 3.38 GB, format mlx
Tensors: 907 (653 BF16, 254 U32)
Quantized layers: 254 at 8 bits
Model parameters: 8,190,735,360 (8.19 billion)
```

The 254 quantized layers are the seven projection matrices in each of the 36 blocks, plus the token embedding and the output head. Each stores its weights as packed 32-bit words with one scale and one bias per group of 64 values. The normalization weights stay in `bfloat16`.

## What the model reads

The chat template in `tokenizer_config.json` turns a list of messages into one string. This prints that string for a short conversation. Run it from the repository folder; it needs `pip install jinja2` but no weights:

```python
import json
from jinja2 import Template

cfg = json.load(open("tokenizer_config.json"))
messages = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "<think>\nA greeting.\n</think>\nHello!"},
    {"role": "user", "content": "Why is the sky blue?"},
]
print(Template(cfg["chat_template"]).render(
    messages=messages, bos_token=cfg["bos_token"], add_generation_prompt=True))
```

```text
<｜begin▁of▁sentence｜>Be brief.<｜User｜>Hi<｜Assistant｜>
Hello!<｜end▁of▁sentence｜><｜User｜>Why is the sky blue?<｜Assistant｜>
```

- The system message goes straight after the start token with no marker of its own. Several system messages are joined by a blank line and moved to the front, wherever they were in the list.
- Every user turn ends with `<｜Assistant｜>`, so a prompt that ends on a user turn is the same with `add_generation_prompt` on or off.
- Everything up to `</think>` is cut from earlier assistant turns. The line break after it stays, which is why `Hello!` starts on a new line.

The markers are single tokens in the vocabulary:

| Token | ID |
| --- | --- |
| `<｜begin▁of▁sentence｜>` | 151643 |
| `<｜end▁of▁sentence｜>` (also the padding token) | 151645 |
| `<think>`, `</think>` | 151667, 151668 |
| `<｜User｜>`, `<｜Assistant｜>` | 151669, 151670 |

The question in the recorded run comes to 14 tokens this way: the start token, `<｜User｜>`, 11 for the text and `<｜Assistant｜>`. That matches the prompt count in [sample-run.txt](docs/sample-run.txt).

### Tool calls

The template can write past tool calls and their results into the prompt, with three limits:

- It never reads a `tools` list, so tool definitions passed to it are left out. Describe the tools in the system message instead.
- Its tool markers, such as `<｜tool▁calls▁begin｜>`, are not in the vocabulary. The tokenizer splits each one into 8 or 11 ordinary tokens.
- An assistant message that only calls a tool needs `"content": ""`. With `None`, the template stops with a `TypeError`.

Tool use has not been tried with the model itself.

## Inside the model

How text passes through the layers named in the weight files. The order comes from the Qwen3 model code in mlx-lm 0.32.2 (`mlx_lm/models/qwen3.py`); the sizes come from `config.json` and the shard headers.

```mermaid
flowchart TD
    T["Token IDs"] --> E["embed_tokens: 151,936 × 4,096"]
    E --> N1
    subgraph B["Decoder block, repeated 36 times"]
        N1["input_layernorm (RMSNorm)"] --> QKV["q_proj 4,096 → 4,096 (32 heads × 128)<br/>k_proj, v_proj 4,096 → 1,024 (8 heads × 128)"]
        QKV --> QK["q_norm, k_norm (RMSNorm on each head)<br/>then RoPE (YaRN, factor 4)"]
        QK --> ATT["Attention: each key/value head<br/>is shared by 4 query heads"]
        ATT --> O["o_proj 4,096 → 4,096"]
        O --> R1["h = block input + attention output"]
        R1 --> N2["post_attention_layernorm (RMSNorm)"]
        N2 --> MLP["gate_proj, up_proj 4,096 → 12,288<br/>SiLU(gate) × up"]
        MLP --> D["down_proj 12,288 → 4,096"]
        D --> R2["block output = h + MLP output"]
    end
    R2 --> N["norm (RMSNorm)"]
    N --> H["lm_head 4,096 → 151,936"]
    H --> S["A score for every token in the vocabulary"]
```

The output head has its own weights (`tie_word_embeddings` is false), so the embedding and the head are stored separately.

### How a quantized layer is stored

Each 32-bit word holds four 8-bit values, so a packed weight is a quarter as wide as the layer's input. There is one scale and one bias for every 64 inputs. Shapes as the shard headers list them (rows are outputs, columns are inputs):

| Layer | Full shape | Packed weight (U32) | Scales and biases (BF16, each) |
| --- | --- | --- | --- |
| `q_proj`, `o_proj` | 4,096 × 4,096 | 4,096 × 1,024 | 4,096 × 64 |
| `k_proj`, `v_proj` | 1,024 × 4,096 | 1,024 × 1,024 | 1,024 × 64 |
| `gate_proj`, `up_proj` | 12,288 × 4,096 | 12,288 × 1,024 | 12,288 × 64 |
| `down_proj` | 4,096 × 12,288 | 4,096 × 3,072 | 4,096 × 192 |
| `embed_tokens`, `lm_head` | 151,936 × 4,096 | 151,936 × 1,024 | 151,936 × 64 |

The parameter count adds up from these shapes: 36 blocks × 192,937,984 in the projections, plus 1,244,659,712 in the embedding and head, plus 308,224 in the normalization weights (two of 4,096 and two of 128 per block, and the final 4,096), gives 8,190,735,360.

## What the files specify

| Setting | Value |
| --- | --- |
| Model type | `qwen3` |
| Intermediate size | 12,288 |
| Vocabulary size | 151,936 |
| Activation | `silu` |
| Declared tensor dtype | `bfloat16` |
| RoPE scaling | YaRN, factor 4, original limit 32,768 |
| Tied embeddings | No |

`rope_scaling` also sets `attn_factor` to 0.8782, which mlx-lm 0.32.2 never reads. Its YaRN code multiplies the queries and keys by 0.1 × ln(4) + 1 = 1.1386, and 0.8782 is the reciprocal of that number. A runtime that does read the key may therefore scale attention differently.

The position limit is a configuration value. This repository has no benchmark results validating output quality at that length.

## Files

| File | What it is |
| --- | --- |
| `config.json` | Architecture and quantization settings |
| `tokenizer_config.json` | Special tokens and the chat template |
| `special_tokens_map.json` | Beginning, end and padding tokens |
| `model.safetensors.index.json` | Which shard holds each of the 907 tensors |
| `docs/` | The two inspection scripts, their saved output and the recorded run |

Not included (listed in `.gitignore`): `model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors` and `tokenizer.json`.

## Load the model

Obtain the matching weight shards and `tokenizer.json` separately, then place them alongside the configuration files. The recorded run above used mlx-lm; other runtimes need to support MLX-format quantized weights. Check the original model's license before distributing the weights.

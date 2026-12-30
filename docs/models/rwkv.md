# RWKV-7 Architecture, Decoding Contract & Reference

`irwkv` serves RWKV-7 checkpoints natively via `RwkvForCausalLM`, backed exclusively by the fused CUDA/TileLang operators and recurrent-state provider in [FlashRWKV2](https://github.com/rwkv-rs/FlashRWKV2). There is no CUDA, Triton, or PyTorch operator fallback inside `irwkv`.

For step-by-step tutorials and operational recipes, see:

- [Quickstart & Usage Recipes](../usage/quickstart.md) — installation, offline `LLM`, OpenAI APIs, reasoning, structured outputs, and benchmarks.
- [Serving, State & Multi-GPU Guide](../usage/serving.md) — FP32 vs FP16 state, CUDA Graph capture, tuning caches, prefix caching & continuation, PP2/DP, and the Rust frontend.
- [LoRA, NoRA & Online RL Sync](../usage/rl_and_lora.md) — unmerged FP32 adapters, versioned runtime LoRA serving, and online weight updates.

---

## Model Artifact & Operator Contract

Checkpoints must use the canonical `model_type="rwkv"` configuration, safetensors weight names, tokenizer, and chat template produced by [`transformers-rwkv`](https://github.com/rwkv-rs/transformers-rwkv).

### Startup Config Validation (`RwkvForCausalLM`)

| Config Field | Required Value |
| --- | --- |
| `model_type` | `"rwkv"` |
| `architecture_version` | `"rwkv7"` |
| `head_size` | `64` |
| `hidden_size` | Divisible by `head_size` (`64`) |
| `num_attention_heads` | `hidden_size // head_size` |
| `intermediate_size` | `4 * hidden_size` |
| `tie_word_embeddings` | `false` (untied embedding and LM head) |
| `head_dtype` | `None` or `"float32"` (enforced as `"float32"`) |

### FlashRWKV2 Dependency Contract

`requirements/rwkv.txt` pins Git revisions for `FlashRWKV2` (version `0.2.0a12`), `transformers-rwkv` and `tokenizers-rwkv`. At model load time, `RwkvForCausalLM` verifies the exact FlashRWKV2 version and public API surface:

- **State & metadata**: `prepare_tmix_wkv7_recurrent_fp32io16_state_from_tensor`, `prepare_tmix_wkv7_recurrent_fp16_state_from_tensor`, `prepare_tmix_wkv7_recurrent_metadata`
- **Fused layer islands**: `infer_embedding_ln0_forward_varlen`, `infer_tmix_postnorm_tokenshift_forward_varlen`, `infer_tmix_wkv_prepare_forward_varlen`, `infer_tmix_wkv7_recurrent_fp32io16_forward_varlen`, `infer_tmix_wkv7_recurrent_fp16_forward_varlen`, `infer_tmix_readout_forward_varlen`, `infer_cmix_forward_varlen`, `infer_post_norm_output_forward_varlen`, `infer_head_linear_all_forward_varlen`
- RWKV-7S BF16 shared experts use `pretrain_cmix_shared_experts_bf16` on the shifted rows for both prefill and decode.
- **Rapid-Sampling**: `setup_sampling_states`, `infer_sampling_forward_varlen`

---

## Serve a model

RWKV serving defaults to BF16 weights, token activations, and shift states, **FP16 WKV state**, and FP32 internal arithmetic and LM-head logits. Chunked prefill is required.

| Tensor / Stage | Precision | Notes |
| --- | --- | --- |
| Weights, token activations, TMix/CMix shift state | **BF16** | Required (`--dtype bfloat16`, `mamba_cache_dtype="bfloat16"`) |
| Internal recurrence math & LM head logits | **FP32** | Always FP32 regardless of WKV state dtype |
| WKV recurrent state (`--mamba-ssm-cache-dtype float16`, default) | **FP16** | Rounds WKV state to FP16 after every token across prefill and decode; budgets provider `private_bytes_per_slot` (DeltaLog) for `head_size=64` with 40 or 64 heads |
| WKV recurrent state (`--mamba-ssm-cache-dtype float32`) | **FP32** | Matches the FP32 training recurrence precision; use for RL rollouts, evaluation, and sampling-parameter search (`mamba_ssm_cache_dtype="float32"` in `LLM`) |

See [Serving, State & Multi-GPU Guide](../usage/serving.md#2-choosing-recurrent-state-precision-float16-vs-float32) for full serving commands, DeltaLog materialization (`RwkvStateLayer.materialize_state_slots`), bounded state transfers, and prefix-caching details.

---

## RWKV-7S and EAGLE-3

RWKV-7S uses squared-ReLU routed and shared experts, DeepEmbed, and GPU ROSA.
Its recurrent state supports chunked prefill and `align` prefix caching.

Use an `Eagle3Rwkv7sForCausalLM` draft checkpoint trained against the target.

```python
from irwkv import LLM

llm = LLM(
    model="/path/to/rwkv7s",
    speculative_config={
        "method": "eagle3",
        "model": "/path/to/rwkv7s-eagle3",
        "num_speculative_tokens": 3,
    },
)
```

Speculative decoding uses the standard sampler and rejection sampling with
RWKV's decayed penalties. Set `draft_sample_method="probabilistic"` to sample
proposals from the draft distribution. Asynchronous scheduling and FULL CUDA
Graphs remain enabled with the default CUDA configuration.

### Quantizing only routed experts

For native RWKV-7S routed LoRA use `--quantization nvfp4_mixed` and set
`native_nvfp4_lora=True` and `expert_lora_rank` to the adapter rank in the HF
config. Keep `expert_weight_only=False`. Both projections in each interior
layer use FlashInfer per-token NVFP4 for the frozen base. The down projection
reuses the packed weight tile for the change in squared ReLU activation.
The up epilogue scales the change by a power of two per routed row and
splits it into two FP16 components. The down kernel accumulates both
components in FP32. The LoRA factors and rank projection stay in FP32.
The edge layers use W8A16. Expert outputs and the residual stream retain FP32
through loop gates and pipeline transfers. TimeMix and shared projections
consume BF16 normalized activations. The adapter factors follow the layout below.

For weight-only RWKV-7S rollouts, pass `hf_overrides={"expert_weight_only": True}` to
`LLM` or use `--hf-overrides '{"expert_weight_only":true}'` on the CLI.
With `--quantization fp8`, all routed experts use FlashInfer W8A16.
With `--quantization nvfp4_mixed`, interior layers use W4A16 and the configured
edge layers use W8A16. Both use FlashInfer cuTile with BF16 inputs, FP32
accumulation and BF16 outputs for each expert projection. TimeMix projections
and shared experts stay in BF16. Loading and online updates accept BF16 dense
weights alongside either BF16 expert weights or packed expert weights with
their scales.

With `expert_weight_only=True`, set `expert_lora_rank` above zero to enable
routed expert LoRA. The default rank is zero and `expert_lora_scale` defaults
to 1.0. Each `model.layers.{i}.mlp.experts.{up,down}_proj` takes BF16 factors
with suffixes `_lora_a` and `_lora_b` of shapes `[experts, rank, in_features]`
and `[experts, out_features, rank]`. For NVFP4, FlashRWKV2's
`infer_cmix_routed_lora_nvfp4` fuses the packed projection and LoRA update.
FP8 and BF16 use `infer_cmix_routed_lora_bf16` to add each scaled update
to the FP32 cuTile projection. ReLU² uses the FP32 sum. Two BF16 parts
carry its high and low bits through the frozen down projection, while the
adapter consumes the high part. The token owner combines the FP32 expert
outputs in router order. ChannelMix rounds once after adding the residual.

Independent expert factors require an irwkv version with routed LoRA support.
For standard Transformers inference, use the merged export. With a positive
`expert_lora_rank` and no checkpoint `quantization_config`, irwkv defaults to
the HF `low_precision_mode` (`bf16`, `fp8`, or `nvfp4_mixed`). The default
remains `nvfp4_mixed` when the field is absent. An explicit `--quantization`
overrides this preference for weight-only models. Native NVFP4 LoRA requires `nvfp4_mixed`.

A base checkpoint may omit all expert factors, which start at zero. Send all
factors together in one update, possibly across multiple packets. After the
initial full NCCL sync, omit frozen expert weights and scales while they remain
resident. Use a full sync for IPC and after level-2 sleep.

Both formats require FlashInfer cuTile. On SM12x, W4A16 needs `tileiras` 13.3
or later to unpack NVFP4 weights. If cuTile is unavailable, this mode raises
an error. Omitting the override preserves the default backends and fallbacks.

On GB10 with the CUDA 13.0 PyTorch build, the following installs the cuTile
compiler in the project environment while keeping the existing CUDA runtime.

```bash
uv pip install nvidia-cuda-tileiras==13.4.92 nvidia-cuda-nvcc==13.4.92 \
    nvidia-nvvm==13.4.92 nvidia-cuda-crt==13.4.92
```

### Returning routed experts

Start the Python server with `--enable-scale-out --enable-return-routed-experts`
or pass `enable_return_routed_experts=True` to `LLM`. Each final
`CompletionOutput.routed_experts` contains a NumPy array of the expert IDs
passed to the routed MoE, in token, layer and router top-k order.
For a prompt of length P, a completion of length G and a prompt offset S,
the shape is `[P - S + G - 1, num_hidden_layers, num_experts_per_tok]`.
The final sampled token has no forward pass. Set S to the number of prompt
positions already recorded in a previous turn. It defaults to zero.

For example, POST this JSON to `/inference/v1/generate` to skip two prompt rows.

```json
{"token_ids":[3,11,3,17],"sampling_params":{"max_tokens":8,"routed_experts_prompt_start":2}}
```

The final choice carries `routed_experts` with `data` (base64-encoded C-order
bytes), `shape` and `dtype` (`uint8` through ID 255, otherwise `int16`).
With output streaming the field appears on the final chunk for each choice.
Capture supports asynchronous scheduling and CUDA Graphs. It requires PP=1,
complete input prompts and no microbatching. It bypasses prefix cache reads
because the cached recurrent state carries no expert IDs.

## Kernel preparation

FlashRWKV2 selects kernels directly from the offline configurations shipped with the provider. `irwkv` warms up the model and head/sampling operations before CUDA Graph capture and passes active token and sequence counts to the recurrent operators so padding leaves request state intact.

- Remove `IRWKV_RWKV_TUNING_MODE` and standalone online tuning preflight steps from existing deployments (`--fail-on-environ-validation` rejects the retired variable).
- `FLASHRWKV2_CACHE_DIR` continues to select the native build cache (defaults to `~/.cache/flashrwkv2`).

See [CUDA Graph Capture and Kernel Preparation](../usage/serving.md#3-cuda-graph-capture-and-kernel-preparation) for details.

---

## Decoding defaults

RWKV samples through FlashRWKV2 Rapid-Sampling (`infer_sampling_forward_varlen`). Each generated token incurs a fixed `presence_penalty` on its first occurrence. At each step, `penalty_decay` scales only the accumulated frequency penalties before `frequency_penalty` is added to the sampled token, including its first occurrence.

Unless `--generation-config irwkv` is passed to disable artifact profiles, every RWKV-7 artifact must ship **three standalone `GenerationConfig` files** containing all six Rapid-Sampling fields (`temperature`, `top_p`, `top_k`, `presence_penalty`, `frequency_penalty`, `penalty_decay`). Omit `_from_model_config` or set it to `false` so Transformers does not rebuild from `config.json` and drop RWKV-specific fields.

Reference defaults for **G1l** and **G1l-preview** artifacts (`top_k=-1` disables top-k filtering; earlier checkpoints may publish different values, and `irwkv` always reads the active artifact's files):

| Request Mode | Config File | `temperature` | `top_p` | `top_k` | `presence_penalty` | `frequency_penalty` | `penalty_decay` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Open Think** (default) | `generation_config.json` | `0.96` | `0.90` | `-1` | `1.0` | `0.09` | `0.994` |
| **Fake Think** | `fake_think_generation_config.json` | `1.0` | `0.28` | `32` | `0.0` | `0.0` | `0.996` |
| **Tools** | `tools_generation_config.json` | `0.96` | `0.76` | `32` | `0.0` | `0.0` | `0.996` |

### Profile Selection Precedence

1. **Tools active**: If `tools` are supplied in the request, `tools_generation_config.json` is always selected regardless of `fake_cot_mode`.
2. **Fake Think**: If `chat_template_kwargs.fake_cot_mode` is `true` (default `false`), `fake_think_generation_config.json` is selected and the [canonical `transformers-rwkv` chat template](https://github.com/rwkv-rs/transformers-rwkv/blob/0a0c43e706eb5dea1693e508b3413bbdb18d068e/temp/rwkv_chat_template.jinja) ends the generation prompt with `<think></think`.
3. **Open Think**: Default when neither condition above applies (`generation_config.json`).

Explicit request sampling fields override the selected profile. Offline `LLM.chat()` and `LLM.enqueue_chat()` apply the exact same profile selection when `sampling_params` is omitted. FlashRWKV2 applies `min_p` natively in eager and CUDA Graph sampling. It defaults to `0` (disabled). For stochastic sampling, a positive value filters tokens with probability below `min_p` times the highest token probability after penalties and temperature and before `top_k` and `top_p`.

With `--logprobs-mode processed_logprobs`, requests that ask for sampled-token logprobs receive normalized natural log-probabilities from Rapid-Sampling. Stochastic scores include filtering and fractional boundary weights. Greedy scores use the unscaled penalty-adjusted log-softmax before the penalty update. Filtered or masked tokens have a score of `-inf`. Requests without logprobs can still use the sampling CUDA Graph.

---

## Pipeline parallelism

Single GPU (`--pipeline-parallel-size 1`) and two-stage pipeline parallelism (`--pipeline-parallel-size 2`) are supported, and both can be combined with `--data-parallel-size`. Stage 0 owns embedding and LN0; stage 1 owns the final norm and LM head; `hidden_states`, `residual`, and `v_first` pass between stages. See [Multi-GPU Deployment](../usage/serving.md#5-multi-gpu-deployment-pp2-and-dp) for launch commands.

---

## Tool calling

Serve with `--enable-auto-tool-choice --tool-call-parser rwkv` and the chat template from the model artifact. The parser recognizes the canonical `**Tool Call:**` followed by a fenced JSON block (```` ```json ... ``` ````). It also accepts the `rwkv7-g1n` formats `<tool_call>...</tool_call>`, ```` ```tool_call ... ``` ````, and `<tool_calls>...</tool_calls>`. The plural tag can contain one call object or a non-empty JSON array of calls. Add `--reasoning-parser rwkv` to extract `<think>...</think>`. See [Quickstart: Tool Calling](../usage/quickstart.md#6-tool-calling).

For RWKV-7S artifacts with the ChatML template, serve with `--enable-auto-tool-choice --tool-call-parser rwkv7s`. This template wraps each JSON call in `<tool_call>...</tool_call>` and ends the assistant turn with `<|im_end|>`.

Both parsers accept flat JSON (`{"name":"bash","arguments":{"command":"ls"}}`) and OpenAI function wrappers (`{"type":"function","function":{"name":"bash","arguments":{"command":"ls"}}}`). The wrapper's `id`, `type`, and matching outer `name` fields are optional. When `arguments` is omitted, `input` is accepted as a fallback alias; the arguments value must be an object or a JSON string encoding one.

After at least one valid tool call is parsed, only whitespace may separate consecutive parallel tool calls; generation stops early once `parallel_tool_calls=false` completes its first call, `</tool_calls>` closes a batch, or non-opener text appears after a closed call.

---

## Runtime Constraints

`RwkvForCausalLMConfig.verify_and_update_config` enforces the following constraints at startup:

| Feature / Setting | Supported Values / Behavior |
| --- | --- |
| `--dtype` | `bfloat16` only |
| `--enable-chunked-prefill` | **Required** (`true`) |
| `--tensor-parallel-size` | `1` only (TP is not supported) |
| `--pipeline-parallel-size` | `1` or `2` (combinable with `--data-parallel-size`) |
| Decode / prefill context parallelism | `1` only (DCP/PCP not supported) |
| `--mamba-cache-dtype` | `bfloat16` (or `auto` → `bfloat16`) |
| `--mamba-ssm-cache-dtype` | `float16` (default / `auto`) or `float32` |
| `--mamba-cache-mode` | `none` (prefix caching off) or `align` (prefix caching on); `all` is unsupported |
| Compilation & CUDA Graph defaults | `CompilationMode.NONE`, `CUDAGraphMode.FULL` (or `NONE` with `--enforce-eager`) |
| KV offloading / KV connectors / stochastic rounding | Not supported |
| Rapid-Sampling logprobs modes | `raw_logprobs`, `raw_logits`, and `processed_logprobs` |
| Rapid-Sampling restrictions | No `processed_logits`, custom logits processors, sampling masks, trace replay, or expanded logits |

---

## Environment Variables Reference

| Variable | Default | Description |
| --- | --- | --- |
| `FLASHRWKV2_CACHE_DIR` | `~/.cache/flashrwkv2` | Persistent cache root for FlashRWKV2 native builds |
| `IRWKV_USE_RUST_FRONTEND` | `0` | Set to `1` to run the Rust `irwkv-rs` HTTP/gRPC frontend with `irwkv serve` |
| `IRWKV_USE_RUST_BENCH` | `0` | Set to `1` to delegate `irwkv bench serve` to the native `irwkv-rs` benchmark binary |
| `IRWKV_RUST_FRONTEND_PATH` | Bundled binary | Override path to the `irwkv-rs` executable |
| `IRWKV_CHAT_TEMPLATE_FUEL` | `500000` | MiniJinja template execution fuel limit validated by the Rust frontend |
| `IRWKV_ALLOW_RUNTIME_LORA_UPDATING` | `0` | Set to `1` to expose `/v1/load_lora_adapter` and `/v1/unload_lora_adapter` (requires `--api-server-count 1`) |
| `IRWKV_RELOAD_MODE` | `layerwise` | Online weight reload strategy: `layerwise` (default) or `direct` |
| `IRWKV_SERVER_DEV_MODE` | `0` | Enables internal/RL dev endpoints; **never enable in public production** (see [Security Guide](../usage/security.md)) |

---

## References and weights

Authoritative implementations and mathematical references:

- [RWKV-7 NumPy reference](https://github.com/BlinkDL/RWKV-LM/blob/main/RWKV-v7/rwkv_v7_numpy.py) and [RWKV-7 Qwen 3.5 reference](https://github.com/BlinkDL/RWKV-LM/blob/main/RWKV-v7/run_rwkv7_qwen35.py)
- [Albatross](https://github.com/BlinkDL/Albatross), the CUDA inference reference for PRO 6000 GPUs
- [RWKV-7 pretraining implementation](https://github.com/BlinkDL/RWKV-LM/blob/main/RWKV-v7/train_temp) for H100
- [DPLR mathematics](https://zhiyuan1i.github.io/posts/dplr-mathematics), describing parallel computation of transition matrices
- [transformers-rwkv](https://github.com/rwkv-rs/transformers-rwkv) and [tokenizers-rwkv](https://github.com/rwkv-rs/tokenizers-rwkv), the Transformers checkpoint format, chat template, and Rust tokenizer

Official checkpoint repositories:

- [BlinkDL/rwkv7-g1](https://huggingface.co/BlinkDL/rwkv7-g1/tree/main)
- [BlinkDL/temp-latest-training-models](https://huggingface.co/BlinkDL/temp-latest-training-models/tree/main)
- [rwkv-rs/rwkv7-g1-st](https://huggingface.co/rwkv-rs/rwkv7-g1-st) (Transformers safetensors format)

Official `.pth` checkpoint names follow `{architecture}-{data}-{size}-{date}-{context}.pth` (for example, `rwkv7-g1h-7.2b-20260710-ctx10240.pth`):

- **Architecture variants**: `rwkv7`, `rwkv7a` (DeepEmbed), `rwkv7b` (DeepEmbedAttn)
- **Data versions**: progress alphabetically from `g1a` onward (`g1h`, `g1k`, `g1l`, ...)
- **Model sizes**: `0.1B`, `0.4B`, `1.5B`, `2.9B`, `7.2B`, and `13.3B` (`1.5B` is commonly used for RL experiments and `7.2B` for inference benchmarking)

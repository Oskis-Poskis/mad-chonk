# Server guide

[mad-chonk-nano](../README.md#mad-chonk-nano) · [mad-chonk-qwen4](../README.md#mad-chonk-qwen4) · [options](#options)

`mad-chonk-qwen4` serves Qwen4-35B-A3B and `mad-chonk-nano` serves NemoChonk behind an
OpenAI-compatible HTTP API. Keep both on `127.0.0.1` for trusted local clients: they have no
authentication and share prompt and image caches within the process. A `cache_prompt: false`
request bypasses reuse for that request without erasing earlier conversations.

## API

The model reasons before answering unless thinking is disabled. The reasoning arrives in
`reasoning_content` and counts against `max_tokens`, so a small limit can end the reply before any
`content` (`finish_reason: "length"`). Set `"chat_template_kwargs": {"enable_thinking": false}`
to skip reasoning, and use `reasoning_effort` (`low`, `medium`, `high`, or `xhigh`) to choose its
level; `medium` maps to `high`.

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/chat/completions` (also `/chat/completions`) | OpenAI Chat Completions, streaming and tool calls |
| POST | `/v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages API |
| POST | `/tokenize`, `/detokenize`, `/apply-template` | Tokenizer and chat-template helpers |
| GET | `/v1/models` (also `/models`) | Model id and engine metadata |
| GET | `/health` (also `/`) | Server status and whether the model is loaded |
| GET | `/slots` | Live slot and decoding state |
| GET | `/metrics` | Prometheus text metrics |

`/v1/messages` and `/v1/messages/count_tokens` are supported by `mad-chonk-qwen4`; the Nano
server exposes the OpenAI-style endpoints plus `/tokenize`, `/detokenize`, `/apply-template`,
`/slots`, `/models`, `/health`, and `/metrics`.

### Chat options

- `max_tokens` is clamped to the room left in the context.
- `tool_choice: "required"` or a named function starts a tool call immediately, even when
  thinking is enabled. `"auto"` allows reasoning before a possible call. An unknown function, a
  forced call without tools, or a forced call with `continue_final_message` returns HTTP 400.
- `response_format` with `{"type": "json_object"}` or `json_schema` does not constrain the
  sampler, but the answer is cut down to the JSON value itself, streamed or not: no code fence
  and nothing after it.
- `thinking_budget_tokens` caps reasoning tokens. `--reasoning-budget N` gives a request without
  one a default budget of N tokens, at most three quarters of its `max_tokens`.
- `--no-tools-note` adds a note to requests that have neither tools nor a system message.
- `stream_options: {"include_usage": true}` includes usage in the final streamed chunk.
- `continue_final_message` continues an assistant message (boolean, `"content"`, or
  `"reasoning_content"`).

Image input is enabled with `--mmproj FILE` on both servers; it is off by default, and requests
with `image_url` parts are rejected while it is off. Requests send images as base64 data URIs
(HTTP URLs are not fetched). `mad-chonk-qwen4` accepts `--image-min-tokens`, `--image-max-tokens`,
and `--vision-reserve MIB` (default 256): the tower puts weight tiles on the card as far as the
free heap beyond that reserve goes and streams the rest from host memory. `mad-chonk-nano` uses
its Pixtral projector, which streams its weight tiles from host memory and reuses the decoder
prefill arena for device scratch (falling back to a temporary allocation if the arena is too
small); images contribute `[IMG]` and `[IMG_BREAK]` rows with `[IMG_END]` after each image.
Prompt prefix snapshots include image content identity and image embeddings are cached by
content, so follow-up turns reuse image state instead of re-prefilling or re-encoding.

### Model lifecycle and health

The model is opened at start for the tokenizer and chat template, and loaded into VRAM by the
first chat request unless `--preload` is given. `--idle-unload SECONDS` frees the card after that
long without a request; the next chat reloads the model. `GET /health` returns
`{"status": "ok", "loaded": ...}`. `GET /v1/models` reports `meta.n_ctx`, `meta.n_vocab`, and
`meta.engine` with the active engine settings.

The server refuses unknown options and invalid values at startup. `--help` lists every option;
`--version` prints the version. `--list-devices` prints the Vulkan devices the loader offers and
exits.

## Options

Options for both engines:

| Flag | Meaning |
| --- | --- |
| `--model FILE` | First model shard (for split models the second is read beside it). `mad-chonk-qwen4` defaults to `AMD_ENGINE_MODEL` or its model lookup paths; `mad-chonk-nano` defaults to `NANO_MODEL`. |
| `--host ADDR`, `--port N` | Listen address and port (default `127.0.0.1:8090`). |
| `--device INDEX\|NAME` | Select the Vulkan device. `mad-chonk-qwen4` also has `--list-devices`. |
| `--ctx N` | Context size in tokens. `mad-chonk-qwen4` accepts multiples of 4096 from 16384 to 524288 (default 262144); `mad-chonk-nano` accepts multiples of 4096 up to 1048576 (default 524288). |
| `--preload` | Load the model at startup instead of the first chat request. |
| `--idle-unload SECONDS` | Free the card after this long without a request. |
| `--alias NAME` | Model name reported in responses (default `amd-engine` on mad-chonk-qwen4, `nano` on mad-chonk-nano). |
| `--temp N`, `--top-p N`, `--top-k N`, `--presence-penalty N` | Defaults for requests that omit the field. |

`mad-chonk-nano` also supports `--mtp FILE` (accepted; MTP drafting is not wired into the
server yet), `--mmproj FILE` (opt-in Pixtral image input), `--host-expert-layers N` (0 to 28,
default 13), `--kv q8\|f16` (attention K/V cache format, default `q8`; the f16 indexer key cache
is unaffected), `--min-p N`, and `--chat-template-file FILE`. Its sampling defaults follow the
Mistral 5 Nano model card: `temperature` 1.0, `top_p` 1.0, `top_k` off, `min_p` 0.005, and no
penalties. Lower `top_p`
(such as 0.95) increases the chance of endless generations.

`mad-chonk-qwen4` also supports:

| Flag | Meaning |
| --- | --- |
| `--host-expert-layers N` | Experimental host placement for routed experts of the first N layers (0 to 40, default 0). |
| `--list-devices` | List the Vulkan devices the loader offers, and exit. |
| `--mmproj FILE`, `--image-min-tokens N`, `--image-max-tokens N`, `--vision-reserve MIB` | Vision projector and image token budget. |
| `--reasoning-budget N`, `--no-tools-note` | Thinking budget and tool-note defaults. |
| `--kv q8\|f16` | K/V cache format (default `q8`; `f16` uses more VRAM). |
| `--spec N`, `--margins A,B[,C]`, `--call-margins A,B,C`, `--spec-adaptive` | MTP speculative decoding controls (default adaptive gated MTP3: `--spec 3 --margins 0.5,1,2 --spec-adaptive`). |
| `--suffix SPEC`, `--draft-bridge` | Prompt-copy suffix matching and MTP-to-suffix draft bridging. |
| `--dflash2 FILE`, `--dflash2-min-conf F` | DFlash2 parallel drafter and its selector confidence floor. |
| `--shortlist N`, `--draft-vocab SPEC` | Draft shortlist size and source (`stock`, `q4x-pl`, `bpe-code`, or a `.u32` file). |
| `--prefix-cache-mb N`, `--prefill f16\|dense\|split` | Prefix cache budget and prefill number format. |
| `--round-log FILE` | Append one JSON line per generation round. |
| `--loop-adapter FILE`, `--loop-passes N` | Looped-Qwen4 adapter and its pass count. |

The Qwen4 server reads these environment variables (in addition to the model lookup paths):
`AMD_ENGINE_MODEL`, `AMD_ENGINE_DEVICE`, `AMD_ENGINE_XTX_PRESET`, `AMD_ENGINE_LOOP`,
`AMD_ENGINE_LOOP_PASSES`, `AMD_ENGINE_DRAFT_VOCAB`, `AMD_ENGINE_SUFFIX`,
`AMD_ENGINE_DRAFT_BRIDGE`, `AMD_ENGINE_DFLASH2`, `AMD_ENGINE_DFLASH2_MIN_CONF`,
`AMD_ENGINE_ADAPT_MTP`, `AMD_ENGINE_SPEC_ADAPTIVE`, `AMD_ENGINE_CKPT_EVERY`,
`AMD_ENGINE_PLE_CACHE`, `AMD_ENGINE_PREFIX_CACHE_MB`, `PF_F16`, `PF_MAX_TOK`,
`PF_BATCH_TOK`, `PF_EXP_AHEAD`, and `PF_EXP_WAHEAD`. `mad-chonk-qwen4 --help` lists their
defaults.

## RX 7900 XTX preset

The server enables the RX 7900 XTX tuned decode and prefill preset by default before the engine
loads. `AMD_ENGINE_XTX_PRESET=0` turns it off. It only fills variables that are unset, so an
explicit environment value overrides it.

- Prefill: `PF_EXP_AHEAD=2`, `PF_EXP_WAHEAD=1`.
- Serving: immediate first SSE flush (`AMD_ENGINE_SSE_FIRST_FLUSH=1`), adaptive gated MTP3
  (`AMD_ENGINE_ADAPT_MTP=1`; normal turns default to `--spec 3 --margins 0.5,1,2
  --spec-adaptive`, with `AMD_ENGINE_ADAPT_MTP=1` shortening to one draft after low
  acceptance), and PLE table population when it cannot be memory-locked
  (`AMD_ENGINE_PLE_POPULATE=1`).
- Decode: fast routed-expert rows kernels and fused gate/up
  (`AMD_ENGINE_MVR_IQ_FAST=1`, `AMD_ENGINE_MVR_IQ_FUSED_GU=1`,
  `AMD_ENGINE_MVR_IQ_DEDUP=1`, `AMD_ENGINE_MVR_IQ_OVERLAP_GU=2`,
  `AMD_ENGINE_MVR_Q4K_GU=1`, `MVR_IQ_RPG_2048=16`, `MVR_IQ_RPG_512=64`), sparse-attention
  lookahead (`ATTN_SPARSE_AHEAD=2`), narrow dense shapes (`AMD_ENGINE_DENSE_VLPR=1`,
  `AMD_ENGINE_MV_DECODE_ONCE=1`), rows-walking dense kernels
  (`AMD_ENGINE_MVD_Q6_K=1`, `MVD6_RPG=64`, `MVD6_RPG_1=16`, `AMD_ENGINE_MVD_Q4_K=1`,
  `AMD_ENGINE_MVD_IQ4_XS=1`, `AMD_ENGINE_MVD_Q5_K_4096=1`, `AMD_ENGINE_MVD_Q8_GU=1`,
  `MVD_Q8_GU_RPG=8`, `AMD_ENGINE_MVD_Q8_512=1`, `AMD_ENGINE_MVD_BF16=1`), fast GDN, MTP,
  MoE, and hyper-connection kernels (`AMD_ENGINE_GDN_FAST=1`, `AMD_ENGINE_MTP_EH_COLS=1`,
  `AMD_ENGINE_MOE_ROUTE_FAST=1`, `AMD_ENGINE_MOE_ROUTE_SG=1`,
  `AMD_ENGINE_MOE_COMBINE_FAST=1`, `AMD_ENGINE_HC_UP_Q8_FAST=1`, `HC_UP_PASSES=2`,
  `AMD_ENGINE_HC_DOWN_FAST=1`, `HC_DOWN_RPG=4`).

## Prefill and batching

On the RX 7900 XTX, F16 prefill uses 2,048-token chunks and up to 8,192-token expert batches
when VRAM allows, and 1,024 otherwise. `PF_MAX_TOK` overrides the chunk size (a multiple of 64
from 64 to 2,048); `PF_BATCH_TOK` overrides the expert batch size (`0` disables expert batches).
`PF_EXP_AHEAD` and `PF_EXP_WAHEAD` tune expert-tile prefetching. `GET /v1/models` reports the
active `prefill_chunk_tokens`, `prefill_batch_tokens`, and `prefill_scratch_bytes` under
`meta.engine` once the model is loaded.

## Metrics

`/metrics` reports request, token, cache, draft-acceptance, and timing counters in Prometheus
text format, including `amd_engine_requests_total`, `amd_engine_requests_pending`,
`amd_engine_request_failures_total`, `amd_engine_tokens_predicted_total`,
`amd_engine_draft_tokens_accepted_total`, and prefill/decode throughput and latency metrics.

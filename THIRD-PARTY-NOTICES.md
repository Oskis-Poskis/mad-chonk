# Third-party notices

mad-chonk is licensed under the MIT License (`LICENSE`). It is built from Crimson's codebase
(<https://github.com/Maggus407/Crimson>, MIT License, Copyright (c) 2026 Maggus407). Crimson's
copyright and permission notice is reproduced under [Crimson](#crimson); the MIT terms remain in
`LICENSE`. Parts of the codebase are derived from other projects.

## Crimson

```
MIT License

Copyright (c) 2026 Maggus407

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## llama.cpp / ggml

<https://github.com/ggml-org/llama.cpp>, MIT License.

Code ported from, generated from or written to reproduce llama.cpp, among it:

- `crates/tokenizer/` — the pre-tokenizer, the BPE merges and the special-token partition are a port of
  `src/unicode.cpp` and `src/llama-vocab.cpp`; `src/unicode_data.rs` is generated from `src/unicode-data.cpp`.
- `crates/quant/` — the dequantisers follow `ggml/src/ggml-quants.c` operation for operation;
  `crates/quant/src/iq_tables.rs` takes the IQ1/IQ2/IQ3 grid tables from `ggml/src/ggml-common.h`.
- `crates/model/src/ple.rs`, `crates/model/src/nano.rs`, `crates/reference/` — the model forward
  passes follow `src/models/qwen4exp.cpp`, `src/models/nemochonk.cpp`, and
  `src/models/delta-net-base.cpp`.
- `crates/engine/src/nano*` and `kernels/nano_*` — the NemoChonk GPU engine follows llama.cpp's
  NemoChonk implementation (commits `80ca635e1` and `3ea58b123`).
- `crates/tokenizer/src/tekken*` — the `tekken-num3` pre-tokenizer follows
  `src/llama-vocab-regex.cpp` and the `TEKKEN_NUM3` pattern in `src/llama-vocab.cpp`.
- `crates/template/src/nemochonk.jinja` — the NemoChonk chat template from
  `models/templates/mistralai-NemoChonk.jinja`.
- `crates/vision/src/prep.rs` — image preprocessing follows `tools/mtmd/mtmd-image.cpp`.
- `kernels/` — the GPU kernels that decode ggml's block formats and reproduce its arithmetic order
  (`inc/dq.glsl`, `inc/kquant.glsl`, `inc/rope.glsl`, `embed.comp`, `attn_prep.comp`, `gdn_delta.comp`,
  `sample_pen.comp`, `inc/sample_pick_body.glsl`).
- `tools/tensor-dump/` — test tools that link against a llama.cpp build, including the Nano
  parity tools (`nano-mtp-dump.cpp`, `nano-tok.cpp`).

Source text included as benchmark input:

- `bench/workloads/long.txt`, `long80k.txt`, `long128k.txt`, `long250k.txt` — each is an instruction
  followed by source files of llama.cpp (`long128k` and `long250k` are built by `tools/build-long128k.py`
  from commit 7466702).

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Strata, Talus and hipfire

<https://github.com/Niko1221/Strata>, MIT License, Copyright (c) 2026 Niko1221 and the Strata
contributors. The `q4_loop.{hpp,cu}` math is also in the `AlligatorDan/Strata-7900XTX` fork.

The looped adapter implementation (`crates/model/src/looped.rs`, `crates/reference/` looped
paths, `crates/engine/src/decode/looped.rs`, and `kernels/loop_*.comp`) follows
`q4lite/q4_loop.{hpp,cu}` in the `qwen4-titus-loop` branch of
[aiordanescu/Strata](https://github.com/aiordanescu/Strata), a fork of Strata by Niko1221. That
branch carries aiordanescu's Talus work (the Talus fork is
[aiordanescu/talus-public](https://github.com/aiordanescu/talus-public), a fork of
[nsbradley88/talus-public](https://github.com/nsbradley88/talus-public)). The looped adapter
checkpoint comes from Titus's `sliderforthewin/Looped-Qwen4-35B-A3B` export. hipfire
(<https://github.com/warpfront/hipfire>, Apache-2.0) is a design reference only; no code from
hipfire is included.

```
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## scoria

Adapted from [FoxesRCool1’s PR #17](https://github.com/Maggus407/Crimson/pull/17).
Expert batches in the prefill (`crates/engine/src/decode/prefill/batch.rs`) follow the macro batches of
scoria (<https://github.com/thiefyzheng/scoria>, MIT, Copyright (c) 2026 WeiZheng Huang),
`docs/EXP-PREFILL-UB.md`: an idea and measurements. No code of scoria is part of this repository.

## PolyStrata and Citron

The adaptive speculative-depth idea in `crates/engine/src/spec/adaptive.rs` follows the
speculative controllers of [PolyStrata](https://github.com/simplexai-labs/PolyStrata) (MIT, VecSzn
and the PolyStrata contributors) and [Citron](https://github.com/kazuho/citron); no code from
either project is included.

## MAD-Engine

MAD-Engine (<https://github.com/sxiii/MAD-Engine>), maintained by Den Ivanov (sxiii), is a fork of
Crimson under the same MIT licence. Taken from it: the `tail` position and `--triple` in
`tools/needle.py`, `bench/workloads/multilingual.txt`, the function `chunked_prep` in
`crates/reference/tests/gdn_chunked.rs`, and the 2026-12-19 mvd_q8_0 `(8,128)` wave64 shape retune
(`134a7184` + `33104a56`).

## AMD-RX7900XT-Qwen4-Engine fork

From [zubenelakrab/AMD-RX7900XT-Qwen4-Engine](https://github.com/zubenelakrab/AMD-RX7900XT-Qwen4-Engine)
(Pablo Andrés Aguilar Sepúlveda, MIT): ported decode and prefill optimization suites, W12
verification and DraftBridge/adaptive speculation, the DFlash2 drafter and wide-K kernels, WMMA
prefill/restore, coupled EV stopping, the hybrid DFlash2/MTP4 router, and
`scripts/long_ctx_gate.py`. The DFlash2 drafter is RadixArk's Qwen4-35B-A3B-Dflash2 model and
architecture (Apache-2.0), used here in Unsloth's GGUF conversion.

## Other contributors in the branch history

The history before this branch's final commit also contains work by:

- `jarojarojaro-jaro` — SC117 quant support, IQ kernels, draft shortlist, prefix cache, and
  related kernel work.
- `FoxesRCool1` — server/API/CLI features (PRs #4–#7) and routed experts of up to 8,192 prompt
  tokens in F16 prefill (PR #17).
- `arjeousski` — the prompt-cache reset fix in PR #3.
- `Caleb Ellis` — clippy fixes and file splits.
- `Kernel` — MTP3/hybrid-router tweaks, n-gram table mapping, and `/metrics` gauges.

## Rust dependencies

The crates this workspace depends on are listed with their versions in `Cargo.lock`; each is distributed
under its own licence (MIT, Apache-2.0 or both for nearly all of them).

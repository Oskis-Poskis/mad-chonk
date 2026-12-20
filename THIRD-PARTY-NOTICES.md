# Third-party notices

mad-chonk is licensed under the MIT License (`LICENSE`). It is built from Crimson's codebase
(<https://github.com/Maggus407/Crimson>, MIT License, Copyright (c) 2026 Maggus407); the
original MIT license text is preserved in `LICENSE`. Parts of the codebase are derived from
other projects.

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

## Strata

<https://github.com/Niko1221/Strata>, MIT License, Copyright (c) 2026 Niko1221 and the Strata
contributors. The `q4_loop.{hpp,cu}` math is also in the `AlligatorDan/Strata-7900XTX` fork.

The looped adapter implementation (`crates/model/src/looped.rs`, `crates/reference/` looped
paths, `crates/engine/src/decode/looped.rs`, and `kernels/loop_*.comp`) follows Strata's
`q4lite/q4_loop.{hpp,cu}` (including its `qwen4-titus-loop` branch). The looped adapter checkpoint
comes from Titus's `sliderforthewin/Looped-Qwen4-35B-A3B` export. hipfire (Apache-2.0) is a design
reference only; no code from hipfire is included.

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

## MAD-Engine

MAD-Engine (<https://github.com/sxiii/MAD-Engine>) is a fork of Crimson under the same MIT licence.
Taken from it: the `tail` position and `--triple` in `tools/needle.py`, `bench/workloads/multilingual.txt`,
and the function `chunked_prep` in `crates/reference/tests/gdn_chunked.rs`.

## AMD-RX7900XT-Qwen4-Engine fork

From [zubenelakrab/AMD-RX7900XT-Qwen4-Engine](https://github.com/zubenelakrab/AMD-RX7900XT-Qwen4-Engine)
(Pablo Aguilar, MIT): ported decode and prefill optimization suites, W12 verification and
DraftBridge/adaptive speculation, the DFlash2 drafter and wide-K kernels, WMMA prefill/restore,
coupled EV stopping, the hybrid DFlash2/MTP4 router, and `scripts/long_ctx_gate.py`.

## Other contributors in the branch history

The history before this branch's final commit also contains work by:

- `jarojarojaro-jaro` — SC117 quant support, IQ kernels, draft shortlist, prefix cache, and
  related kernel work.
- `FoxesRCool1` — routed experts of up to 8,192 prompt tokens in F16 prefill (PR #17).
- `Caleb Ellis` — clippy fixes and file splits.
- `Kernel` — MTP3/hybrid-router tweaks, n-gram table mapping, and `/metrics` gauges.

## Rust dependencies

The crates this workspace depends on are listed with their versions in `Cargo.lock`; each is distributed
under its own licence (MIT, Apache-2.0 or both for nearly all of them).

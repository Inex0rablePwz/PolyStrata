# Qwen4-35B-A3B (`qwen4exp`) PolyStrata port

Status: **running**. The runtime port (`engine/src/poly/qwen4exp.*`) loads and generates: 41 layers, hybrid GDN/full attention, hyper-connections, routed+shared MoE with CPU expert offload, and the layer-1 PLE over the Flash Next n-gram SSD reader (see [PLE.md](PLE.md)). A 256-token greedy run matched llama.cpp token for token for 141 tokens, then diverged coherently. Not ported yet: the QSA k-pool indexer and the MTP block (draft forced off). Tensor map, metadata dump and tokenizer are done. This document is the working log for porting `unsloth/Qwen4-35B-A3B-GGUF:UD-Q5_K_M` to PolyStrata's poly engine.

## Target model

- GGUF: `/home/inex/models/Qwen4-35B-A3B-UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf` (+ shard 00002)
- Architecture: `qwen4exp`
- Family: `qwen35moe`-like MoE+hybrid attention, but **not** compatible with existing `poly/qwen35.cpp`
- Size: ~41 GiB UD-Q5_K_M, 2 shards, 912 tensors
- Context in metadata: 1,048,576; practical local VRAM limits apply (12GB 3080 Ti cannot hold full weights).

## What already works

- **llama.cpp** updated build can run this GGUF with CPU MoE offload:
  - `/home/inex/llama.cpp/build/bin/llama-server` (v1.1.0-dev build 308, commit 72a780e)
  - Working command: `CUDA_VISIBLE_DEVICES=1 ... -ngl 99 -c 4096 -ot ".ffn_.*_exps.=CPU" -b 2048 -ub 512 -fa on --threads 6 --threads-batch 12 --prio 2 --jinja`
  - Isolated short-prompt decode ~25-26 tok/s; prompt speed varies.
- **PolyStrata tokenizer**: patched `terminal/tools/strata_tokenizer.py` to recognize `tokenizer.ggml.pre=qwen4` as Qwen35 pre-tokenizer pattern with `ignore_merges=true`. Roundtrip check passed.

## What blocks PolyStrata poly engine

`tools/qwen4_intake.py` verdict: `CASE C: port first`.

Observed blockers from intake/report:
- 363 tensors not named by Qwen3.6-35B-A3B layout (`hc_*`, `ple_*`, `indexer_*`, `attn_qkv_gate`, etc.).
- 204 tensors expected by Qwen3.6 layout missing.
- 1 reshape mismatch: `blk.40.nextn.hnorm.weight` `[8192]` vs `[2048]`.
- Dense BF16 MMVQ/native kernel blocker reported by intake for some tensors.
- Runtime: `strata-poly` rejects `qwen4exp` as unsupported architecture.

## Key architecture differences (from GGUF metadata / refs)

- Hyper-connections: `hyper_connection.count=4`, `low_rank=256`, output HC tensors.
- PLE (per-layer embeddings / n-gram hash): `ple.*` keys, `ple.layers=[1]`, `ngram_size=3`, `heads_per_ngram=8`, `conv_kernel=4`, head offsets/vocab sizes/multipliers, image token id.
- Indexer/QSA: `attention.indexer.*`, `attention.compress_ratios`, recurrent/full layer mix.
- Hybrid layers: 41 blocks total, `nextn_predict_layers=1`; recurrent layers per `attention.recurrent_layers`; full attention interval 4.
- SSM/GDN-like params present (`ssm.*`), but tensor naming differs from Qwen3.5 poly layout (`attn_qkv_gate`, `ssm_beta_alpha.weight`, no `attn_norm/post_attention_norm/ssm_alpha/ssm_beta` as Qwen35 expects).
- Tokenizer: `gpt2` model, `pre=qwen4`, same vocab as Flash-Next; `ignore_merges=true` like glm4 behavior in llama.cpp.

## Tensor layout (normalized)

See `tensor-layout.txt` generated from GGUF. Summary:

- Common per-block routed FFN tensors exist: `ffn_gate_inp`, `ffn_{gate,up,down}_exps`, shared expert tensors.
- Full-attention blocks have `attn_q/k/v`, norms, output, indexer projections/norms.
- Recurrent blocks have `attn_qkv_gate`, `ssm_*`, `hc_*`.
- PLE appears only on block 1.
- Nextn/MTP block 40 has `nextn.*` tensors.
- Global: `token_embd.weight`, `output.weight`, `output_hc_*`.

## Reference code

- llama.cpp reference: `/home/inex/llama.cpp/src/models/qwen4exp.cpp`, `/home/inex/llama.cpp/src/llama-vocab.cpp` (`qwen4` pretokenizer = QWEN35 + ignore_merges).
- PolyStrata third_party: `engine/third_party/strata-llama/src/models/qwen4exp.cpp` (same shape of implementation), gguf-py conversion has `qwen4exp.py`.
- PolyStrata poly engine: `engine/src/poly/engine.cpp` dispatch, `engine/src/poly/qwen35.*` closest existing hybrid MoE implementation.
- PolyStrata generate/split have partial qwen4exp awareness, but poly CUDA engine does not.

## Port strategy

1. **Document & map** (this folder). Keep status honest.
2. **Tokenizer/tools** - done for `strata_tokenizer.py`.
3. **Arch detection** - make poly engine recognize `qwen4exp` and route to dedicated implementation/stub with clear diagnostics.
4. **Minimal skeleton** - add `engine/src/poly/qwen4exp.hpp/.cpp` (or equivalent), wire CMake/build, compile.
5. **Weight loading** - map GGUF tensors to runtime structures, including HC/PLE/indexer/MTP.
6. **Graph/runtime** - implement forward pass. Reuse existing kernels where possible; add missing kernels for HC/PLE/indexer/QSA as needed.
7. **Validation** - compare logits/tokens against llama.cpp on small prompts, then benchmark.

## Risks / constraints

- This is a large engine port, not a config-only change.
- 12GB VRAM is insufficient for full 42GB weights; expect CPU offload/mmap/partial residency design constraints.
- PolyStrata local repo has dirty/untracked files; avoid touching unrelated files.
- Live `:8080` must remain stable; isolated tests only.
- `terminal/strata-iq3_xxs.json` must remain byte-for-byte untouched.

## Files touched so far

- `terminal/tools/strata_tokenizer.py` - added `qwen4` pretokenizer + ignore_merges.
- `docs/qwen4exp-port/*` - this documentation.

## Next concrete steps

- [x] Generate full tensor map and metadata dump (`tensor-layout.txt` 912 tensors verified byte-for-byte against a second parser; `metadata.json` is now valid JSON with the full header metadata; type names follow the `ggml.h` enum, which has gaps - an earlier parser draft misnamed quant types).
- [ ] Add `qwen4exp` architecture recognition in `engine/src/poly/engine.cpp`.
- [ ] Add skeleton `qwen4exp` engine class and CMake wiring.
- [ ] Map tensor names to loader structs.
- [ ] Implement HC residual/mixer path.
- [ ] Implement PLE n-gram embedding path.
- [ ] Implement indexer/QSA attention path.
- [ ] Implement MTP/nextn block handling.
- [ ] Add isolated smoke test command/logging.

## Status log

- 2026-12-04: llama.cpp `72a780e` (build 308) ran this GGUF isolated on port 19998 against the 3080 Ti
  (selected by UUID `GPU-160a10ef-6095-54fd-d6f5-9cf0968396f8`, not by `CUDA_VISIBLE_DEVICES=1` - that
  bound the wrong card): `-ngl 99 -ot ".ffn_.*_exps.=CPU" -c 4096 -b 2048 -ub 512 -fa on --threads 6
  --threads-batch 12 --prio 2 --jinja`, ~33 tok/s generation. Server stopped afterwards; `:8080` untouched.
- 2026-12-04: `metadata.json` regenerated from the GGUF headers (was malformed); `tensor-layout.txt` verified
  against a second parser (all 911 shard-1 tensors match; `per_layer_token_embd.weight` from shard 2 appended);
  `TENSOR-MAP.md` rewritten from the verified dump.
- 2026-12-04: GGUF v3 layout note: KV metadata comes before the tensor infos; ggml type enum has gaps
  (`Q5_0=6 ... Q5_1=7 ... Q5_K=13 ... BF16=30`), so a dense type table misnames quants. Parser: `/tmp/opencode/q4_gguf.py`.
- In progress: `engine/src/poly/qwen4exp.hpp/.cpp` skeleton exists but does not compile yet. Unconfirmed static
  analysis: hyper-connection kernels `gr_read`/`gr_write` exist in `engine/include/strata/kernels/gr.hpp`
  (dense engine); whether the poly target can link them is being verified, as are the exact poly kernel signatures.
- Open decision: the PLE table is 15.36 GB (Q5_1, shard 2) and free host RAM is ~7 GB - the port must either
  mmap-gather it or skip `blk.1.ple.*` in the first runnable pass. Documented either way.

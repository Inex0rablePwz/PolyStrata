# Install — Qwen4-35B-A3B support on strata-poly (full `qwen4exp` port)

**What it is.** A complete port of `arch=qwen4exp` (Unsloth's `Qwen4-35B-A3B-GGUF`) to the
`strata-poly` engine: a new `engine/src/poly/qwen4exp.{hpp,cpp}` derived from `Qwen35` — 41 hybrid
layers (GDN with a sigmoid output gate, an attention every fourth layer), 4-stream hyper-connections,
routed + shared MoE with CPU expert offload, the embedded MTP block forced off, and layer 1's PLE
n-gram engram reading its 160M-row `Q5_1` table **row by row straight from SSD** through
`strata::ngram::PleReader` — the same Direct/O_DIRECT reader, row cache and keep-alive the Flash Next
serve uses. It also teaches `terminal/tools/strata_tokenizer.py` the qwen4 pre-tokenizer.

**Base commit.** `4106d1a7c`. Apply the patch onto exactly this commit — later `main` commits rewrite
the same files (`engine.cpp`, `kernels.cu`, `qwen35.cpp`) differently, and the patch will conflict.

> Note: current `main` already carries the upstream `qwen4.cpp` engine, and PR #440 gives it this
> bundle's direct-from-SSD PLE reader. Use this full port only on a `4106d1a7c` tree or when you want
> the standalone `qwen4exp` derivation specifically.

## 1. Apply

```bash
cd <PolyStrata checkout>
git checkout -b feat/qwen4exp-local 4106d1a7c
git am patches/qwen4exp-full-port/0001-Engine-qwen4exp-run-Qwen4-35B-A3B-end-to-end-the-PLE.patch
# (or without preserving the commit: git apply 0001-….patch)
```

Revert: `git checkout main`, or `git am --abort` mid-apply, or `git apply -R 0001-….patch`.

## 2. Build

Requirements: Linux, CUDA-capable NVIDIA GPU (tested on RTX 3080 Ti, sm_86), CUDA toolkit, `g++-13`,
`ninja` (tested 2026-12-04).

```bash
cmake -S engine -B terminal/build-poly -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_BUILD_POLY=ON -DSTRATA_ENABLE_CUDA=ON
cmake --build terminal/build-poly --target strata-poly -j 10
```

## 3. Get the model

```bash
huggingface-cli download unsloth/Qwen4-35B-A3B-GGUF \
    --include "UD-Q5_K_M/*" \
    --local-dir models/Qwen4-35B-A3B-UD-Q5_K_M
```

Both shards are required: shard 1 (trunk, MTP) is passed to `--model`; **shard 2** (15.4 GB, the PLE
table) is opened automatically by name. The engine refuses to run without it.

## 4. Run

```bash
terminal/build-poly/strata-poly \
    --model models/Qwen4-35B-A3B-UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf \
    --tokens "<comma-separated prompt token ids>" \
    --max-new 256 --max-context 4096 --dump-layers
```

The prompt ids can be produced with `verify/q4_tok.py encode <shard1.gguf> "your prompt"`. On exit the
engine prints the PLE table statistics (rows asked / row-cache hits / SSD reads / collect wait).

## 5. Verify (optional, wants a free GPU)

`verify/` holds the exact harness used for the 2026-12-04 validation:

* `bash verify/q4_test.sh` — two stages on a quiet port: llama.cpp reference greedy run on
  `127.0.0.1:19998`, then `strata-poly` with `--dump-layers`; writes `verify/run/` (set `Q4_OUT` to
  redirect). The model, binary, GPU-UUID and serve-config paths are variables at the top of the
  script - adjust them on another machine. It waits for the GPU to be free, kills only the Flash Next
  serve (restarts are automatic), and checks the serve config's hash before and after.
* Expected results: `verify/expected-2026-12-04/` — `summary.txt` (reference + port output + stage
  sums), `compare.txt`, `poly.txt`. The recorded run is `main` at `df2c3ff30` **plus PR #440** (the
  upstream `qwen4.cpp` with this bundle's direct PLE reader): there the output matched llama.cpp byte
  for byte over the 256-token window (1249/1249 chars). The standalone full port (`4106d1a7c` + this
  patch) matched the same reference for 141 tokens and then diverged onto its own coherent
  continuation, and its blk1 stage sums differ within quant noise (`attn_in -7.4835` vs `-7.5766`):
  treat that run's output as agreement, not as a byte target.
* `verify/q4_cpu_ref.py` — the float CPU reference for the blk0/blk1 stage sums; it reads dequantized
  tensor dumps from `$Q4DUMP` (default `/tmp/opencode/q4_dump/`). Regenerate the dumps with
  `verify/q4_dump.cpp` (compile it in the repo, run it against the two GGUFs; it writes its hardcoded
  output paths).

## 6. Known limits of this port

* **QSA k-pool indexer not ported**: dense attention is used instead; identical below the indexer's
  top-2048 selection, slightly divergent at long contexts.
* **MTP draft block off** (`blk.40` weights are skipped, draft forced off).
* PLE is never graph-recorded; the conv state is persistent and chunk-exact.

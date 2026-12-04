# PolyStrata patch bundle — Qwen4-35B-A3B support (+ Clover fix)

Archive: **`polystrata-patches-qwen4-support-2026-12-04.zip`** (this directory zipped, minus scratch).

Two self-contained patch bundles for the `strata-poly` engine:

| Bundle | Adds | Base commit | Install doc |
| --- | --- | --- | --- |
| [`qwen4exp-full-port/`](qwen4exp-full-port/) | **Qwen4-35B-A3B support** on `strata-poly`: a standalone `qwen4exp` architecture engine (hybrid GDN+attention, 4-stream hyper-connections, routed+shared MoE with CPU expert offload, and the PLE n-gram table read row by row from SSD through `strata::ngram::PleReader` — the Flash Next mechanism) | `4106d1a7c` | [INSTALL.md](qwen4exp-full-port/INSTALL.md) / [INSTALL.ru.md](qwen4exp-full-port/INSTALL.ru.md) (рус.) |
| [`qwen35-clover/`](qwen35-clover/) | Clover (`clover_moe`) fix: auto-detect the block-of-guesses tensors, so `--clover-masks` disables itself instead of crashing on files without `ssm_conv1d.weight_right` | `df2c3ff30` | [INSTALL.md](qwen35-clover/INSTALL.md) / [INSTALL.ru.md](qwen35-clover/INSTALL.ru.md) (рус.) |

Both patches were produced and verified on 2026-12-04 on the same Linux/CUDA box (RTX 3080 Ti).

## Which bundle do I need?

* **Qwen4 support, full port**: only if your tree is at `4106d1a7c` (or you want the standalone
  `qwen4exp` derivation as it was tested). Current `main` already carries the upstream `qwen4.cpp`
  architecture engine; PR #440 moves this bundle's direct-from-SSD PLE reader into it. On a current
  `main`, you do **not** need the full port.
* **Clover fix**: applies on current `main` (`df2c3ff30`+). Upstream `main` already contains the
  `ssm_a = -exp(A_log)` conversion half of the old Clover fix; this patch adds the missing half
  (the bd / guessed-token side auto-detection).

## Regenerating bundle artifacts

* `qwen4exp-full-port/docs/metadata.json` — the model's full GGUF key/value dump, produced by the
  `gguf_keys.py`-style parse of both shards; it is documentation, not an input.
* The CPU-reference stage dumps (`*.f32`, ~400 MB) are **not** in the zip: regenerate them with
  the bundle's `verify/q4_dump.cpp` (compile against the GGUFs, it writes
  `/tmp/opencode/q4_dump/`; point `Q4DUMP` at wherever you put it).

# Install — Clover (`clover_moe`) block auto-detection fix

**What it fixes.** Clover `clover_moe` GGUFs come in two shapes: with the "block of guesses" side of
the GDN block (`ssm_conv1d.weight_right`, `ssm_bd_logit_scale.weight`, `ssm_bd_history.*`) and without
it. With `--clover-masks` set, the engine used to demand those tensors unconditionally and crashed on
loading a file that has none of them. The patch detects `ssm_conv1d.weight_right` per layer: the bd
tensors are loaded only when it exists, and a `--clover-masks` request on a file without them disables
itself (the block runs plain GDN) instead of crashing.

The other half of the old Clover fix — reading `ssm_a` as `A_log` (`-exp(A_log)`) for `clover_moe`
files — is already in `main`; this patch does not repeat it.

**Base commit.** `df2c3ff30` (current `main`). `git apply --check` verified on 2026-12-04; the tree
builds clean with and without the patch (`strata-poly` target, Linux CUDA).

## Apply

```bash
cd <PolyStrata checkout>            # on main, clean tree
git apply patches/qwen35-clover/qwen35-clover.patch
cmake --build terminal/build-poly --target strata-poly -j 10
```

## Revert

```bash
git apply -R patches/qwen35-clover/qwen35-clover.patch
cmake --build terminal/build-poly --target strata-poly -j 10
```

(Or just `git checkout -- engine/src/poly/qwen35.cpp` and rebuild.)

## Check it worked

Load a `clover_moe` GGUF that has no `ssm_conv1d.weight_right` with `--clover-masks <id>`:

* before the patch: the load throws a missing-tensor error naming `ssm_conv1d.weight_right`;
* after the patch: the model loads and runs, the mask path simply stays off.

A Clover file **with** the bd tensors is unaffected: with `--clover-masks` the block keeps its guessed-
token side exactly as before.

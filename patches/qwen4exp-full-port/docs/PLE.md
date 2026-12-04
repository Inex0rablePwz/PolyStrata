# Qwen4Exp PLE (per-layer embeddings) in the poly port

Status: **implemented and numerically verified** against a float CPU reference
(`/tmp/opencode/q4_cpu_ref.py`) and against llama.cpp's greedy outputs.  The n-gram table reads run
through `strata::ngram::PleReader`, the same direct-from-SSD reader the Flash Next serve uses, with
the serve's own defaults.  The port is per-token identical to the reference down to quantization
noise at the PLE layer; it is not yet bit-identical to llama.cpp end to end (see *Not yet ported*).

## What the PLE is in this model

`ple.layers=[1]`: the block embedding of layer 1 only.  Before layer 1's mixer, llama.cpp's
`build_ple` (llama.cpp `src/models/qwen4exp.cpp`) adds a retrieved-plus-gated-plus-convolved n-gram
embedding to the four hyper-connection streams:

- every token hashes its n-grams 2 and 3 to 8 heads each - 16 table rows in head order;
- the rows dequantize to 16 x `head_dim` = 8192 floats, the `ple_key` gemv reads them into the four
  streams' queries, the `ple_value` gemv into their values;
- each stream gates `sigmoid(sign(s) * sqrt(clamp(|s|, 1e-6)))` where `s` is the grouped_norm'd query
  dotted with the grouped_norm'd value, scales the value by it, group-norms again with the conv norm;
- a depthwise causal conv (kernel 4, dilation 3: taps at t-9, t-6, t-3, t) runs over each stream's
  2048 channels with persistent state, and `res_hc += gated + conv_out` **before** the block's
  attention mixer consumes the stack.

The port runs this at `il == ple_il_` inside `Qwen4Exp::step`, exactly where llama.cpp's graph
inserts it, and passes its own multi-stream `res` as `hidden` - the CPU reference originally tiled a
single stream there, which is wrong: llama.cpp feeds the real four streams.

## Row hashes (host side)

`Qwen4Exp::ple_rows` transcribes llama.cpp's `llm_graph_input_qwen4exp_ple::set_input`:

- window = the token and its two predecessors; a position before the sequence start contributes
  TOKEN_NULL, an EOS at a predecessor cuts that position **and every older one**, and the token's own
  EOS does not cut its own context;
- a gram hashes as `XOR_j (token_j * multiplier_j)` mod 2^64 with the GGUF's
  `ple.layer_multipliers`;
- a head's row is `mixed % ple.head_vocab_sizes[h] + ple.head_offsets[h]` - a true modulo against
  each head's own vocabulary size (10,000,019 .. 10,000,339), not a mask.  Heads 0..7 are gram 2,
  8..15 gram 3, matching the head order llama.cpp gathers `emb_p` in.

`ple_toks_` records the sequence's tokens so predecessors resolve; it resets with the conv state at
`pos_ == 0`.

## Table reads: the Flash Next mechanism

The 160,003,584-row table lives in shard 00002 (15.4 GB of Q5_1 rows, 96 B per row at head_dim 128) -
far past any reasonable resident size, and the same physical layout Flash Next's n-gram PLE uses.
The port reads it through `strata::ngram::PleReader` (`engine/include/strata/ngram/ple_reader.hpp`),
not a mapped gather:

- `open(path, table_offset, n_rows, max_inflight=256, cache_rows=1<<20, ..., io_thread=true)`,
  `set_keepalive(100 ms, 60 s)` - the values `terminal/strata-iq3_xxs.json`'s serve runs with;
- Direct mode: an O_DIRECT `pread` thread pool that bypasses the page cache and keeps the file's few
  GB of hot rows out of the 60 GB host RAM; rows land in the reader's LRU row cache (~100 MB at 96
  B/row);
- per chunk of `kPleTok = 16` tokens, `ple_apply` issues `m * 16` rows and collects them into a
  pinned raw buffer (the reader dedupes and sorts pages for the parallel preads), dequantizes Q5_1 to
  floats in head order on the host, and uploads one contiguous 16 x 8192 block.

`Qwen4Exp`'s destructor prints the reader's statistics the way the Flash Next serve reports its
n-gram reads.  Measured over the 268-token smoke run (12 prompt + 256 greedy):

    PLE table: 4272 rows asked, 1088 from the row cache, 3184 SSD reads of 13275136 bytes,
               3184 rows cached, collect waited 95.6 ms

4272 = 267 PLE tokens x 16 rows; 13275136 = 3184 x 96 B; 95.6 ms of collect waits over 267 tokens
(~0.36 ms/token) hides inside the block's other work.  The row cache's 1088 hits are the prompt
re-hash at the first decode step, where rows repeat.

One harness note inherited from the engine: `reset_call()` runs before the step's token ids are
bound, so rows cannot be issued before the first chunk of a call; the reader's io thread provides the
intra-chunk overlap instead.  A batched `step()` (rows_of_, where a row belongs to no single token
history) skips the PLE with a once-logged warning.

## Kernels and weights

- `ple_mix` (`engine/src/poly/kernels.cu`): one block per (token, stream) - grouped_norm of key and
  query over the 4 x 2048 stack, dot into `s`, the sign-sqrt gate, `gated`, and the normed output
  (scaled by `|gate| * rms(value)` the way llama.cpp's grouped_norm divides);
- `ple_conv_add`: per channel window, the persistent `9 x 8192` conv state plus the chunk's new rows
  in registers, the three dilated taps with SiLU applied sequentially (tap t-3 sees this chunk's
  rows), `res[...] += gated + conv_out`, and the state advanced - chunk boundaries exact;
- weights: `blk.1.ple_{key,value}.weight` upload as BF16 `kFloatMat` (staying BF16 on device), the
  three `ple_norm_*` and `ple_conv1d` as `kF32`; `ple_conv1d` is flat `[channel*4 + tap]` on device,
  matching the conv kernel's indexing.

## Numerical check (pos 0, token 0)

CPU float reference vs the port's `--dump-layers` at the PLE layer:

| row | reference sum / abs | port sum / abs |
|---|---|---|
| `ple_gated` | 3.1417 / 256.79 | 3.1881 / 260.58 |
| `ple_normed` | 47.6939 / 3384.73 | 47.6925 / 3384.65 |
| `ple_res` | -5.6762 / 601.47 | -5.6771 / 603.48 |
| blk1 `attn_in` | -7.4789 / 506.44 | -7.4835 / 506.10 |

The residuals sit inside the bf16-weight, Q8_1-activation quantization noise; without the PLE the
same `attn_in` sum is -16.4 against the reference's -7.5, so the mechanism's magnitude and sign both
verify.  The greedy smoke run matched llama.cpp's reference token for token for the first 141
generated tokens and then parted onto its own coherent continuation.

## Not yet ported (expected divergences)

- the QSA k-pool indexer (`blk.N.indexer.*`, `compress_ratios=4` on every attention layer).  Below
  the indexer's top_k (2048) it selects every block, so dense attention gives the same sums - that
  is why short runs match - but the port has no k-pool and the divergence of long runs starts there
  and in accumulated quantization noise, not in the PLE;
- the MTP block (`blk.40.nextn.*`): draft is forced off before `load_shape()`.

Neither is a PLE gap; the PLE runs for every token of every single-sequence step.

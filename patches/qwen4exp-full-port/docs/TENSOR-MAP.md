# Qwen4-35B-A3B (`qwen4exp`) tensor map

Source: `unsloth/Qwen4-35B-A3B-GGUF/UD-Q5_K_M`, GGUF v3, 2 shards.
Shard 1 carries 911 tensors; shard 2 carries only `per_layer_token_embd.weight`.
All shapes and types below are read from the file headers (parser: `/tmp/opencode/q4_gguf.py`,
type names per llama.cpp `ggml.h`); full per-tensor dump: `tensor-layout.txt`, machine-readable: `metadata.json`.

## Global tensors

| GGUF | Dims | Type | Notes |
|---|---|---|---|
| `token_embd.weight` | `[2048, 248320]` | Q5_K | token embeddings |
| `output.weight` | `[2048, 248320]` | Q8_0 | not tied, present explicitly |
| `output_hc_norm.weight` | `[8192]` | F32 | final HC norm (= 4 streams x 2048, flat) |
| `output_hc_down.weight` | `[8192, 256]` | Q8_0 | final HC down (low-rank 256) |
| `output_hc_up.weight` | `[256, 8192]` | Q8_0 | final HC up |
| `per_layer_token_embd.weight` | `[128, 160003584]` | Q5_1 | PLE n-gram table, shard 2, 15.36 GB (16 heads x ~10M rows x 128 dims) |

## Per-block tensors (41 blocks)

### Hyper-connection (all 41 blocks)
- `blk.N.hc_attn_norm.weight` `[8192]` F32 - flat `4 x 2048`, gamma pre-folded to `1+w`
- `blk.N.hc_attn_down_inject.weight` `[8192, 260]` Q8_0/Q6_K - rows `0..255` = low-rank down, last 4 = inject
- `blk.N.hc_attn_up.weight` `[256, 8192]` Q6_K/Q8_0 - gate up projection
- same four for `hc_ffn_*`

### Recurrent/GDN blocks (30 blocks: 0-2,4-6,8-10,...,36-38)
- `blk.N.attn_qkv_gate.weight` `[2048, 12288]` Q6_K - combined qkv (8192 rows) + output gate z (4096 rows)
- `blk.N.ssm_conv1d.weight` `[4, 8192]` F32 - depthwise conv, kernel 4
- `blk.N.ssm_beta_alpha.weight` `[2048, 64]` Q8_0 - combined beta (32 rows) + alpha (32 rows)
- `blk.N.ssm_a` `[32]` F32, `blk.N.ssm_dt.bias` `[32]` F32
- `blk.N.ssm_norm.weight` `[128]` F32 - per-head group norm
- `blk.N.ssm_out.weight` `[4096, 2048]` Q8_0 - output projection

### Full attention blocks (11 blocks: 3,7,11,15,19,23,27,31,35,39,40)
- `blk.N.attn_q.weight` `[2048, 8192]` - query (16 x 256) + gate (16 x 256), like Qwen3Next
- `blk.N.attn_k.weight` `[2048, 512]`, `blk.N.attn_v.weight` `[2048, 512]` - 2 KV heads x 256
- `blk.N.attn_output.weight` `[4096, 2048]`
- `blk.N.attn_q_norm.weight` `[256]` F32, `blk.N.attn_k_norm.weight` `[256]` F32
- types: Q6_K or Q8_0 per layer (Unsloth dynamic mix)
- Indexer/QSA (deferred in the first port pass): `indexer.q_proj` `[2048, 512]` BF16,
  `indexer.k_proj` `[2048, 128]` BF16, `indexer.q_norm`/`indexer.k_norm` `[128]` F32

### PLE block (block 1 only, `ple.layers=[1]`)
- `blk.1.ple_key.weight` `[2048, 8192]` BF16
- `blk.1.ple_value.weight` `[2048, 2048]` BF16
- `blk.1.ple_conv1d.weight` `[4, 8192]` F16 (note: F16, not F32)
- `blk.1.ple_norm_key/query/conv.weight` `[8192]` F32
- table side: `per_layer_token_embd.weight` above; hashed 3-gram lookup, 16 heads (`ple.head_offsets` len 16)

### MoE (all 41 blocks)
- `blk.N.ffn_gate_inp.weight` `[2048, 256]` F32 (router), `blk.N.ffn_gate_inp_shexp.weight` `[2048]` F32
- `blk.N.ffn_gate_exps/ffn_up_exps.weight` `[2048, 512, 256]` Q5_K/Q6_K; `ffn_down_exps` `[512, 2048, 256]` Q6_K
- shared expert: `ffn_gate_shexp/up_shexp` `[2048, 512]`, `ffn_down_shexp` `[512, 2048]` Q6_K/Q8_0

### Nextn/MTP head (block 40, which is also a full-attention block)
- `blk.40.nextn.eh_proj.weight` `[4096, 2048]` Q6_K
- `blk.40.nextn.enorm.weight` `[2048]` F32, `blk.40.nextn.hnorm.weight` `[8192]` F32
- `blk.40.nextn.hc_head_norm.weight` `[8192]` F32, `hc_head_down` `[8192, 256]` Q6_K, `hc_head_up` `[256, 8192]` Q6_K

## Geometry / metadata (from shard 1 header)

- `block_count=41` (40 main layers + 1 nextn draft), `nextn_predict_layers=1`
- `embedding_length=2048`, `n_vocab=248320`, `context_length=1048576`
- `attention.head_count=16`, `head_count_kv=2`, `key_length=value_length=256`
- `attention.recurrent_layers`: true for 0-2,4-6,8-10,...,36-38 (30 blocks)
- `attention.compress_ratios`: 4 on 3,7,...,39,40; 0 elsewhere (`indexer.top_k=2048`, 4 heads, key 128)
- `hyper_connection.count=4`, `low_rank=256`
- `expert_count=256`, `expert_used_count=8`, `expert_ff=512`, `shared_ff=512`
- `ple.*`: ngram_size=3, heads_per_ngram=8, conv_kernel=4, eos=248044, image=248056,
  `head_offsets` len 16 (0 .. 150002747), `head_vocab_sizes` ~10,000,xxx each, sum = 160,003,584 rows,
  `layer_multipliers=[23703573157769, 20109073645365, 8052911324071]`
- `rope.dimension_sections=[11,11,10,0]`, `freq_base=1e7`, `layer_norm_rms_epsilon=1e-6`

## Mapping notes for the poly port

- Qwen35 poly expects `attn_norm/post_attention_norm/attn_qkv/attn_gate/ssm_alpha/ssm_beta` naming;
  qwen4exp uses HC norms + combined tensors. Not a rename - a dedicated loader/runtime path.
- Combined tensors must be row-sliced into two `Dev`s, not uploaded whole:
  `attn_qkv_gate` (8192 qkv rows + 4096 gate rows), `ssm_beta_alpha` (32 + 32),
  `hc_*_down_inject` (256 + 4), `attn_q` (4096 query + 4096 gate).
- Full-attention `attn_q` includes the gate (llama.cpp `build_layer_attn` views Qcur_full as query+gate).
- QSA/indexer is deferred: dense full attention is the mathematically superset fallback.
- PLE table (15.36 GB) cannot be memcpy'd into the ~7 GB free host RAM: the port needs mmap'd
  gather from shard 2 (or a documented skip of `blk.1.ple.*` for the first runnable pass).

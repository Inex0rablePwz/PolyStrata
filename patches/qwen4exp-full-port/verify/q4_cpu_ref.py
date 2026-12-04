#!/usr/bin/env python3
"""CPU reference for the qwen4exp port, token 0, straight from the GGUF dumps in /tmp/opencode/q4_dump/.

Reproduces llama.cpp's qwen4exp graph exactly (build_hc_mix / build_hc_combine /
build_layer_attn_linear, delta-net recurrence with a zero initial state, L2-normed q/k,
sigmoid gate, 1/sqrt(128) attention scale) - but WITHOUT the PLE add and without MTP, i.e.
with the semantics the port implements.  Prints the same lines strata-poly's --dump-layers
prints, so the two are directly comparable:

  dump pos=0 blk=0 attn_in  n=2048 sum=... abs=... first=a b c
  dump pos=0 blk=0 attn     n=2048 ...
  dump pos=0 blk=0 ffn_in   n=2048 ...

The port rounds matmul weights through bf16/Q8_1 activations, so match sums to ~1%, not bit for bit.
"""
import numpy as np
import os

D = os.environ.get("Q4DUMP", "/tmp/opencode/q4_dump/")
if not D.endswith("/"):
    D += "/"
N_EMBD, HC, HC_LR = 2048, 4, 256
EPS = 9.999999974752427e-07          # qwen4exp.attention.layer_norm_rms_epsilon
SSM_ARE_PRE_EXP = None               # decided from the file below

def load(name, shape=None, dtype=np.float32):
    a = np.fromfile(D + name, dtype=dtype)
    if shape:
        a = a.reshape(shape)
    return a

def sig(x): return 1.0 / (1.0 + np.exp(-x))
def silu(x): return x * sig(x)

emb12 = load("emb12.f32", (12, N_EMBD))
x0 = emb12[0]

# ---------- hc_mix (attn) for blk 0 ----------
w_norm   = load("blk_0_hc_attn_norm_weight.f32", (HC, N_EMBD))
w_downi  = load("blk_0_hc_attn_down_inject_weight.f32", (HC_LR + HC, HC * N_EMBD))
w_up     = load("blk_0_hc_hc_up" if False else "blk_0_hc_attn_up_weight.f32", (HC * N_EMBD, HC_LR))

def rms_norm_streams(x, w):                       # grouped RMS over each stream, gamma (1+w) folded
    xn = x.reshape(HC, N_EMBD).astype(np.float64)
    ms = (xn * xn).mean(axis=1, keepdims=True)
    xn = xn / np.sqrt(ms + EPS) * w.astype(np.float64)
    return xn

def hc_mix(xn, w_downi, w_up):
    lo_inj = w_downi.astype(np.float64) @ xn.reshape(HC * N_EMBD) / HC
    lo, inject = lo_inj[:HC_LR], lo_inj[HC_LR:]
    gate = (w_up.astype(np.float64) @ silu(lo)).reshape(HC, N_EMBD)
    mixed = (xn * sig(gate)).mean(axis=0)
    return mixed, inject

x0_rep = np.tile(x0, HC)          # the wide residual starts as hc identical copies of the embedding
mixed, inject = hc_mix(rms_norm_streams(x0_rep, w_norm), w_downi, w_up)
def line(name, blk, v):
    v = np.asarray(v)
    print("dump pos=0 blk=%d %-8s n=%d sum=%.6f abs=%.6f first=%.6f %.6f %.6f"
          % (blk, name, len(v), v.sum(), np.abs(v).sum(), v[0], v[1], v[2]))
line("attn_in", 0, mixed)

# ---------- build_layer_attn_linear for blk 0, token 0, state zero ----------
qkvg  = load("blk_0_attn_qkv_gate_weight.f32", (12288, N_EMBD))
wqkv, wz = qkvg[:8192], qkvg[8192:]
qkv   = wqkv.astype(np.float64) @ mixed
z     = wz.astype(np.float64) @ mixed

ba    = load("blk_0_ssm_beta_alpha_weight.f32", (64, N_EMBD))
beta  = sig(ba[:32].astype(np.float64) @ mixed)                  # 32 v-heads
alpha = ba[32:].astype(np.float64) @ mixed
ssm_a = load("blk_0_ssm_a.f32")
dt    = load("blk_0_ssm_dt_bias.f32")
gate  = ssm_a.astype(np.float64) * np.logaddexp(0.0, alpha + dt.astype(np.float64))  # -exp(A_log)*softplus
if np.all(ssm_a > 0):
    gate = -np.exp(ssm_a.astype(np.float64)) * np.logaddexp(0.0, alpha + dt.astype(np.float64))
    print("note: ssm_a stored positive, applied -exp() here")
gdec  = np.exp(gate)                                             # kernel takes expf(g)

conv  = load("blk_0_ssm_conv1d_weight.f32", (8192, 4))
curo  = conv[:, 3].astype(np.float64) * qkv                       # token 0: taps 0..2 are zero state
cv    = silu(curo)
NK, HV, SD = 16, 32, 128
q = cv[:NK * SD].reshape(NK, SD); k = cv[NK * SD:2 * NK * SD].reshape(NK, SD)
v = cv[2 * NK * SD:].reshape(HV, SD)
l2 = lambda t: t / np.sqrt((t * t).sum(-1, keepdims=True) + EPS)
qn, kn = l2(q), l2(k)

out = np.empty((HV, SD))
scale = 1.0 / np.sqrt(SD)
for h in range(HV):
    g = h % NK
    dot = float(qn[g] @ kn[g])
    out[h] = scale * beta[h] * dot * v[h]                         # zero state: kv term vanishes

snorm = load("blk_0_ssm_norm_weight.f32", (SD,)).astype(np.float64)
r = out / np.sqrt((out * out).mean(-1, keepdims=True) + EPS) * snorm * sig(z.reshape(HV, SD))
w_out = load("blk_0_ssm_out_weight.f32", (N_EMBD, HV * SD))
ao = w_out.astype(np.float64) @ r.reshape(HV * SD)
line("attn", 0, ao)

# ---------- hc_combine (attn) ----------
res = x0.astype(np.float64).reshape(1, N_EMBD) * np.ones((HC, 1))
res = res + ao.reshape(1, N_EMBD) * (2.0 * sig(inject))[:, None]

# ---------- hc_mix (ffn) for blk 0 ----------
w_norm  = load("blk_0_hc_ffn_norm_weight.f32", (HC, N_EMBD))
w_downi = load("blk_0_hc_ffn_down_inject_weight.f32", (HC_LR + HC, HC * N_EMBD))
w_up    = load("blk_0_hc_ffn_up_weight.f32", (HC * N_EMBD, HC_LR))
mixed1, inject1 = hc_mix(rms_norm_streams(res.reshape(HC * N_EMBD), w_norm), w_downi, w_up)
line("ffn_in", 0, mixed1)

# ---------- build_layer_ffn for blk 0: softmax router, top-8 of 256, weights renormalized ----------
router  = load("blk_0_ffn_gate_inp_weight.f32", (256, N_EMBD))
logits  = router.astype(np.float64) @ mixed1
probs   = np.exp(logits - logits.max()); probs /= probs.sum()
top8    = np.argsort(-probs)[:8]
w8      = probs[top8] / max(probs[top8].sum(), 6.103515625e-5)
print("top8 experts:", top8.tolist(), "weights:", np.round(w8, 4).tolist())

moe = np.zeros(N_EMBD)
for e, we in zip(top8, w8):
    wu = load("blk_0_ffn_up_exps_e%d.f32" % e, (512, N_EMBD))
    wg = load("blk_0_ffn_gate_exps_e%d.f32" % e, (512, N_EMBD))
    wd = load("blk_0_ffn_down_exps_e%d.f32" % e, (N_EMBD, 512))
    act = silu(wg.astype(np.float64) @ mixed1) * (wu.astype(np.float64) @ mixed1)
    moe += we * (wd.astype(np.float64) @ act)

# shared expert with its own sigmoid gate
ws_g = load("blk_0_ffn_gate_shexp_weight.f32", (512, N_EMBD))
ws_u = load("blk_0_ffn_up_shexp_weight.f32", (512, N_EMBD))
ws_d = load("blk_0_ffn_down_shexp_weight.f32", (N_EMBD, 512))
sh   = load("blk_0_ffn_gate_inp_shexp_weight.f32")
act  = silu(ws_g.astype(np.float64) @ mixed1) * (ws_u.astype(np.float64) @ mixed1)
ffn_out = moe + sig(sh.astype(np.float64) @ mixed1) * (ws_d.astype(np.float64) @ act)
line("ffn", 0, ffn_out)

# ---------- hc_combine (ffn) + blk 1 attn mix ----------
res = res + ffn_out.reshape(1, N_EMBD) * (2.0 * sig(inject1))[:, None]

# ---------- build_ple(il=1) on the 4 streams, token 0 ----------
M64 = (1 << 64) - 1
mult  = [23703573157769, 20109073645365, 8052911324071]
offs  = [0,10000019,20000098,30000201,40000322,50000461,60000602,70000771,80000960,90001183,100001412,110001659,120001912,130002173,140002444,150002747]
vocab = [10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339]
toks  = [3710,369,279,6511,314,9338,30,21134,303,799,11316,13]
eos   = 248044
def ple_idx(i):
    ctx = [toks[i]]; cut = False
    for s in (1, 2):
        pt = toks[i - s] if i - s >= 0 else -1
        ctx.append(eos if cut or pt < 0 or pt == eos else pt)
        cut = cut or pt < 0 or pt == eos
    out = []
    for n in (2, 3):
        mixed = (ctx[0] * mult[0]) & M64
        for j in range(1, n): mixed ^= (ctx[j] * mult[j]) & M64
        for g in range(8):
            h = (n - 2) * 8 + g
            out.append(mixed % vocab[h] + offs[h])
    return out                       # 16 head rows, heads 0..7 = gram2, 8..15 = gram3

ple_rows = load("ple_rows.f32", (192, 128)).astype(np.float64)
idx0 = ple_idx(0)
emb_p = np.concatenate([ple_rows[16 * 0 + h] for h in range(16)])        # token 0's rows, in head order

Wk = load("blk_1_ple_key_weight.f32",   (8192, N_EMBD)).astype(np.float64)
Wv = load("blk_1_ple_value_weight.f32", (N_EMBD, N_EMBD)).astype(np.float64)
nk_ = load("blk_1_ple_norm_key_weight.f32",   (HC, N_EMBD)).astype(np.float64)
nq_ = load("blk_1_ple_norm_query_weight.f32", (HC, N_EMBD)).astype(np.float64)
nc_ = load("blk_1_ple_norm_conv_weight.f32",  (HC, N_EMBD)).astype(np.float64)
pw  = load("blk_1_ple_conv1d_weight.f32", (HC * N_EMBD, 4)).astype(np.float64)  # flat [c][k], c spans hc_dim

def gnorm(x4, w4):   # x4 [4, 2048] rms-norm per stream, scaled
    rms1 = lambda v: v / np.sqrt((v * v).mean() + EPS)
    return np.array([rms1(x4[s]) * w4[s] for s in range(HC)])

key = gnorm((Wk @ emb_p).reshape(HC, N_EMBD), nk_)
hidden4 = res.copy()                                                    # token 0's four distinct streams (llama.cpp passes res_hc)
query = gnorm(hidden4, nq_)
s = np.array([key[st] @ query[st] for st in range(HC)]) / np.sqrt(N_EMBD)
gate = sig(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
value = Wv @ emb_p                                                        # [2048]
gated = np.array([value * gate[st] for st in range(HC)])                  # [4, 2048]
normalized = gnorm(gated, nc_)
conv_t0 = normalized * pw.reshape(HC * N_EMBD, 4)[:, 3].reshape(HC, N_EMBD)  # taps t-9/-6/-3 see zero state
conv_out = silu(conv_t0)
res_ple = hidden4 + gated + conv_out
line("ple_gated", 1, gated.reshape(HC * N_EMBD))
line("ple_normed", 1, normalized.reshape(HC * N_EMBD))
line("ple_res", 1, res_ple.reshape(HC * N_EMBD))

print("PLE token0: |emb_p|=%.4f |gated|/stream=%.4f |conv_out|/stream=%.4f |emb0|=%.4f gate=%s" % (
    np.abs(emb_p).mean(), np.abs(gated).mean(), np.abs(conv_out).mean(), np.abs(res[0]).mean(),
    np.round(gate, 4).tolist()))

w_norm  = load("blk_1_hc_attn_norm_weight.f32", (HC, N_EMBD))
w_downi = load("blk_1_hc_attn_down_inject_weight.f32", (HC_LR + HC, HC * N_EMBD))
w_up    = load("blk_1_hc_attn_up_weight.f32", (HC * N_EMBD, HC_LR))
mixed2, inject2 = hc_mix(rms_norm_streams(res_ple.reshape(HC * N_EMBD), w_norm), w_downi, w_up)
line("attn_in", 1, mixed2)     # WITH PLE - this is what the port should produce at blk1

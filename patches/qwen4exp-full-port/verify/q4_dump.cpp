// q4_dump.cpp - dequantize the tensors the layer-0/1 stage check needs, straight from the GGUF, using
// ggml's own dequantize_row_* functions (the same code llama.cpp runs).  Writes raw f32 files.
#include "ggml.h"
#include "gguf.h"
#include "ggml-quants.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

static int fail = 0;

static void dump_tensor(gguf_context* g, const void* data, const char* name, const char* out_name) {
    const int i = gguf_find_tensor(g, name);
    if (i < 0) { std::fprintf(stderr, "MISSING %s\n", name); fail = 1; return; }
    const ggml_type t = (ggml_type) gguf_get_tensor_type(g, i);
    const size_t off = gguf_get_tensor_offset(g, i);
    const size_t bytes = gguf_get_tensor_size(g, i);   // bytes: convert to elements
    const int64_t n = (int64_t) bytes / ggml_type_size(t) * ggml_blck_size(t);
    const uint8_t* src = (const uint8_t*) data + off;
    std::vector<float> buf((size_t) n);
    switch (t) {
        case GGML_TYPE_F32:  std::memcpy(buf.data(), src, (size_t) n * 4); break;
        case GGML_TYPE_F16:  for (int64_t k = 0; k < n; ++k) buf[k] = ggml_fp16_to_fp32(((const uint16_t*) src)[k]); break;
        case GGML_TYPE_BF16: for (int64_t k = 0; k < n; ++k) { ggml_bf16_t b; b.bits = ((const uint16_t*) src)[k]; buf[k] = ggml_bf16_to_fp32(b); } break;
        case GGML_TYPE_Q8_0: dequantize_row_q8_0((const block_q8_0*) src, buf.data(), n); break;
        case GGML_TYPE_Q5_K: dequantize_row_q5_K((const block_q5_K*) src, buf.data(), n); break;
        case GGML_TYPE_Q6_K: dequantize_row_q6_K((const block_q6_K*) src, buf.data(), n); break;
        default: std::fprintf(stderr, "UNSUPPORTED type %d for %s\n", (int) t, name); fail = 1; return;
    }
    char path[512];
    std::snprintf(path, sizeof path, "/tmp/opencode/q4_dump/%s.f32", out_name);
    FILE* f = std::fopen(path, "wb");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", path); fail = 1; return; }
    std::fwrite(buf.data(), 4, buf.size(), f);
    std::fclose(f);
    std::fprintf(stderr, "dumped %-34s type=%d n=%lld -> %s\n", name, (int) t, (long long) n, path);
}

static void dump_expert(gguf_context* g, const void* data, const char* name, int expert, const char* out_name) {
    const int i = gguf_find_tensor(g, name);
    if (i < 0) { std::fprintf(stderr, "MISSING %s\n", name); fail = 1; return; }
    const ggml_type t = (ggml_type) gguf_get_tensor_type(g, i);
    const size_t bytes = gguf_get_tensor_size(g, i);
    const int64_t n_all = (int64_t) bytes / ggml_type_size(t) * ggml_blck_size(t);
    const int64_t n_e = n_all / 256;                 // expert_count = 256, expert slices are contiguous
    const uint8_t* src = (const uint8_t*) data + gguf_get_tensor_offset(g, i) + (size_t) expert * (bytes / 256);
    std::vector<float> buf((size_t) n_e);
    switch (t) {
        case GGML_TYPE_F32:  std::memcpy(buf.data(), src, (size_t) n_e * 4); break;
        case GGML_TYPE_Q8_0: dequantize_row_q8_0((const block_q8_0*) src, buf.data(), n_e); break;
        case GGML_TYPE_Q5_K: dequantize_row_q5_K((const block_q5_K*) src, buf.data(), n_e); break;
        case GGML_TYPE_Q6_K: dequantize_row_q6_K((const block_q6_K*) src, buf.data(), n_e); break;
        default: std::fprintf(stderr, "UNSUPPORTED type %d for %s\n", (int) t, name); fail = 1; return;
    }
    char path[512];
    std::snprintf(path, sizeof path, "/tmp/opencode/q4_dump/%s.f32", out_name);
    FILE* f = std::fopen(path, "wb");
    std::fwrite(buf.data(), 4, buf.size(), f);
    std::fclose(f);
    std::fprintf(stderr, "dumped %-40s expert=%d n=%lld\n", name, expert, (long long) n_e);
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/home/inex/models/Qwen4-35B-A3B-UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf";
    gguf_init_params p;
    p.no_alloc = true;   // keep the file mapped; gguf_get_data() gives the data section
    p.ctx = NULL;
    gguf_context* g = gguf_init_from_file(path, p);
    if (!g) { std::fprintf(stderr, "cannot open %s\n", path); return 1; }
    // map the file ourselves: the offsets from gguf are relative to the aligned data section
    const int fd = open(path, O_RDONLY);
    const off_t size = lseek(fd, 0, SEEK_END);
    void* mapped = mmap(nullptr, (size_t) size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) { std::fprintf(stderr, "mmap failed\n"); return 2; }
    const size_t align = gguf_get_alignment(g);
    const size_t data_off = gguf_get_data_offset(g);
    const void* data = (const uint8_t*) mapped + (data_off + align - 1) / align * align;

    if (argc > 2 && !std::strcmp(argv[2], "kv")) {   // q4dump <gguf> kv [filter]
        const char* flt = argc > 3 ? argv[3] : "";
        for (uint32_t i = 0; i < gguf_get_n_kv(g); ++i) {
            const char* k = gguf_get_key(g, i);
            if (!*flt || std::strstr(k, flt)) {
                const gguf_type t = gguf_get_kv_type(g, i);
                std::fprintf(stderr, "%s type=%d", k, (int) t);
                const bool arr = t == GGUF_TYPE_ARRAY;
                const int n = arr ? std::min((int) gguf_get_arr_n(g, i), 20) : 1;
                const gguf_type et = arr ? gguf_get_arr_type(g, i) : t;
                const void* ad = arr ? gguf_get_arr_data(g, i) : nullptr;
                for (int j = 0; j < n; ++j) {
                    switch (et) {
                        case GGUF_TYPE_UINT32: std::fprintf(stderr, " %u", arr ? ((const uint32_t*) ad)[j] : gguf_get_val_u32(g, i)); break;
                        case GGUF_TYPE_UINT64: std::fprintf(stderr, " %llu", arr ? (unsigned long long) ((const uint64_t*) ad)[j] : (unsigned long long) gguf_get_val_u64(g, i)); break;
                        case GGUF_TYPE_INT32:  std::fprintf(stderr, " %d", arr ? ((const int32_t*) ad)[j] : gguf_get_val_i32(g, i)); break;
                        case GGUF_TYPE_INT64:  std::fprintf(stderr, " %lld", arr ? (long long) ((const int64_t*) ad)[j] : (long long) gguf_get_val_i64(g, i)); break;
                        case GGUF_TYPE_FLOAT32:std::fprintf(stderr, " %.6f", arr ? ((const float*) ad)[j] : gguf_get_val_f32(g, i)); break;
                        case GGUF_TYPE_FLOAT64:std::fprintf(stderr, " %.6f", arr ? ((const double*) ad)[j] : gguf_get_val_f64(g, i)); break;
                        case GGUF_TYPE_STRING: std::fprintf(stderr, " %s", arr ? gguf_get_arr_str(g, i, j) : gguf_get_val_str(g, i)); break;
                        case GGUF_TYPE_BOOL:   std::fprintf(stderr, " %d", arr ? ((const int8_t*) ad)[j] : gguf_get_val_bool(g, i)); break;
                        default: std::fprintf(stderr, " ?"); break;
                    }
                }
                std::fprintf(stderr, "\n");
            }
        }
        gguf_free(g);
        return 0;
    }

    if (argc > 3 && !std::strcmp(argv[2], "prows")) {   // q4dump <shard2> prows <r1,r2,...> -> ple_rows.f32
        const int ti = gguf_find_tensor(g, "per_layer_token_embd.weight");
        if (ti < 0) { std::fprintf(stderr, "no per_layer table in %s\n", path); return 1; }
        const ggml_type t = (ggml_type) gguf_get_tensor_type(g, ti);
        const size_t off  = gguf_get_tensor_offset(g, ti);
        const int64_t bsz = ggml_blck_size(t), tsz = ggml_type_size(t);
        std::vector<float> out;
        const char* s = argv[3];
        while (*s) {
            char* end;
            const int64_t r = std::strtoll(s, &end, 10);
            s = end; if (*s == ',') ++s;
            const uint8_t* src = (const uint8_t*) data + off + (size_t) (r * 128 / bsz) * tsz;
            float tmp[128];
            if (t == GGML_TYPE_Q5_1) dequantize_row_q5_1((const block_q5_1*) src, tmp, 128);
            else { std::fprintf(stderr, "table type %d unsupported\n", (int) t); return 1; }
            out.insert(out.end(), tmp, tmp + 128);
        }
        FILE* f = std::fopen("/tmp/opencode/q4_dump/ple_rows.f32", "wb");
        std::fwrite(out.data(), 4, out.size(), f);
        std::fclose(f);
        std::fprintf(stderr, "dumped %zu ple rows\n", out.size() / 128);
        gguf_free(g);
        return 0;
    }

    if (argc > 4 && !std::strcmp(argv[2], "experts")) {   // q4dump <gguf> experts <blk> <i1,i2,...>
        const int blk = std::atoi(argv[3]);
        const char* ids = argv[4];
        for (const char* s = ids; *s; ) {
            const int e = std::atoi(s);
            while (*s && *s != ',') ++s;
            if (*s == ',') ++s;
            for (const char* suf : {"ffn_up_exps", "ffn_gate_exps", "ffn_down_exps"}) {
                const std::string n = "blk." + std::to_string(blk) + "." + suf + ".weight";
                std::string o = "blk_" + std::to_string(blk) + "_" + suf + "_e" + std::to_string(e);
                dump_expert(g, data, n.c_str(), e, o.c_str());
            }
        }
        gguf_free(g);
        std::fprintf(stderr, fail ? "FAILED\n" : "OK\n");
        return fail;
    }
    std::fprintf(stderr, "tensors=%zu kv=%zu\n", gguf_get_n_tensors(g), gguf_get_n_kv(g));

    // the prompt's twelve embeddings, row by row
    {
        const char* ename = "token_embd.weight";
        const int i = gguf_find_tensor(g, ename);
        const ggml_type t = (ggml_type) gguf_get_tensor_type(g, i);
        const int ek = gguf_find_key(g, "qwen4exp.embedding_length");
        const int64_t n_embd = gguf_get_kv_type(g, ek) == GGUF_TYPE_UINT32 || gguf_get_kv_type(g, ek) == GGUF_TYPE_INT32
                                   ? (int64_t) gguf_get_val_u32(g, ek)
                                   : (int64_t) gguf_get_val_f64(g, ek);
        const size_t row_bytes = ggml_row_size(t, n_embd);
        const uint8_t* base = (const uint8_t*) data + gguf_get_tensor_offset(g, i);
        const int32_t ids[] = {3710, 369, 279, 6511, 314, 9338, 30, 21134, 303, 799, 11316, 13};
        std::vector<float> out(12 * n_embd);
        for (int r = 0; r < 12; ++r) {
            const uint8_t* row = base + (size_t) ids[r] * row_bytes;
            float* dst = out.data() + (size_t) r * n_embd;
            switch (t) {
                case GGML_TYPE_Q5_K: dequantize_row_q5_K((const block_q5_K*) row, dst, n_embd); break;
                case GGML_TYPE_Q6_K: dequantize_row_q6_K((const block_q6_K*) row, dst, n_embd); break;
                case GGML_TYPE_Q8_0: dequantize_row_q8_0((const block_q8_0*) row, dst, n_embd); break;
                case GGML_TYPE_F32:  std::memcpy(dst, row, (size_t) n_embd * 4); break;
                default: std::fprintf(stderr, "embed type %d unsupported\n", (int) t); return 2;
            }
        }
        FILE* f = std::fopen("/tmp/opencode/q4_dump/emb12.f32", "wb");
        std::fwrite(out.data(), 4, out.size(), f);
        std::fclose(f);
        std::fprintf(stderr, "dumped emb12 type=%d n_embd=%lld\n", (int) t, (long long) n_embd);
    }

    for (const char* blk : {"blk.0.", "blk.1."})
        for (const char* suf : {"hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight",
                                "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight"}) {
            std::string n = std::string(blk) + suf, o = n;
            for (auto& c : o) if (c == '.') c = '_';
            dump_tensor(g, data, n.c_str(), o.c_str());
        }
    for (const char* suf : {"ple_key.weight", "ple_value.weight", "ple_norm_key.weight",
                            "ple_norm_query.weight", "ple_norm_conv.weight", "ple_conv1d.weight"}) {
        std::string n = std::string("blk.1.") + suf, o = n;
        for (auto& c : o) if (c == '.') c = '_';
        dump_tensor(g, data, n.c_str(), o.c_str());
    }
    for (const char* n : {"blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight", "blk.0.ssm_conv1d.weight",
                          "blk.0.ssm_dt.bias", "blk.0.ssm_a", "blk.0.ssm_norm.weight", "blk.0.ssm_out.weight",
                          "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_inp_shexp.weight",
                          "blk.0.ffn_up_shexp.weight", "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_down_shexp.weight"}) {
        std::string o = n;
        for (auto& c : o) if (c == '.') c = '_';
        dump_tensor(g, data, n, o.c_str());
    }
    gguf_free(g);
    std::fprintf(stderr, fail ? "FAILED\n" : "OK\n");
    return fail;
}

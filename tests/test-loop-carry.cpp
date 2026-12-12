// Spike for generalizing the looped transform: can Loop4-HC's cross-pass carry be built out of the ggml
// ops llama.cpp already has, with no new storage and no runtime gather?
//
// The math, the parameter names and their shapes come from the community adapter's reference code:
//   Loop4-HC-v3.0-Qwen4-35B-A3B/loop4hc/modules.py   (DepthAttnResWorkspaceEntry, DepthAttnResCrossPassMixer)
//   loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors (workspace_entry.*, cross_pass_mixers.*)
//
// Tensors are laid out the way a GGUF stores them (torch dimensions reversed). The graph reads the per-stream
// q/k projections one stream at a time, out of views of a {[width], [query], [streams]} tensor; the reference
// reads the same weights folded into one block-diagonal matrix and does the einsum at once. Both agreeing is
// what says the views land on the right stream. Pass / remaining-pass conditioning is resolved by views at graph
// build time, because a slot's pass index comes from the loop geometry; the adapter clamps out-of-range indices,
// which is what lets one file serve several pass counts.
//
// Checked:
//   1. every stage of the carry (query, keys, logits, softmax, blend, mixer, gates) matches a direct
//      transcription of modules.py, for random weights and a pass index past the end of the tables;
//   2. the adapter's Step-0 property: with zero-initialized gates the carry returns its input exactly;
//   3. one candidate means softmax weight 1, so the blend adds nothing;
//   4. an entry and the mixers that follow it can be chained in one graph, the earlier states being plain
//      tensor links -> the carry needs no store of its own and no runtime gather.

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static constexpr int   HC   = 2;         // hyper-connection streams
static constexpr int   HID  = 4;         // hidden size per stream
static constexpr int   S    = HC * HID;  // one flattened state
static constexpr int   QDIM = 2;         // query_dim
static constexpr int   RANK = 3;         // entry_rank / mixer_rank
static constexpr int   MEP  = 3;         // rows of every pass-conditioned table
static constexpr int   NT   = 3;         // tokens
static constexpr float EPS  = 1e-6f;

enum gate_mode { GATES_RANDOM, GATES_ZERO, GATES_ENTRY_MIX_ZERO, GATES_MIXER_GAMMA_ZERO };

static int n_failed = 0;

static void fail(const std::string & what) {
    printf("  FAIL %s\n", what.c_str());
    ++n_failed;
}

static int clamp_slot(int idx, int n) {
    return n <= 0 ? 0 : std::max(0, std::min(idx, n - 1));
}

// state layout {HID, HC, NT}, HID fastest: the host order used on both sides
static size_t si(int d, int h, int t) {
    return (size_t) d + h * HID + t * HID * HC;
}

struct rng {
    uint32_t s = 12345;

    float next() {
        s = s * 1664525u + 1013904223u;
        return ((int) (s >> 8) % 2000) / 1000.0f - 1.0f;
    }
};

// ------------------------------------------------------------------ parameters

struct params {
    std::vector<float> q_proj, k_proj;                // {HID, QDIM, HC} one projection per stream, as a GGUF stores them
    std::vector<float> q_fold, k_fold;                // {S, HC*QDIM}   the same weights folded block-diagonal, what the reference reads
    std::vector<float> q_pass, q_rem;                 // {QDIM, HC, MEP}
    std::vector<float> anchor_bias, self_bias;        // {HC}
    std::vector<float> slot_bias;                     // {HC, MEP}
    std::vector<float> w_ns, w_na, w_mix;             // {HID, HC}
    std::vector<float> entry_a, entry_b;              // {2S, RANK}, {RANK, S}
    std::vector<float> mix_a, mix_b;                  // {S, RANK},  {RANK, S}
    std::vector<float> g_open_b, g_open_p, g_open_r;  // {HID, HC}, {HID, HC, MEP} x2
    std::vector<float> g_mix_b, g_mix_p, g_mix_r;
    std::vector<float> g_state_b, g_state_p, g_state_r;
    std::vector<float> gamma_b, gamma_p, gamma_r;
    std::vector<float> ones;

    ggml_tensor *L_q_proj, *L_k_proj, *L_q_pass, *L_q_rem;
    ggml_tensor *L_anchor_bias, *L_self_bias, *L_slot_bias;
    ggml_tensor *L_w_ns, *L_w_na, *L_w_mix;
    ggml_tensor *L_entry_a, *L_entry_b, *L_mix_a, *L_mix_b;
    ggml_tensor *L_g_open_b, *L_g_open_p, *L_g_open_r;
    ggml_tensor *L_g_mix_b, *L_g_mix_p, *L_g_mix_r;
    ggml_tensor *L_g_state_b, *L_g_state_p, *L_g_state_r;
    ggml_tensor *L_gamma_b, *L_gamma_p, *L_gamma_r;
    ggml_tensor *L_ones;

    void init(gate_mode mode) {
        rng  r;
        auto rnd = [&](std::vector<float> & v, size_t n, float scale) {
            v.resize(n);
            for (auto & x : v) {
                x = r.next() * scale;
            }
        };

        rnd(q_proj, (size_t) HID * QDIM * HC, 1.0f / sqrtf((float) HID));
        rnd(k_proj, (size_t) HID * QDIM * HC, 1.0f / sqrtf((float) HID));

        // the reference does the per-stream einsum with one block-diagonal matrix: the same weights in another
        // layout, so its agreeing with a graph that reads one stream at a time says the views pick the right one
        q_fold.assign((size_t) S * HC * QDIM, 0.0f);
        k_fold.assign((size_t) S * HC * QDIM, 0.0f);
        for (int h = 0; h < HC; ++h) {
            for (int e = 0; e < QDIM; ++e) {
                for (int d = 0; d < HID; ++d) {
                    const size_t per = (size_t) d + (size_t) e * HID + (size_t) h * HID * QDIM;
                    q_fold[(size_t) (h * QDIM + e) * S + h * HID + d] = q_proj[per];
                    k_fold[(size_t) (h * QDIM + e) * S + h * HID + d] = k_proj[per];
                }
            }
        }
        rnd(q_pass, (size_t) HC * QDIM * MEP, 0.3f);
        rnd(q_rem, (size_t) HC * QDIM * MEP, 0.3f);
        rnd(anchor_bias, HC, 0.5f);
        rnd(self_bias, HC, 0.5f);
        rnd(slot_bias, (size_t) HC * MEP, 0.5f);
        rnd(w_ns, (size_t) HID * HC, 0.2f);
        rnd(w_na, (size_t) HID * HC, 0.2f);
        rnd(w_mix, (size_t) HID * HC, 0.2f);
        rnd(entry_a, (size_t) 2 * S * RANK, 0.3f);
        rnd(entry_b, (size_t) RANK * S, 0.3f);
        rnd(mix_a, (size_t) S * RANK, 0.3f);
        rnd(mix_b, (size_t) RANK * S, 0.3f);

        const size_t nb = (size_t) HID * HC, np = (size_t) HID * HC * MEP;
        for (auto * v : { &g_open_b, &g_mix_b, &g_state_b, &gamma_b }) {
            v->assign(nb, 0.0f);
        }
        for (auto * v : { &g_open_p, &g_open_r, &g_mix_p, &g_mix_r, &g_state_p, &g_state_r, &gamma_p, &gamma_r }) {
            v->assign(np, 0.0f);
        }
        if (mode != GATES_ZERO) {
            for (auto * v : { &g_open_b, &g_mix_b, &g_state_b, &gamma_b, &g_open_p, &g_open_r, &g_mix_p, &g_mix_r,
                              &g_state_p, &g_state_r, &gamma_p, &gamma_r }) {
                for (auto & x : *v) {
                    x = r.next() * 0.5f;
                }
            }
        }
        if (mode == GATES_ENTRY_MIX_ZERO) {
            for (auto * v : { &g_mix_b, &g_mix_p, &g_mix_r }) {
                std::fill(v->begin(), v->end(), 0.0f);
            }
        }
        if (mode == GATES_MIXER_GAMMA_ZERO) {
            for (auto * v : { &gamma_b, &gamma_p, &gamma_r }) {
                std::fill(v->begin(), v->end(), 0.0f);
            }
        }
        ones.assign((size_t) HID * HC, 1.0f);
    }

    static ggml_tensor * named(ggml_tensor * t, const char * name) {
        ggml_set_name(t, name);
        return t;
    }

    // the leaves carry the shapes a GGUF would give them, so the views and matmuls below are the real ones
    static ggml_tensor * leaf1(ggml_context * ctx, const char * name, int64_t n0) {
        return named(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0), name);
    }

    static ggml_tensor * leaf2(ggml_context * ctx, const char * name, int64_t n0, int64_t n1) {
        return named(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1), name);
    }

    static ggml_tensor * leaf3(ggml_context * ctx, const char * name, int64_t n0, int64_t n1, int64_t n2) {
        return named(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2), name);
    }

    void create(ggml_context * ctx) {
        L_q_proj      = leaf3(ctx, "blk.12.loop_entry_q_proj", HID, QDIM, HC);
        L_k_proj      = leaf3(ctx, "blk.12.loop_entry_k_proj", HID, QDIM, HC);
        L_q_pass      = leaf3(ctx, "blk.12.loop_entry_q_pass_emb", QDIM, HC, MEP);
        L_q_rem       = leaf3(ctx, "blk.12.loop_entry_q_rem_emb", QDIM, HC, MEP);
        L_anchor_bias = leaf1(ctx, "blk.12.loop_entry_anchor_logit_bias", HC);
        L_self_bias   = leaf1(ctx, "blk.15.loop_self_logit_bias", HC);
        L_slot_bias   = leaf2(ctx, "blk.15.loop_slot_bias", HC, MEP);
        L_w_ns        = leaf2(ctx, "workspace_entry.norm_s.weight", HID, HC);
        L_w_na        = leaf2(ctx, "workspace_entry.norm_a.weight", HID, HC);
        L_w_mix       = leaf2(ctx, "cross_pass_mixers.norm.weight", HID, HC);
        L_entry_a     = leaf2(ctx, "workspace_entry.entry_a", 2 * S, RANK);
        L_entry_b     = leaf2(ctx, "workspace_entry.entry_b", RANK, S);
        L_mix_a       = leaf2(ctx, "cross_pass_mixers.mix_a", S, RANK);
        L_mix_b       = leaf2(ctx, "cross_pass_mixers.mix_b", RANK, S);
        L_g_open_b    = leaf2(ctx, "workspace_entry.g_open_base", HID, HC);
        L_g_open_p    = leaf3(ctx, "workspace_entry.g_open_pass", HID, HC, MEP);
        L_g_open_r    = leaf3(ctx, "workspace_entry.g_open_rem", HID, HC, MEP);
        L_g_mix_b     = leaf2(ctx, "workspace_entry.g_mix_base", HID, HC);
        L_g_mix_p     = leaf3(ctx, "workspace_entry.g_mix_pass", HID, HC, MEP);
        L_g_mix_r     = leaf3(ctx, "workspace_entry.g_mix_rem", HID, HC, MEP);
        L_g_state_b   = leaf2(ctx, "cross_pass_mixers.g_state_base", HID, HC);
        L_g_state_p   = leaf3(ctx, "cross_pass_mixers.g_state_pass", HID, HC, MEP);
        L_g_state_r   = leaf3(ctx, "cross_pass_mixers.g_state_rem", HID, HC, MEP);
        L_gamma_b     = leaf2(ctx, "cross_pass_mixers.gamma_base", HID, HC);
        L_gamma_p     = leaf3(ctx, "cross_pass_mixers.gamma_pass", HID, HC, MEP);
        L_gamma_r     = leaf3(ctx, "cross_pass_mixers.gamma_rem", HID, HC, MEP);
        L_ones        = leaf2(ctx, "carry.ones", HID, HC);
    }

    std::vector<std::pair<ggml_tensor *, const std::vector<float> *>> uploads() {
        return {
            {L_q_proj,       &q_proj     },
            { L_k_proj,      &k_proj     },
            { L_q_pass,      &q_pass     },
            { L_q_rem,       &q_rem      },
            { L_anchor_bias, &anchor_bias},
            { L_self_bias,   &self_bias  },
            { L_slot_bias,   &slot_bias  },
            { L_w_ns,        &w_ns       },
            { L_w_na,        &w_na       },
            { L_w_mix,       &w_mix      },
            { L_entry_a,     &entry_a    },
            { L_entry_b,     &entry_b    },
            { L_mix_a,       &mix_a      },
            { L_mix_b,       &mix_b      },
            { L_g_open_b,    &g_open_b   },
            { L_g_open_p,    &g_open_p   },
            { L_g_open_r,    &g_open_r   },
            { L_g_mix_b,     &g_mix_b    },
            { L_g_mix_p,     &g_mix_p    },
            { L_g_mix_r,     &g_mix_r    },
            { L_g_state_b,   &g_state_b  },
            { L_g_state_p,   &g_state_p  },
            { L_g_state_r,   &g_state_r  },
            { L_gamma_b,     &gamma_b    },
            { L_gamma_p,     &gamma_p    },
            { L_gamma_r,     &gamma_r    },
            { L_ones,        &ones       },
        };
    }
};

// ------------------------------------------------------------------ reference: modules.py, transcribed

static std::vector<float> rmsnorm_ref(const std::vector<float> & x) {
    std::vector<float> out(x.size());
    for (int t = 0; t < NT; ++t) {
        for (int h = 0; h < HC; ++h) {
            float m = 0.0f;
            for (int d = 0; d < HID; ++d) {
                m += x[si(d, h, t)] * x[si(d, h, t)];
            }
            const float inv = 1.0f / sqrtf(m / HID + EPS);
            for (int d = 0; d < HID; ++d) {
                out[si(d, h, t)] = x[si(d, h, t)] * inv;
            }
        }
    }
    return out;
}

static std::vector<float> rms_match_ref(const std::vector<float> & src, const std::vector<float> & ref) {
    std::vector<float> out(src.size());
    for (int t = 0; t < NT; ++t) {
        for (int h = 0; h < HC; ++h) {
            float ms = 0.0f, mr = 0.0f;
            for (int d = 0; d < HID; ++d) {
                ms += src[si(d, h, t)] * src[si(d, h, t)];
                mr += ref[si(d, h, t)] * ref[si(d, h, t)];
            }
            const float scale = sqrtf(mr / HID + EPS) / sqrtf(ms / HID + EPS);
            for (int d = 0; d < HID; ++d) {
                out[si(d, h, t)] = src[si(d, h, t)] * scale;
            }
        }
    }
    return out;
}

static std::vector<float> grouped_norm_ref(const std::vector<float> & x, const std::vector<float> & w) {
    const std::vector<float> n = rmsnorm_ref(x);
    std::vector<float>       out(n.size());
    for (size_t i = 0; i < n.size(); ++i) {
        out[i] = n[i] * (1.0f + w[i % ((size_t) HID * HC)]);
    }
    return out;
}

// the block-diagonal fold does the per-stream einsum: {S, HC*QDIM} x {S, NT} -> {HC*QDIM, NT}
static std::vector<float> proj_ref(const std::vector<float> & W, const std::vector<float> & x) {
    std::vector<float> out((size_t) HC * QDIM * NT, 0.0f);
    for (int t = 0; t < NT; ++t) {
        for (int o = 0; o < HC * QDIM; ++o) {
            float s = 0.0f;
            for (int i = 0; i < S; ++i) {
                s += W[(size_t) o * S + i] * x[(size_t) i + (size_t) t * S];
            }
            out[(size_t) o + (size_t) t * HC * QDIM] = s;
        }
    }
    return out;
}

static std::vector<float> q_ref(const params & p, const std::vector<float> & from, int pi, int ri) {
    std::vector<float> q = proj_ref(p.q_fold, rmsnorm_ref(from));
    for (int t = 0; t < NT; ++t) {
        for (int h = 0; h < HC; ++h) {
            for (int e = 0; e < QDIM; ++e) {
                const size_t at = (size_t) e + h * QDIM + (size_t) t * HC * QDIM;
                q[at] += p.q_pass[(size_t) e + h * QDIM + clamp_slot(pi, MEP) * HC * QDIM] +
                         p.q_rem[(size_t) e + h * QDIM + clamp_slot(ri, MEP) * HC * QDIM];
            }
        }
    }
    return q;
}

// per-stream, per-token logits over the candidate states, in the {K, HC, NT} order the graph uses
static std::vector<float> logits_ref(const params &                          p,
                                     const std::vector<float> &              from,
                                     const std::vector<std::vector<float>> & cands,
                                     const std::vector<float> &              bias_first,
                                     int                                     pi,
                                     int                                     ri) {
    const int K = (int) cands.size();

    const std::vector<float> q = q_ref(p, from, pi, ri);

    std::vector<float> logits((size_t) K * HC * NT, 0.0f);
    for (int k = 0; k < K; ++k) {
        const std::vector<float> kv = proj_ref(p.k_fold, rmsnorm_ref(cands[k]));
        for (int t = 0; t < NT; ++t) {
            for (int h = 0; h < HC; ++h) {
                float s = 0.0f;
                for (int e = 0; e < QDIM; ++e) {
                    const size_t at = (size_t) e + h * QDIM + (size_t) t * HC * QDIM;
                    s += q[at] * kv[at];
                }
                const float bias = k == 0 ? bias_first[h] : p.slot_bias[(size_t) h + clamp_slot(k - 1, MEP) * HC];
                logits[(size_t) k + h * K + (size_t) t * K * HC] = s / sqrtf((float) QDIM) + bias;
            }
        }
    }
    return logits;
}

// the rows [o0, o0+QDIM) of a {HC*QDIM, NT} projection, in the {QDIM, NT} order one stream's matmul writes
static std::vector<float> proj_stream(const std::vector<float> & m, int o0) {
    std::vector<float> out((size_t) QDIM * NT);
    for (int t = 0; t < NT; ++t) {
        for (int e = 0; e < QDIM; ++e) {
            out[(size_t) e + (size_t) t * QDIM] = m[(size_t) (o0 + e) + (size_t) t * HC * QDIM];
        }
    }
    return out;
}

// one stream's share of a {K, HC, NT} softmax, in the {K, NT} order that stream's softmax is built in
static std::vector<float> alpha_stream(const std::vector<float> & alpha, int K, int h) {
    std::vector<float> out((size_t) K * NT);
    for (int t = 0; t < NT; ++t) {
        for (int k = 0; k < K; ++k) {
            out[(size_t) k + (size_t) t * K] = alpha[(size_t) k + h * K + (size_t) t * K * HC];
        }
    }
    return out;
}

static std::vector<float> alpha_ref(const std::vector<float> & logits, int K) {
    std::vector<float> alpha(logits.size());
    for (int t = 0; t < NT; ++t) {
        for (int h = 0; h < HC; ++h) {
            float mx = -1e30f;
            for (int k = 0; k < K; ++k) {
                mx = std::max(mx, logits[(size_t) k + h * K + (size_t) t * K * HC]);
            }
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += expf(logits[(size_t) k + h * K + (size_t) t * K * HC] - mx);
            }
            for (int k = 0; k < K; ++k) {
                alpha[(size_t) k + h * K + (size_t) t * K * HC] =
                    expf(logits[(size_t) k + h * K + (size_t) t * K * HC] - mx) / sum;
            }
        }
    }
    return alpha;
}

static std::vector<float> blend_ref(const std::vector<float> &              alpha,
                                    const std::vector<std::vector<float>> & cands,
                                    int                                     K) {
    std::vector<float> out((size_t) S * NT, 0.0f);
    for (int t = 0; t < NT; ++t) {
        for (int h = 0; h < HC; ++h) {
            for (int k = 0; k < K; ++k) {
                const float a = alpha[(size_t) k + h * K + (size_t) t * K * HC];
                for (int d = 0; d < HID; ++d) {
                    out[si(d, h, t)] += a * cands[k][si(d, h, t)];
                }
            }
        }
    }
    return out;
}

static std::vector<float> cat_ref(const std::vector<std::vector<float>> & ins) {
    std::vector<float> cat((size_t) S * NT * ins.size());
    for (size_t c = 0; c < ins.size(); ++c) {
        for (int t = 0; t < NT; ++t) {
            for (int i = 0; i < S; ++i) {
                cat[(size_t) c * S + i + (size_t) t * S * ins.size()] = ins[c][(size_t) i + (size_t) t * S];
            }
        }
    }
    return cat;
}

static std::vector<float> lowrank_tmp_ref(const std::vector<float> & A, const std::vector<float> & cat) {
    const int          in = S * (int) (cat.size() / ((size_t) S * NT));
    std::vector<float> tmp((size_t) RANK * NT, 0.0f);
    for (int t = 0; t < NT; ++t) {
        for (int o = 0; o < RANK; ++o) {
            for (int i = 0; i < in; ++i) {
                tmp[(size_t) o + (size_t) t * RANK] += A[(size_t) o * in + i] * cat[(size_t) i + (size_t) t * in];
            }
        }
    }
    return tmp;
}

static std::vector<float> lowrank_out_ref(const std::vector<float> & B, const std::vector<float> & tmp) {
    std::vector<float> out((size_t) S * NT, 0.0f);
    for (int t = 0; t < NT; ++t) {
        for (int j = 0; j < S; ++j) {
            for (int o = 0; o < RANK; ++o) {
                out[(size_t) j + (size_t) t * S] += B[(size_t) j * RANK + o] * tmp[(size_t) o + (size_t) t * RANK];
            }
        }
    }
    return out;
}

// A {in, RANK}, B {RANK, S}: out = B . (A . concat(ins)) per token
static std::vector<float> lowrank_ref(const std::vector<float> &              A,
                                      const std::vector<float> &              B,
                                      const std::vector<std::vector<float>> & ins) {
    const int          in = S * (int) ins.size();
    std::vector<float> out((size_t) S * NT, 0.0f);
    for (int t = 0; t < NT; ++t) {
        std::vector<float> cat((size_t) in);
        for (size_t c = 0; c < ins.size(); ++c) {
            for (int i = 0; i < S; ++i) {
                cat[(size_t) c * S + i] = ins[c][(size_t) i + (size_t) t * S];
            }
        }
        std::vector<float> tmp(RANK, 0.0f);
        for (int o = 0; o < RANK; ++o) {
            for (int i = 0; i < in; ++i) {
                tmp[o] += A[(size_t) o * in + i] * cat[i];
            }
        }
        for (int j = 0; j < S; ++j) {
            float s = 0.0f;
            for (int o = 0; o < RANK; ++o) {
                s += B[(size_t) j * RANK + o] * tmp[o];
            }
            out[(size_t) j + (size_t) t * S] = s;
        }
    }
    return out;
}

static std::vector<float> gate_ref(const std::vector<float> & b,
                                   const std::vector<float> & ps,
                                   const std::vector<float> & rm,
                                   int                        pi,
                                   int                        ri) {
    std::vector<float> g((size_t) S * NT);
    for (int t = 0; t < NT; ++t) {
        for (int i = 0; i < S; ++i) {
            g[(size_t) i + (size_t) t * S] =
                tanhf(b[i] + ps[(size_t) i + clamp_slot(pi, MEP) * S] + rm[(size_t) i + clamp_slot(ri, MEP) * S]);
        }
    }
    return g;
}

static std::vector<float> mix_ref(const std::vector<float> & x,
                                  const std::vector<float> & m,
                                  const std::vector<float> & dm,
                                  const std::vector<float> & g_state,
                                  const std::vector<float> & gamma) {
    std::vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        out[i] = x[i] + g_state[i] * (m[i] - x[i]) + gamma[i] * dm[i];
    }
    return out;
}

// the candidate list the carry attends over: the raw anchor / state, then the RMS-matched earlier passes
static std::vector<std::vector<float>> candidates_ref(const std::vector<float> &              first,
                                                      const std::vector<std::vector<float>> & rest) {
    std::vector<std::vector<float>> cands = { first };
    for (const auto & s : rest) {
        cands.push_back(rms_match_ref(s, first));
    }
    return cands;
}

static std::vector<float> entry_ref(const params &                          p,
                                    const std::vector<float> &              anchor,
                                    const std::vector<std::vector<float>> & cands,
                                    int                                     pi,
                                    int                                     ri) {
    const std::vector<float> st = blend_ref(
        alpha_ref(logits_ref(p, anchor, cands, p.anchor_bias, pi, ri), (int) cands.size()), cands, (int) cands.size());
    const std::vector<float> ns            = grouped_norm_ref(st, p.w_ns);
    const std::vector<float> na            = grouped_norm_ref(anchor, p.w_na);
    const std::vector<float> delta         = lowrank_ref(p.entry_a, p.entry_b, { ns, na });
    const std::vector<float> delta_matched = rms_match_ref(delta, anchor);
    const std::vector<float> g_open        = gate_ref(p.g_open_b, p.g_open_p, p.g_open_r, pi, ri);
    const std::vector<float> g_mix         = gate_ref(p.g_mix_b, p.g_mix_p, p.g_mix_r, pi, ri);
    return mix_ref(anchor, st, delta_matched, g_open, g_mix);
}

static std::vector<float> mixer_ref(const params &                          p,
                                    const std::vector<float> &              x,
                                    const std::vector<std::vector<float>> & cands,
                                    int                                     pi,
                                    int                                     ri) {
    const std::vector<float> mt = blend_ref(alpha_ref(logits_ref(p, x, cands, p.self_bias, pi, ri), (int) cands.size()),
                                            cands, (int) cands.size());
    const std::vector<float> nrm           = grouped_norm_ref(mt, p.w_mix);
    const std::vector<float> delta         = lowrank_ref(p.mix_a, p.mix_b, { nrm });
    const std::vector<float> delta_matched = rms_match_ref(delta, x);
    const std::vector<float> g_state       = gate_ref(p.g_state_b, p.g_state_p, p.g_state_r, pi, ri);
    const std::vector<float> gamma         = gate_ref(p.gamma_b, p.gamma_p, p.gamma_r, pi, ri);
    return mix_ref(x, mt, delta_matched, g_state, gamma);
}

// ------------------------------------------------------------------ the ggml side

// a stable buffer for copies of intermediates: the graph's own buffers may be reused between nodes, so
// reading a node straight back after compute is not reliable
struct probe_bag {
    ggml_backend_t        be  = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    size_t                off = 0;

    std::vector<ggml_tensor *>                         copies;  // the copy nodes, to be added to the graph
    std::vector<std::pair<std::string, ggml_tensor *>> dst;     // where they landed, to be read back

    ggml_tensor * take(ggml_context * ctx, ggml_tensor * src, const char * name) {
        if (!buf) {
            buf = ggml_backend_alloc_buffer(be, 256 * 1024);
        }
        ggml_tensor * p = ggml_new_tensor(ctx, GGML_TYPE_F32, ggml_n_dims(src), src->ne);
        ggml_set_name(p, "probe");

        off = (off + 63) & ~(size_t) 63;
        ggml_backend_tensor_alloc(buf, p, (char *) ggml_backend_buffer_get_base(buf) + off);
        off += ggml_nbytes(src);

        copies.push_back(ggml_cpy(ctx, src, p));
        dst.emplace_back(name, p);
        return p;
    }

    void free_all() {
        ggml_backend_buffer_free(buf);
        buf = nullptr;
    }
};

struct builder {
    ggml_context * ctx;
    params &       p;
    probe_bag *    probes = nullptr;

    builder(ggml_context * ctx, params & p, probe_bag * probes) : ctx(ctx), p(p), probes(probes) {}

    void probe(ggml_tensor * t, const char * name) {
        if (probes) {
            probes->take(ctx, t, name);
        }
    }

    static ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x) { return ggml_rms_norm(ctx, x, EPS); }

    // the per-(token, stream) RMS of x: {HID, HC, NT} -> {1, HC, NT}
    ggml_tensor * rms_val(ggml_context * ctx, ggml_tensor * x) {
        return ggml_sqrt(ctx, ggml_scale(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, x, x)), 1.0f / HID));
    }

    ggml_tensor * rms_match(ggml_context * ctx, ggml_tensor * src, ggml_tensor * ref) {
        return ggml_mul(ctx, rms_norm(ctx, src), rms_val(ctx, ref));
    }

    // GroupedOnePlusRMSNorm: rmsnorm with the zero-centered weight (1 + w)
    ggml_tensor * grouped_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w) {
        return ggml_mul(ctx, rms_norm(ctx, x), ggml_add(ctx, w, p.L_ones));
    }

    // tanh(base + pass[pi] + rem[ri]) -> {HID, HC, 1}, broadcast over tokens by the caller
    ggml_tensor * gate(ggml_context * ctx, ggml_tensor * b, ggml_tensor * ps, ggml_tensor * rm, int pi, int ri) {
        const size_t  n = (size_t) HID * HC;
        ggml_tensor * g = ggml_add(ctx, b,
                                   ggml_view_3d(ctx, ps, HID, HC, 1, ps->nb[1], ps->nb[2],
                                                (int64_t) (clamp_slot(pi, MEP) * n * sizeof(float))));
        g               = ggml_add(ctx, g,
                                   ggml_view_3d(ctx, rm, HID, HC, 1, rm->nb[1], rm->nb[2],
                                                (int64_t) (clamp_slot(ri, MEP) * n * sizeof(float))));
        return ggml_tanh(ctx, g);
    }

    // attention over the candidate states, one stream at a time the way the model does it: the stream's query
    // reads every candidate's key, one softmax per stream and token picks how much of each pass to keep, and the
    // streams are concatenated back into the {HID, HC, NT} state
    ggml_tensor * blend(ggml_context *                     ctx,
                        ggml_tensor *                      from,
                        const std::vector<ggml_tensor *> & cands,
                        ggml_tensor *                      bias_first,
                        int                                pi,
                        int                                ri) {
        const int K = (int) cands.size();

        ggml_tensor * out = nullptr;

        for (int h = 0; h < HC; ++h) {
            const bool probe_h = h == HC - 1;  // one stream is enough to say the views land on it

            ggml_tensor * q = ggml_mul_mat(ctx,
                                           ggml_view_2d(ctx, p.L_q_proj, HID, QDIM, p.L_q_proj->nb[1],
                                                        h * p.L_q_proj->nb[2]),
                                           rms_norm(ctx, ggml_view_2d(ctx, from, HID, NT, from->nb[2], h * from->nb[1])));
            q = ggml_add(ctx, q,
                         ggml_add(ctx,
                                  ggml_view_2d(ctx, p.L_q_pass, QDIM, 1, p.L_q_pass->nb[1],
                                               h * p.L_q_pass->nb[1] + clamp_slot(pi, MEP) * p.L_q_pass->nb[2]),
                                  ggml_view_2d(ctx, p.L_q_rem, QDIM, 1, p.L_q_rem->nb[1],
                                               h * p.L_q_rem->nb[1] + clamp_slot(ri, MEP) * p.L_q_rem->nb[2])));
            if (probe_h) {
                probe(q, "q");
            }

            ggml_tensor * logits = nullptr;

            for (int k = 0; k < K; ++k) {
                ggml_tensor * kv = ggml_mul_mat(ctx,
                                                ggml_view_2d(ctx, p.L_k_proj, HID, QDIM, p.L_k_proj->nb[1],
                                                             h * p.L_k_proj->nb[2]),
                                                rms_norm(ctx, ggml_view_2d(ctx, cands[k], HID, NT, cands[k]->nb[2],
                                                                          h * cands[k]->nb[1])));
                if (probe_h && k == 0) {
                    probe(kv, "kv");
                }

                // one logit per candidate and token: how well its key lines up with this stream's query, over the
                // whole width of the stream. slot 0 is the state the fold stands in, told by its own bias; the
                // passes before it are slots 1.., each told by the file's bias for that slot
                ggml_tensor * lg = ggml_scale(ctx, ggml_mean(ctx, ggml_mul(ctx, q, kv)), sqrtf((float) QDIM));
                lg               = ggml_add(ctx, lg,
                                            k == 0 ? ggml_view_2d(ctx, bias_first, 1, 1, bias_first->nb[1],
                                                                 h * bias_first->nb[0]) :
                                                     ggml_view_2d(ctx, p.L_slot_bias, 1, 1, p.L_slot_bias->nb[1],
                                                                  h * p.L_slot_bias->nb[0] +
                                                      clamp_slot(k - 1, MEP) * p.L_slot_bias->nb[1]));
                logits = logits ? ggml_concat(ctx, logits, lg, 0) : lg;
            }

            ggml_tensor * alpha = ggml_soft_max(ctx, logits);
            if (probe_h) {
                probe(alpha, "alpha");
            }

            ggml_tensor * mix = nullptr;
            for (int k = 0; k < K; ++k) {
                ggml_tensor * a    = ggml_view_2d(ctx, alpha, 1, NT, alpha->nb[1], (int64_t) (k * alpha->nb[0]));
                ggml_tensor * term = ggml_mul(ctx, ggml_view_2d(ctx, cands[k], HID, NT, cands[k]->nb[2],
                                                                h * cands[k]->nb[1]),
                                              a);
                mix                = mix ? ggml_add(ctx, mix, term) : term;
            }

            ggml_tensor * stream = ggml_reshape_3d(ctx, mix, HID, 1, NT);
            out                  = out ? ggml_concat(ctx, out, stream, 1) : stream;
        }

        return out;
    }

    ggml_tensor * lowrank(ggml_context *                     ctx,
                          ggml_tensor *                      A,
                          ggml_tensor *                      B,
                          const std::vector<ggml_tensor *> & ins) {
        ggml_tensor * cat = ins[0];
        for (size_t c = 1; c < ins.size(); ++c) {
            cat = ggml_concat(ctx, cat, ins[c], 0);
        }
        probe(cat, "cat");
        ggml_tensor * tmp = ggml_mul_mat(ctx, A, cat);
        probe(tmp, "tmp");
        ggml_tensor * delta = ggml_mul_mat(ctx, B, tmp);
        probe(delta, "delta");
        return ggml_view_3d(ctx, delta, HID, HC, NT, HID * sizeof(float), S * sizeof(float), 0);
    }

    ggml_tensor * entry(ggml_context *                     ctx,
                        ggml_tensor *                      anchor,
                        const std::vector<ggml_tensor *> & prev,
                        int                                pi,
                        int                                ri) {
        std::vector<ggml_tensor *> cands = { anchor };
        for (ggml_tensor * s : prev) {
            cands.push_back(rms_match(ctx, s, anchor));
        }

        ggml_tensor * st = blend(ctx, anchor, cands, p.L_anchor_bias, pi, ri);
        probe(st, "blend");

        ggml_tensor * ns = grouped_norm(ctx, st, p.L_w_ns);
        ggml_tensor * na = grouped_norm(ctx, anchor, p.L_w_na);
        probe(ns, "norm of the blend");
        probe(na, "norm of the anchor");
        ggml_tensor * ns_f = ggml_view_2d(ctx, ns, S, NT, ns->nb[2], 0);
        ggml_tensor * na_f = ggml_view_2d(ctx, na, S, NT, na->nb[2], 0);
        ggml_tensor * dm   = rms_match(ctx, lowrank(ctx, p.L_entry_a, p.L_entry_b, { ns_f, na_f }), anchor);
        probe(dm, "dm");

        ggml_tensor * go = gate(ctx, p.L_g_open_b, p.L_g_open_p, p.L_g_open_r, pi, ri);
        ggml_tensor * gm = gate(ctx, p.L_g_mix_b, p.L_g_mix_p, p.L_g_mix_r, pi, ri);
        probe(go, "g_open");
        probe(gm, "g_mix");

        return ggml_add(ctx, ggml_add(ctx, anchor, ggml_mul(ctx, ggml_sub(ctx, st, anchor), go)),
                        ggml_mul(ctx, dm, gm));
    }

    ggml_tensor * mixer(ggml_context * ctx, ggml_tensor * x, const std::vector<ggml_tensor *> & prev, int pi, int ri) {
        std::vector<ggml_tensor *> cands = { x };
        for (ggml_tensor * m : prev) {
            cands.push_back(rms_match(ctx, m, x));
        }

        ggml_tensor * mt  = blend(ctx, x, cands, p.L_self_bias, pi, ri);
        ggml_tensor * nrm = grouped_norm(ctx, mt, p.L_w_mix);
        ggml_tensor * nf  = ggml_view_2d(ctx, nrm, S, NT, nrm->nb[2], 0);
        ggml_tensor * dm  = rms_match(ctx, lowrank(ctx, p.L_mix_a, p.L_mix_b, { nf }), x);

        ggml_tensor * gs = gate(ctx, p.L_g_state_b, p.L_g_state_p, p.L_g_state_r, pi, ri);
        ggml_tensor * ga = gate(ctx, p.L_gamma_b, p.L_gamma_p, p.L_gamma_r, pi, ri);

        return ggml_add(ctx, ggml_add(ctx, x, ggml_mul(ctx, ggml_sub(ctx, mt, x), gs)), ggml_mul(ctx, dm, ga));
    }
};

// ------------------------------------------------------------------ harness

struct harness {
    ggml_backend_t        be  = nullptr;
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    probe_bag             probes;
    params                p;
    ggml_tensor *         anchor  = nullptr;
    ggml_tensor *         prev[2] = { nullptr, nullptr };
    std::vector<float>    h_anchor, h_prev[2];

    void init(gate_mode mode, rng & r) {
        probes.be = be;
        p.init(mode);

        const size_t n = (size_t) S * NT;
        h_anchor.resize(n);
        for (auto & x : h_anchor) {
            x = r.next();
        }
        for (int i = 0; i < 2; ++i) {
            h_prev[i].resize(n);
            for (auto & x : h_prev[i]) {
                x = r.next();
            }
        }

        const ggml_init_params ip = { 16 * 1024 * 1024, /* mem_buffer */ nullptr, /* no_alloc */ true };
        ctx                       = ggml_init(ip);
        p.create(ctx);

        anchor  = params::leaf3(ctx, "state.anchor", HID, HC, NT);
        prev[0] = params::leaf3(ctx, "state.prev0", HID, HC, NT);
        prev[1] = params::leaf3(ctx, "state.prev1", HID, HC, NT);

        buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (!buf) {
            fail("allocating buffers for the spike tensors");
            return;
        }
        for (auto & [t, v] : p.uploads()) {
            ggml_backend_tensor_set(t, v->data(), 0, v->size() * sizeof(float));
        }
        ggml_backend_tensor_set(anchor, h_anchor.data(), 0, n * sizeof(float));
        ggml_backend_tensor_set(prev[0], h_prev[0].data(), 0, n * sizeof(float));
        ggml_backend_tensor_set(prev[1], h_prev[1].data(), 0, n * sizeof(float));
    }

    ~harness() {
        if (sched) {
            ggml_backend_sched_free(sched);
        }
        probes.free_all();
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    void compute(const std::vector<ggml_tensor *> & outs, int * n_nodes) {
        gf = ggml_new_graph_custom(ctx, 4096, false);
        for (ggml_tensor * o : outs) {
            ggml_build_forward_expand(gf, o);
        }
        for (ggml_tensor * c : probes.copies) {
            ggml_build_forward_expand(gf, c);
        }

        sched = ggml_backend_sched_new(&be, nullptr, 1, 4096, false, false);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            fail("allocating the spike graph");
            return;
        }
        // the scheduler may hand back copies of the leaves, so refresh every input after the allocation
        auto put = [this](ggml_tensor * t, const void * data, size_t n) {
            ggml_tensor * node = ggml_graph_get_tensor(gf, ggml_get_name(t));
            ggml_backend_tensor_set(node ? node : t, data, 0, n * sizeof(float));
        };
        for (auto & [t, v] : p.uploads()) {
            put(t, v->data(), v->size());
        }
        put(anchor, h_anchor.data(), h_anchor.size());
        for (int i = 0; i < 2; ++i) {
            char name[32];
            snprintf(name, sizeof(name), "state.prev%d", i);
            ggml_tensor * node = ggml_graph_get_tensor(gf, name);
            ggml_backend_tensor_set(node ? node : prev[i], h_prev[i].data(), 0, h_prev[i].size() * sizeof(float));
        }

        if (ggml_backend_sched_graph_compute(sched, gf) != 0) {
            fail("computing the spike graph");
        }
        if (n_nodes) {
            *n_nodes = ggml_graph_n_nodes(gf);
        }
    }

    std::vector<float> fetch(ggml_tensor * t) {
        std::vector<float> got(ggml_nelements(t));
        ggml_backend_tensor_get(t, got.data(), 0, ggml_nbytes(t));
        return got;
    }

  private:
    ggml_backend_sched_t sched = nullptr;
    ggml_cgraph *        gf    = nullptr;
};

// ------------------------------------------------------------------ checks

static void check_close(const char * what, const std::vector<float> & got, const std::vector<float> & want) {
    if (got.size() != want.size() || got.empty()) {
        fail(std::string(what) + ": no data");
        return;
    }
    double worst = 0.0, scale = 0.0;
    size_t at = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::abs(got[i] - want[i]);
        if (d > worst) {
            worst = d;
            at    = i;
        }
        scale = std::max(scale, (double) std::abs(want[i]));
    }
    printf("  %-56s max_diff %.3e (max |want| %.3f, %zu values)\n", what, worst, scale, got.size());
    if (worst > 2e-4 * std::max(1.0, scale)) {
        fail(std::string(what) + ": the graph and the transcription disagree");
        printf("    worst element %zu: got %g want %g\n", at, got[at], want[at]);
    }
}

static void check_exact(const char * what, const std::vector<float> & got, const std::vector<float> & want) {
    if (got.size() != want.size()) {
        fail(std::string(what) + ": no data");
        return;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
            char msg[256];
            snprintf(msg, sizeof(msg), "%s: got %g where the reference holds %g (element %zu)", what, got[i], want[i],
                     i);
            fail(msg);
            return;
        }
    }
    printf("  %-56s exact (%zu values)\n", what, got.size());
}

int main() {
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!be) {
        printf("  FAIL no CPU backend\n");
        return 1;
    }

    rng r;
    int n_nodes = 0;

    printf("workspace entry, stage by stage\n");
    {
        harness H;
        H.be = be;
        H.init(GATES_RANDOM, r);
        builder   b(H.ctx, H.p, &H.probes);
        const int pi = MEP + 2, ri = 1;  // a pass index past the tables: the clamping is part of the check

        ggml_tensor * out = b.entry(H.ctx, H.anchor, { H.prev[0], H.prev[1] }, pi, ri);
        H.compute({ out }, &n_nodes);

        const std::vector<std::vector<float>> hcands = candidates_ref(H.h_anchor, { H.h_prev[0], H.h_prev[1] });
        const int                             K      = (int) hcands.size();

        const std::vector<float> al = alpha_ref(logits_ref(H.p, H.h_anchor, hcands, H.p.anchor_bias, pi, ri), K);
        const std::vector<float> st = blend_ref(al, hcands, K);
        const std::vector<float> cat =
            cat_ref({ grouped_norm_ref(st, H.p.w_ns), grouped_norm_ref(H.h_anchor, H.p.w_na) });
        const std::vector<float> tmp = lowrank_tmp_ref(H.p.entry_a, cat);

        auto expect = [&](const char * what, std::vector<float> want) {
            for (const auto & [name, leaf] : H.probes.dst) {
                if (name == what) {
                    if (want.size() != (size_t) ggml_nelements(leaf)) {
                        want.resize(ggml_nelements(leaf));  // the gates are built once, not per token
                    }
                    check_close(name.c_str(), H.fetch(leaf), want);
                    return;
                }
            }
            fail(std::string("no probe named ") + what);
        };

        expect("q", proj_stream(q_ref(H.p, H.h_anchor, pi, ri), (HC - 1) * QDIM));
        expect("kv", proj_stream(proj_ref(H.p.k_fold, rmsnorm_ref(hcands[0])), (HC - 1) * QDIM));
        expect("alpha", alpha_stream(al, K, HC - 1));
        expect("blend", st);
        expect("norm of the blend", grouped_norm_ref(st, H.p.w_ns));
        expect("norm of the anchor", grouped_norm_ref(H.h_anchor, H.p.w_na));
        expect("cat", cat);
        expect("tmp", tmp);
        expect("delta", lowrank_out_ref(H.p.entry_b, tmp));
        expect("dm", rms_match_ref(lowrank_out_ref(H.p.entry_b, tmp), H.h_anchor));
        expect("g_open", gate_ref(H.p.g_open_b, H.p.g_open_p, H.p.g_open_r, pi, ri));
        expect("g_mix", gate_ref(H.p.g_mix_b, H.p.g_mix_p, H.p.g_mix_r, pi, ri));

        printf("  %-56s %d nodes\n", "the whole entry", n_nodes);
        check_close("whole entry", H.fetch(out), entry_ref(H.p, H.h_anchor, hcands, pi, ri));
    }
    {
        harness H;
        H.be = be;
        H.init(GATES_RANDOM, r);
        builder b(H.ctx, H.p, nullptr);

        ggml_tensor * out = b.entry(H.ctx, H.anchor, { H.prev[0] }, 1, 0);
        H.compute({ out }, &n_nodes);
        printf("  %-56s %d nodes\n", "entry, 2 candidates, no probes", n_nodes);

        const std::vector<std::vector<float>> hcands = candidates_ref(H.h_anchor, { H.h_prev[0] });
        check_close("entry, 2 candidates", H.fetch(out), entry_ref(H.p, H.h_anchor, hcands, 1, 0));
    }
    {
        harness H;
        H.be = be;
        H.init(GATES_ZERO, r);
        builder b(H.ctx, H.p, nullptr);

        ggml_tensor * out = b.entry(H.ctx, H.anchor, { H.prev[0], H.prev[1] }, 0, 1);
        H.compute({ out }, &n_nodes);
        check_exact("zero gates hand back the anchor untouched", H.fetch(out), H.h_anchor);
    }
    {
        harness H;
        H.be = be;
        H.init(GATES_ENTRY_MIX_ZERO, r);
        builder b(H.ctx, H.p, nullptr);

        ggml_tensor * out = b.entry(H.ctx, H.anchor, {}, 0, 0);
        H.compute({ out }, &n_nodes);
        check_exact("one candidate, mix gate off: the blend is the anchor", H.fetch(out), H.h_anchor);
    }

    printf("cross-pass mixer\n");
    {
        harness H;
        H.be = be;
        H.init(GATES_RANDOM, r);
        builder   b(H.ctx, H.p, nullptr);
        const int pi = 2, ri = MEP + 1;

        ggml_tensor * out = b.mixer(H.ctx, H.anchor, { H.prev[0], H.prev[1] }, pi, ri);
        H.compute({ out }, &n_nodes);
        printf("  %-56s %d nodes\n", "mixer, 3 candidates", n_nodes);

        const std::vector<std::vector<float>> hcands = candidates_ref(H.h_anchor, { H.h_prev[0], H.h_prev[1] });
        check_close("mixer, remaining index past the tables", H.fetch(out), mixer_ref(H.p, H.h_anchor, hcands, pi, ri));
    }
    {
        harness H;
        H.be = be;
        H.init(GATES_ZERO, r);
        builder b(H.ctx, H.p, nullptr);

        ggml_tensor * out = b.mixer(H.ctx, H.anchor, { H.prev[0] }, 1, 1);
        H.compute({ out }, &n_nodes);
        check_exact("zero gates hand back the state untouched", H.fetch(out), H.h_anchor);
    }
    {
        harness H;
        H.be = be;
        H.init(GATES_MIXER_GAMMA_ZERO, r);
        builder b(H.ctx, H.p, nullptr);

        ggml_tensor * out = b.mixer(H.ctx, H.anchor, {}, 0, 0);
        H.compute({ out }, &n_nodes);
        check_exact("one candidate, gamma off: the blend is the state", H.fetch(out), H.h_anchor);
    }

    printf("the carry inside one graph\n");
    {
        harness H;
        H.be = be;
        H.init(GATES_RANDOM, r);
        builder b(H.ctx, H.p, nullptr);

        // the state an entry creates feeds the mixers of the slots that follow it: no store outside the graph
        ggml_tensor * e  = b.entry(H.ctx, H.anchor, {}, 0, MEP);
        ggml_tensor * m1 = b.mixer(H.ctx, e, { H.anchor }, 1, MEP - 1);
        ggml_tensor * m2 = b.mixer(H.ctx, m1, { e, H.prev[0] }, 2, 0);
        H.compute({ m2 }, &n_nodes);
        printf("  %-56s %d nodes\n", "entry + 2 mixers chained", n_nodes);

        const std::vector<std::vector<float>> e_c = candidates_ref(H.h_anchor, {});
        const std::vector<float>              e_x = entry_ref(H.p, H.h_anchor, e_c, 0, MEP);
        const std::vector<std::vector<float>> m1c = candidates_ref(e_x, { H.h_anchor });
        const std::vector<float>              m1x = mixer_ref(H.p, e_x, m1c, 1, MEP - 1);
        const std::vector<std::vector<float>> m2c = candidates_ref(m1x, { e_x, H.h_prev[0] });
        check_close("3 slots, states carried through tensor links", H.fetch(m2), mixer_ref(H.p, m1x, m2c, 2, 0));
    }

    printf("per-pass lora gates\n");
    // loop_math.py LoRA: delta = ((x A^T) * (1 + pass_delta[p_eff] + rem_delta[r_eff]) * scale) B^T,
    // the gate indexing the pass that entered the layer and the passes still left, both clamped to the
    // table rows so a run with more passes than trained extrapolates on the last row
    struct lora {
        ggml_tensor * w, * a, * b, * pass_delta, * rem_delta;
        float         scale;
        std::vector<float> hw, ha, hb, hp, hr;  // the host-side tables, the same bytes the graph leaves hold
    };

    const int LOUT = 4, LRANK = 3, LD = 6, LROWS = 2, LTOK = 3;

    const ggml_init_params lip = { 8 * 1024 * 1024, /* mem_buffer */ nullptr, /* no_alloc */ true };
    ggml_context *         lc  = ggml_init(lip);

    ggml_tensor * one = ggml_new_tensor_1d(lc, GGML_TYPE_F32, 1);
    ggml_set_name(one, "one");

    auto lora_read = [](ggml_tensor * t) {
        std::vector<float> v(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
        return v;
    };

    auto lora_tables = [&](lora & L, rng & g) {
        auto rnd = [&](int n) {
            std::vector<float> v(n);
            for (auto & x : v) {
                x = g.next();
            }
            return v;
        };

        ggml_tensor * w = ggml_new_tensor_2d(lc, GGML_TYPE_F32, LD, LOUT);
        ggml_tensor * a = ggml_new_tensor_2d(lc, GGML_TYPE_F32, LD, LRANK);
        ggml_tensor * b = ggml_new_tensor_2d(lc, GGML_TYPE_F32, LRANK, LOUT);
        ggml_set_name(w, "w");
        ggml_set_name(a, "lora_a");
        ggml_set_name(b, "lora_b");

        ggml_tensor * pd = ggml_new_tensor_2d(lc, GGML_TYPE_F32, LRANK, LROWS);
        ggml_tensor * rd = ggml_new_tensor_2d(lc, GGML_TYPE_F32, LRANK, LROWS);
        ggml_set_name(pd, "pass_delta");
        ggml_set_name(rd, "rem_delta");

        L.hw = rnd(LD * LOUT);
        L.ha = rnd(LD * LRANK);
        L.hb = rnd(LOUT * LRANK);
        L.hp = rnd(LRANK * LROWS);
        L.hr = rnd(LRANK * LROWS);

        L = { w, a, b, pd, rd, 2.0f / LRANK, L.hw, L.ha, L.hb, L.hp, L.hr };
        return rnd(LD * LTOK);
    };

    auto lora_gate = [&](const lora & L, const std::vector<float> & pd, const std::vector<float> & rd, int p_eff, int r_eff) {
        std::vector<float> gate(LRANK);
        for (int k = 0; k < LRANK; ++k) {
            gate[k] = 1.0f + pd[p_eff * LRANK + k] + rd[r_eff * LRANK + k];
        }
        return gate;
    };

    auto lora_build = [&](const lora & L, ggml_tensor * x, int pass, int total) {
        ggml_tensor * y = ggml_mul_mat(lc, L.w, x);
        ggml_tensor * h = ggml_mul_mat(lc, L.a, x);

        if (pass >= 1) {
            const int p_eff = clamp_slot(pass - 1, LROWS);          // 1-based extra pass
            const int r_eff = clamp_slot(total - 1 - pass, LROWS);  // passes still left

            ggml_tensor * gate = ggml_add(lc,
                    ggml_view_1d(lc, L.pass_delta, LRANK, (size_t) p_eff * LRANK * 4),
                    ggml_view_1d(lc, L.rem_delta, LRANK, (size_t) r_eff * LRANK * 4));
            gate       = ggml_add(lc, gate, one);
            h          = ggml_mul(lc, h, gate);
        }

        return ggml_add(lc, y, ggml_scale(lc, ggml_mul_mat(lc, L.b, h), L.scale));
    };

    auto lora_build_dist = [&](const lora & L, ggml_tensor * x, int pass, int total) {
        // the shape the llama.cpp graph runs: `1 + gate` folded in as h + h*g so the graph carries no constant,
        // and the scale folded ahead of the up weight
        ggml_tensor * y = ggml_mul_mat(lc, L.w, x);
        ggml_tensor * h = ggml_mul_mat(lc, L.a, x);

        if (pass >= 1) {
            const int p_eff = clamp_slot(pass - 1, LROWS);
            const int r_eff = clamp_slot(total - 1 - pass, LROWS);

            ggml_tensor * gate = ggml_add(lc,
                    ggml_view_1d(lc, L.pass_delta, LRANK, (size_t) p_eff * LRANK * 4),
                    ggml_view_1d(lc, L.rem_delta,  LRANK, (size_t) r_eff * LRANK * 4));
            h = ggml_add(lc, h, ggml_mul(lc, h, gate));
        }

        return ggml_add(lc, y, ggml_mul_mat(lc, L.b, ggml_scale(lc, h, L.scale)));
    };

    auto lora_ref = [&](const lora & L, const std::vector<float> & W, const std::vector<float> & A, const std::vector<float> & B,
                        const std::vector<float> & x, const std::vector<float> * gate) {
        std::vector<std::vector<float>> h(LRANK, std::vector<float>(LTOK));
        for (int k = 0; k < LRANK; ++k) {
            for (int t = 0; t < LTOK; ++t) {
                float s = 0;
                for (int d = 0; d < LD; ++d) {
                    s += A[k * LD + d] * x[(size_t) d + t * LD];
                }
                if (gate) {
                    s *= (*gate)[k] * L.scale;
                } else {
                    s *= L.scale;
                }
                h[k][t] = s;
            }
        }
        std::vector<float> out((size_t) LOUT * LTOK);
        for (size_t i = 0; i < out.size(); ++i) {
            const int o = i % LOUT, t = i / LOUT;
            float s = 0;
            for (int d = 0; d < LD; ++d) {
                s += W[o * LD + d] * x[(size_t) d + t * LD];
            }
            for (int k = 0; k < LRANK; ++k) {
                s += B[o * LRANK + k] * h[k][t];
            }
            out[i] = s;
        }
        return out;
    };

    {
        lora L;
        auto x = lora_tables(L, r);
        const auto & W  = L.hw;
        const auto & A  = L.ha;
        const auto & B  = L.hb;
        const auto & pd = L.hp;
        const auto & rd = L.hr;

        ggml_tensor * tx = ggml_new_tensor_2d(lc, GGML_TYPE_F32, LD, LTOK);
        ggml_set_name(tx, "x");

        const int    T = 4;  // more passes than the tables have rows: the clamps carry the last ones
        std::vector<ggml_tensor *> outs;
        ggml_cgraph * gf = ggml_new_graph_custom(lc, 4096, false);
        for (int pass = 0; pass < T; ++pass) {
            ggml_tensor * out = lora_build(L, tx, pass, T);
            ggml_set_name(out, ("lora_out_" + std::to_string(pass)).c_str());
            ggml_build_forward_expand(gf, out);
            outs.push_back(out);

            ggml_tensor * dist = lora_build_dist(L, tx, pass, T);
            ggml_set_name(dist, ("lora_dist_" + std::to_string(pass)).c_str());
            ggml_build_forward_expand(gf, dist);
            outs.push_back(dist);
        }

        ggml_backend_sched * sched = ggml_backend_sched_new(&be, nullptr, 1, 4096, false, false);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            fail("allocating the lora spike graph");
        }
        auto put = [&](ggml_tensor * t, const std::vector<float> & v) {
            ggml_tensor * node = ggml_graph_get_tensor(gf, ggml_get_name(t));
            ggml_backend_tensor_set(node ? node : t, v.data(), 0, v.size() * 4);
        };
        put(L.w, W);
        put(L.a, A);
        put(L.b, B);
        put(L.pass_delta, pd);
        put(L.rem_delta, rd);
        put(one, { 1.0f });
        put(tx, x);
        ggml_backend_sched_graph_compute(sched, gf);

        for (int pass = 0; pass < T; ++pass) {
            const auto gate = pass >= 1 ? lora_gate(L, pd, rd, clamp_slot(pass - 1, LROWS), clamp_slot(T - 1 - pass, LROWS))
                                        : std::vector<float>{};
            const auto ref  = lora_ref(L, W, A, B, x, pass >= 1 ? &gate : nullptr);
            check_close(pass >= 1 ? "a pass gated by its clamped pass and remaining rows"
                                  : "the first pass takes the gate as one",
                        lora_read(outs[2 * pass]), ref);
            check_close("the graph's folded shape, per pass", lora_read(outs[2 * pass + 1]), ref);
        }
        printf("  %-56s %d nodes\n", "lora on one layer, 4 passes, one graph", ggml_graph_n_nodes(gf));
    }

    if (n_failed) {
        printf("FAIL: %d check(s)\n", n_failed);
    } else {
        printf("OK: the Loop4-HC carry runs on ops llama.cpp already has\n");
    }

    ggml_backend_free(be);
    return n_failed != 0;
}

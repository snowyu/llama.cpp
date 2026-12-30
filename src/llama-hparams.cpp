#include "llama-hparams.h"

#include "ggml.h"
#include "llama-impl.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <stdexcept>

void llama_hparams::set_swa_pattern(uint32_t n_pattern, bool dense_first) {
    if (dense_first) {
        for (uint32_t il = 0; il < n_layer(); ++il) {
            is_swa_impl[il] = n_pattern == 0 || (il % n_pattern != 0);
        }
    } else {
        for (uint32_t il = 0; il < n_layer(); ++il) {
            is_swa_impl[il] = n_pattern == 0 || (il % n_pattern < (n_pattern - 1));
        }
    }

    for (uint32_t il = n_layer(); il < n_layer_all; ++il) {
        is_swa_impl[il] = false;
    }
}

void llama_hparams::set_recr_pattern(uint32_t n_pattern, bool dense_first) {
    if (dense_first) {
        for (uint32_t il = 0; il < n_layer(); ++il) {
            is_recr_impl[il] = n_pattern == 0 || (il % n_pattern != 0);
        }
    } else {
        for (uint32_t il = 0; il < n_layer(); ++il) {
            is_recr_impl[il] = n_pattern == 0 || (il % n_pattern < (n_pattern - 1));
        }
    }

    for (uint32_t il = n_layer(); il < n_layer_all; ++il) {
        is_recr_impl[il] = false;
    }
}

bool llama_hparams::is_swa_any() const {
    for (uint32_t il = 0; il < n_layer_all; ++il) {
        if (is_swa_impl[il]) {
            return true;
        }
    }

    return false;
}

uint32_t llama_hparams::n_head(uint32_t il) const {
    if (il < n_layer_all) {
        return n_head_arr[il];
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_head_kv(uint32_t il) const {
    if (il < n_layer_all) {
        return n_head_kv_arr[il];
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_ff(uint32_t il) const {
    if (il < n_layer_all) {
        return n_ff_arr[il];
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_ff_exp(uint32_t il) const {
    if (il < n_layer_all) {
        return n_ff_exp_arr[il];
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_expert_used(uint32_t il) const {
    if (il < n_layer_all) {
        return n_expert_used_arr[il];
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_expert_used_max() const {
    uint32_t val = 0;
    for (uint32_t il = 0; il < n_layer_all; ++il) {
        val = std::max(val, n_expert_used(il));
    }

    return val;
}

uint32_t llama_hparams::n_gqa(uint32_t il) const {
    const uint32_t n_head    = this->n_head(il);
    const uint32_t n_head_kv = this->n_head_kv(il);

    if (n_head_kv == 0) {
        return 0;
    }

    return n_head/n_head_kv;
}

uint32_t llama_hparams::n_rot(uint32_t il) const {
    if (il < n_layer_all) {
        return is_swa(il) ? n_rot_swa : n_rot_full;
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_embd_inp() const {
    if (n_embd_inp_impl > 0) {
        return n_embd_inp_impl;
    }

    uint32_t n_embd_inp = n_embd;

    if (n_deepstack_layers > 0) {
        n_embd_inp += n_embd * n_deepstack_layers;
    }

    return n_embd_inp;
}

uint32_t llama_hparams::n_embd_inp_enc() const {
    return n_embd_inp_enc_impl > 0 ? n_embd_inp_enc_impl : n_embd_inp();
}

uint32_t llama_hparams::n_embd_out() const {
    return n_embd_out_impl > 0 ? n_embd_out_impl : n_embd;
}

uint32_t llama_hparams::n_embd_nextn() const {
    return n_embd_nextn_impl > 0 ? n_embd_nextn_impl : n_embd_out();
}

uint32_t llama_hparams::n_embd_head_k(uint32_t il) const {
    if (il < n_layer_all) {
        return is_swa(il) ? n_embd_head_k_swa : n_embd_head_k_full;
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_embd_head_v(uint32_t il) const {
    if (il < n_layer_all) {
        return is_swa(il) ? n_embd_head_v_swa : n_embd_head_v_full;
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_embd_k_gqa(uint32_t il) const {
    const uint32_t n_head_kv = this->n_head_kv(il);

    return n_embd_head_k(il) * n_head_kv;
}

uint32_t llama_hparams::n_embd_v_gqa(uint32_t il) const {
    const uint32_t n_head_kv = this->n_head_kv(il);

    return n_embd_head_v(il) * n_head_kv;
}

bool llama_hparams::is_n_embd_k_gqa_variable() const {
    const uint32_t val = n_embd_k_gqa();
    for (uint32_t il = 0; il < n_layer_all; ++il) {
        if (val != n_embd_k_gqa(il)) {
            return true;
        }
    }

    return false;
}

bool llama_hparams::is_n_embd_v_gqa_variable() const {
    const uint32_t val = n_embd_v_gqa();
    for (uint32_t il = 0; il < n_layer_all; ++il) {
        if (val != n_embd_v_gqa(il)) {
            return true;
        }
    }

    return false;
}

uint32_t llama_hparams::n_embd_k_gqa_max() const {
    uint32_t val = n_embd_k_gqa();
    for (uint32_t il = 0; il < n_layer_all; ++il) {
        val = std::max(val, n_embd_k_gqa(il));
    }

    return val;
}

uint32_t llama_hparams::n_embd_v_gqa_max() const {
    uint32_t val = n_embd_v_gqa();
    for (uint32_t il = 0; il < n_layer_all; ++il) {
        val = std::max(val, n_embd_v_gqa(il));
    }

    return val;
}

uint32_t llama_hparams::n_embd_r() const {
    if (wkv_head_size != 0) {
        // for RWKV models
        return token_shift_count * n_embd;
    }

    if (n_sconv_channels != 0) {
        // for Inkling2 models, checked before LFM2 as they set n_shortconv_l_cache too
        return n_sconv_channels * (n_shortconv_l_cache - 1);
    }

    if (n_shortconv_l_cache != 0) {
        // for LFM2 models
        return n_embd * (n_shortconv_l_cache - 1);
    }

    if (n_cca_qk != 0) {
        // for ZAYA1 CCA layers: depthwise + grouped conv, each with d_conv - 1 columns of history
        return 2 * (ssm_d_conv - 1) * n_cca_qk;
    }

    if (n_embd_head_kda != 0) {
        // for Kimi KDA layers
        // Conv state for Q, K, V: 3 * (d_conv - 1) * n_head * head_dim
        const uint32_t d_inner = n_head() * n_embd_head_kda;  // 32 * 128 = 4096
        return 3 * (ssm_d_conv > 0 ? ssm_d_conv - 1 : 3) * d_inner;
    }

    if (ssm_householder_count) {
        const uint32_t q = ssm_n_group * ssm_d_state;
        return (ssm_d_conv - 1) * (q + ssm_householder_count * (q + ssm_d_inner));
    }

    // TODO: maybe support other convolution strides than 1
    // NOTE: since the first column of the conv_state is shifted out each time, it's not actually needed
    // Corresponds to Mamba's conv_states size
    const uint32_t n_conv = (ssm_d_conv > 0 ? ssm_d_conv - 1 : 0) * (ssm_d_inner + 2*ssm_n_group*ssm_d_state);

    // PLE conv history needs its own row: Meta splits cache_r_l by head, so a history packed behind the first is unaddressable
    // it lives in cache_ple_r_l instead, mirrored like the rest of the PLE module
    return n_conv;
}

uint32_t llama_hparams::n_embd_s() const {
    if (wkv_head_size != 0) {
        // corresponds to RWKV's wkv_states size
        return n_embd * wkv_head_size;
    }

    if (n_cca_qk != 0) {
        // for ZAYA CCA layers: the delayed value of the previous token
        return n_embd_v_gqa() / 2;
    }

    if (n_embd_head_kda != 0) {
        // for Kimi KDA layers
        // Full recurrent state: head_dim * head_dim * n_head
        // h tensor shape for delta attention: [head_dim, head_dim, n_head]
        return n_embd_head_kda * n_embd_head_kda * n_head();  // 128 * 128 * 32 = 524288
    }

    if (n_embd_head_la != 0) {
        // for MiniMax-Text-01 linear attention layers
        // Full recurrent state: head_dim * head_dim * n_head
        // tensor shape for linear attention: [head_dim, head_dim, n_head]
        return n_embd_head_la * n_embd_head_la * n_head();  // 128 * 128 * 64 = 1048576
    }

    if (ssm_householder_count) {
        return ssm_d_state * ssm_d_state * ssm_n_group;
    }

    // corresponds to Mamba's ssm_states size
    return ssm_d_state * ssm_d_inner;
}

bool llama_hparams::is_recr(uint32_t il) const {
    if (il < n_layer_all) {
        return is_recr_impl[il];
    }

    GGML_ABORT("%s: il (%u) out of bounds (n_layer_all: %u)\n", __func__, il, n_layer_all);
}

uint32_t llama_hparams::ple_conv_state() const {
    if (ple_n_heads == 0 || ple_conv_kernel == 0) {
        return 0;
    }

    // dilation equals the n-gram size, matching the reference module
    return (ple_conv_kernel - 1) * ple_ngram_size * dsv4_hc_mult * n_embd;
}

bool llama_hparams::is_ple(uint32_t il) const {
    if (il < n_layer_all) {
        return is_ple_impl[il];
    }

    GGML_ABORT("%s: il (%u) out of bounds (n_layer_all: %u)\n", __func__, il, n_layer_all);
}

uint32_t llama_hparams::n_pos_per_embd() const {
    return (rope_type == LLAMA_ROPE_TYPE_MROPE || rope_type == LLAMA_ROPE_TYPE_IMROPE)
            ? GGML_MROPE_SECTIONS : 1;
}

bool llama_hparams::is_swa(uint32_t il) const {
    if (il < n_layer_all) {
        return is_swa_impl[il];
    }

    GGML_ABORT("%s: il (%u) out of bounds (n_layer_all: %u)\n", __func__, il, n_layer_all);
}

bool llama_hparams::is_mla() const {
    assert((n_embd_head_k_mla_impl == 0 && n_embd_head_v_mla_impl == 0) ||
           (n_embd_head_k_mla_impl != 0 && n_embd_head_v_mla_impl != 0));

    return n_embd_head_k_mla_impl != 0 && n_embd_head_v_mla_impl != 0;
}

bool llama_hparams::is_indexer_full(uint32_t il) const {
    if (il < n_layer()) {
        return is_indexer_full_impl[il];
    }

    GGML_ABORT("%s: il (%u) out of bounds (n_layer: %u)\n", __func__, il, n_layer());
}

uint32_t llama_hparams::n_embd_head_k_mla() const {
    return is_mla() ? n_embd_head_k_mla_impl : n_embd_head_k();
}

uint32_t llama_hparams::n_embd_head_v_mla() const {
    return is_mla() ? n_embd_head_v_mla_impl : n_embd_head_v();
}

bool llama_hparams::has_kv(uint32_t il) const {
    return kv_source(il) == il;
}

uint32_t llama_hparams::kv_source(uint32_t il) const {
    if (il < n_layer_all) {
        return kv_source_impl[il];
    }

    GGML_ABORT("%s: il (%u) out of bounds (n_layer_all: %u)\n", __func__, il, n_layer_all);
}

bool llama_hparams::has_rope(uint32_t il) const {
    // the router layer stores adapter routing signal, not positional info,
    // so it must not be RoPE-shifted
    if (router_layer >= 0 && (int32_t) il == router_layer) {
        return false;
    }

    if (il < n_layer_all) {
        return rope_pattern[il] != 0;
    }

    GGML_ABORT("%s: il (%u) out of bounds (n_layer_all: %u)\n", __func__, il, n_layer_all);
}

uint32_t llama_hparams::n_layer() const {
    return n_layer_all - n_layer_nextn;
}

int llama_hparams::layer_phys(int il) const {
    if (il >= 0 && (uint32_t) il < n_layer_all) {
        return loop.slot_phys[il];
    }

    GGML_ABORT("%s: il (%d) out of bounds (n_layer_all: %u)\n", __func__, il, n_layer_all);
}

void llama_hparams::alias_loop_slots(uint32_t n_stored, uint32_t core_start, uint32_t core_end) {
    // fills the visit map for an arch whose file stores one set of layers and whose graph walks extra slots
    // that repeat the core: the slots it appended to n_layer_all run the core again. expand_loop_slots is
    // the owner for an arch with loop geometry; an aliasing arch has none and keeps no nextn layers
    GGML_ASSERT(!loop.declared);
    GGML_ASSERT(core_start < core_end && core_end <= n_stored && n_stored <= n_layer_all);

    loop.declared = true; // the arch read the loop keys and runs them: the load guard accepts the file

    for (uint32_t slot = 0; slot < n_layer_all; ++slot) {
        loop.slot_phys[slot] = slot;
    }
    for (uint32_t slot = n_stored; slot < n_layer_all; ++slot) {
        loop.slot_phys[slot] = core_start + (slot - n_stored) % (core_end - core_start);
    }
}

uint32_t llama_hparams::n_layer_offload() const {
    // the layers holding weights: the ones the visit map runs, counted once. a cache slot repeats one of them,
    // a model without a loop has one per slot, and the nextn layers of a model run themselves
    std::bitset<LLAMA_MAX_LAYERS> runs;

    for (uint32_t il = 0; il < n_layer_all; ++il) {
        runs.set(layer_phys(il));
    }

    return (uint32_t) runs.count();
}

uint32_t llama_hparams::n_layer_stored() const {
    return loop.n_stored;
}

uint32_t llama_hparams::n_layer_main() const {
    return n_layer_stored() - n_layer_nextn;
}

uint32_t llama_hparams::layer_nextn(uint32_t i) const {
    if (i >= n_layer_nextn) {
        GGML_ABORT("%s: nextn layer %u out of bounds (n_layer_nextn: %u)\n", __func__, i, n_layer_nextn);
    }

    return n_layer() + i; // the nextn layers run themselves, in slots the loop leaves at the end
}

uint32_t llama_hparams::layer_nextn_stored(uint32_t i) const {
    if (i >= n_layer_nextn) {
        GGML_ABORT("%s: nextn layer %u out of bounds (n_layer_nextn: %u)\n", __func__, i, n_layer_nextn);
    }

    return n_layer_main() + i; // the block the file names the i-th nextn layer by
}

uint32_t llama_hparams::trunk_slot(uint32_t step) const {
    if (step >= n_layer()) {
        GGML_ABORT("%s: trunk step %u out of bounds (n_layer: %u)\n", __func__, step, n_layer());
    }

    // a file that describes a set of cache slots per pass numbers them in the order it runs them
    if (loop.keys == LLAMA_LOOP_KEYS_NONE || loop.passes < 2) {
        return step;
    }

    if (step < loop.core_start) {
        return step; // the layers before the core run once, in the slots the file names them by
    }

    step -= loop.core_start;

    const uint32_t len = loop.core_end - loop.core_start;

    if (step < loop.passes * len) {
        const uint32_t pass = step / len;
        const uint32_t ip   = loop.core_start + step % len;

        // the first pass runs the layer's own slot, the passes after it run the slots the loop added
        return pass == 0 ? ip : loop.n_phys + (pass - 1) * len + (ip - loop.core_start);
    }

    return loop.core_end + (step - loop.passes * len); // the layers after the core run once, in their own slots
}

// the core passes of a trunk walk: [core_start, core_start + passes * len), len layers at a time. only a model
// that carries has boundaries to carry at: the passes of a loop that carries nothing run on from the state the
// pass before them left, so there is nothing to take or leave at a boundary
static bool carry_step(const llama_hparams & h, uint32_t step) {
    if (step >= h.n_layer()) {
        GGML_ABORT("%s: trunk step %u out of bounds (n_layer: %u)\n", __func__, step, h.n_layer());
    }

    if (h.loop.carry == LLAMA_LOOP_CARRY_NONE) {
        return false;
    }

    // set_loop_carry only accepts a loop that names its core, and a file that stores a set of cache slots per
    // pass restarts where its slots say, not at a core boundary
    if (h.loop.keys != LLAMA_LOOP_KEYS_CORE || h.loop.passes < 2) {
        return false;
    }

    const uint32_t len = h.loop.core_end - h.loop.core_start;

    return step >= h.loop.core_start && step < h.loop.core_start + h.loop.passes * len;
}

bool llama_hparams::is_pass_entry(uint32_t step) const {
    if (!carry_step(*this, step)) {
        return false;
    }

    return (step - loop.core_start) % (loop.core_end - loop.core_start) == 0;
}

bool llama_hparams::is_pass_exit(uint32_t step) const {
    if (!carry_step(*this, step)) {
        return false;
    }

    return (step - loop.core_start) % (loop.core_end - loop.core_start) == loop.core_end - loop.core_start - 1;
}

uint32_t llama_hparams::loop_pass(uint32_t step) const {
    if (step >= n_layer()) {
        GGML_ABORT("%s: trunk step %u out of bounds (n_layer: %u)\n", __func__, step, n_layer());
    }

    // the core passes are the ones carry_step admits: only a graph standing in one may ask which pass it is in
    if (!carry_step(*this, step)) {
        GGML_ABORT("%s: trunk step %u is not inside a core pass (core [%u, %u) x%u)\n", __func__, step,
                loop.core_start, loop.core_end, loop.passes);
    }

    return (step - loop.core_start) / (loop.core_end - loop.core_start);
}

uint32_t llama_hparams::loop_pass_at(uint32_t slot) const {
    if (loop.passes < 2 || slot < loop.core_start) {
        return 0;
    }

    const uint32_t len = loop.core_end - loop.core_start;

    // the core runs in slots [core_start, core_start + passes*len); anything after it is the coda and runs plain
    if (slot >= loop.core_start + loop.passes * len) {
        return 0;
    }

    return (slot - loop.core_start) / len;
}

void llama_hparams::set_loop_carry(enum llama_loop_carry kind, float gain) {
    if (kind == LLAMA_LOOP_CARRY_NONE) {
        return;
    }

    // the geometry comes from the file, so check it before anything reads it back
    if (loop.keys != LLAMA_LOOP_KEYS_CORE) {
        throw std::runtime_error("a carry restarts the passes of a loop over a core: this model has no such loop");
    }
    if (loop.passes < 2) {
        throw std::runtime_error("a loop over one pass has no pass to carry to");
    }
    if (kind == LLAMA_LOOP_CARRY_FIXED) {
        // a carry with no weights of its own says how far it moves, and nothing else
        if (!(gain >= 0.0f && gain <= 1.0f)) {
            throw std::runtime_error(format("loop carry gain %g is not a number in [0, 1]", gain));
        }
    } else {
        // a carry that brings weights says how far it moves in them
        gain = 0.0f;
    }

    loop.carry      = kind;
    loop.carry_gain = gain;
}

bool llama_loop_carry_from_name(const char * name, enum llama_loop_carry & kind) {
    if (strcmp(name, "none") == 0) {
        kind = LLAMA_LOOP_CARRY_NONE;
        return true;
    }
    if (strcmp(name, "fixed") == 0) {
        kind = LLAMA_LOOP_CARRY_FIXED;
        return true;
    }
    if (strcmp(name, "flat") == 0) {
        kind = LLAMA_LOOP_CARRY_FLAT;
        return true;
    }
    if (strcmp(name, "attn") == 0) {
        kind = LLAMA_LOOP_CARRY_ATTN;
        return true;
    }

    return false;
}

const char * llama_loop_carry_name(enum llama_loop_carry kind) {
    switch (kind) {
        case LLAMA_LOOP_CARRY_NONE:  return "none";
        case LLAMA_LOOP_CARRY_FIXED: return "fixed";
        case LLAMA_LOOP_CARRY_FLAT:  return "flat";
        case LLAMA_LOOP_CARRY_ATTN:  return "attn";
        default:
            GGML_ABORT("%s: unknown loop carry kind %d\n", __func__, (int) kind);
    }
}

template <typename Field>
static void match_slot_layout_field(const char * what, Field & field, uint32_t il, uint32_t p, bool described) {
    if (field[il] == field[p]) {
        return;
    }

    if (described) {
        throw std::runtime_error(format("cache slot %u does not repeat the %s of layer %u", il, what, p));
    }

    field[il] = field[p];
}

void llama_hparams::match_loop_slot_layouts() {
    // a loop slot copies from a layer stored before it, so walking the slots backwards reads every source
    // before anything has written over it
    for (uint32_t i = 0; i < n_layer_all; ++i) {
        const uint32_t il = n_layer_all - 1 - i;
        const uint32_t p  = loop.slot_phys[il];

        if (p == il) {
            continue;
        }

        // the cache a slot writes belongs to that slot: a layer that reads another layer's cache cannot be
        // repeated, every pass would read the state one pass left
        if (kv_source_impl[p] != p) {
            throw std::runtime_error(format("cache slot %u repeats layer %u, which cannot share another layer's cache", il, p));
        }

        // a file that names a set of cache slots per pass also describes each slot's layout; a file that stores
        // the layers once says nothing about the slots the loop added, so those take the layer's own
        const bool described = loop.keys == LLAMA_LOOP_KEYS_NONE;

        if (kv_source_impl[il] != il) {
            if (described) {
                throw std::runtime_error(format("cache slot %u repeats layer %u but reads another layer's cache", il, p));
            }

            kv_source_impl[il] = il;
        }

        match_slot_layout_field("head count",                 n_head_arr,            il, p, described);
        match_slot_layout_field("kv head count",              n_head_kv_arr,         il, p, described);
        match_slot_layout_field("feed-forward size",          n_ff_arr,              il, p, described);
        match_slot_layout_field("expert feed-forward size",   n_ff_exp_arr,          il, p, described);
        match_slot_layout_field("experts used",               n_expert_used_arr,     il, p, described);
        match_slot_layout_field("rope pattern",               rope_pattern,          il, p, described);
        match_slot_layout_field("sliding window",             is_swa_impl,           il, p, described);
        match_slot_layout_field("recurrent layer",            is_recr_impl,          il, p, described);
        match_slot_layout_field("full indexer",               is_indexer_full_impl,  il, p, described);
        match_slot_layout_field("PLE layer",                  is_ple_impl,           il, p, described);
        match_slot_layout_field("compress ratio",             dsv4_compress_ratios,  il, p, described);
        match_slot_layout_field("deepstack mapping",          deepstack_mapping_arr, il, p, described);
        match_slot_layout_field("xielu alpha n",              xielu_alpha_n,         il, p, described);
        match_slot_layout_field("xielu alpha p",              xielu_alpha_p,         il, p, described);
        match_slot_layout_field("xielu beta",                 xielu_beta,            il, p, described);
        match_slot_layout_field("xielu eps",                  xielu_eps,             il, p, described);
        match_slot_layout_field("swiglu clamp",               swiglu_clamp,          il, p, described);
        match_slot_layout_field("swiglu clamp expert",        swiglu_clamp_exp,      il, p, described);
        match_slot_layout_field("swiglu clamp shared expert", swiglu_clamp_shexp,    il, p, described);
    }
}

void llama_hparams::expand_loop_slots(uint32_t core_start, uint32_t core_end, uint32_t passes,
        enum llama_loop_keys keys) {
    const uint32_t n_phys = n_layer(); // the layers the passes share; the nextn layers are not part of the loop

    // loop metadata is attacker-controlled, bound it before any arithmetic or indexing
    if (passes < 1 || core_start >= core_end || core_end > n_phys) {
        throw std::runtime_error(format("invalid loop core [%u, %u) over %u layers with %u passes", core_start, core_end, n_phys, passes));
    }

    const uint64_t n_extra = (uint64_t) (passes - 1) * (core_end - core_start);
    if (n_layer_all + n_extra > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("loop core [%u, %u) with %u passes needs %zu cache slots, the maximum is %d",
                core_start, core_end, passes, (size_t) (n_layer_all + n_extra), LLAMA_MAX_LAYERS));
    }

    loop.n_phys     = n_phys;
    loop.core_start = core_start;
    loop.core_end   = core_end;
    loop.passes     = passes;
    loop.keys       = keys;
    loop.declared   = true;
    loop.n_stored   = n_phys + n_layer_nextn; // the extra passes share the layers the file already stored

    // the stored layers keep the slot their index names, the loop adds its slots after them, and the nextn
    // layers move to the end: the trunk's slots stay one contiguous run, which is what the caches size by.
    // the loop slots take the layout of the layer they repeat; the trunk walks them in the order it runs them
    // (trunk_slot)
    const uint32_t len = core_end - core_start;

    for (uint32_t il = 0; il < n_phys; ++il) {
        loop.slot_phys[il] = il;
    }
    for (uint32_t i = 0; i < n_extra; ++i) {
        loop.slot_phys[n_phys + i] = core_start + i % len;
    }
    for (uint32_t i = 0; i < n_layer_nextn; ++i) {
        loop.slot_phys[n_phys + n_extra + i] = n_phys + i;
    }

    n_layer_all += n_extra;

    match_loop_slot_layouts();
}

void llama_hparams::set_loop_slots(uint32_t n_phys, uint32_t passes, const uint32_t * cycle, uint32_t n_cycle) {
    if (cycle == nullptr) {
        n_cycle = n_phys;
    }

    const uint32_t n_slot = n_layer(); // the nextn layers keep their own slots and run themselves

    // loop metadata is attacker-controlled, bound it before any arithmetic or indexing
    if (n_phys < 1 || passes < 1 || n_phys > n_slot || (uint64_t) n_cycle * passes != n_slot) {
        throw std::runtime_error(format("the file describes %u cache slots, which is not %u passes over %u layers",
                n_slot, passes, n_cycle));
    }

    std::bitset<LLAMA_MAX_LAYERS> runs;

    for (uint32_t i = 0; i < n_cycle; ++i) {
        const uint32_t layer = cycle ? cycle[i] : i; // every pass runs the stored layers in order

        for (uint32_t p = 0; p < passes; ++p) {
            const uint32_t slot = p * n_cycle + i;

            if (layer >= n_phys) {
                throw std::runtime_error(format("cache slot %u runs layer %u, but the file stores %u layers",
                        slot, layer, n_phys));
            }
            if (layer > slot) {
                // a cache slot shares the tensors of a layer that was stored before it
                throw std::runtime_error(format("cache slot %u runs layer %u, which it precedes", slot, layer));
            }

            loop.slot_phys[slot] = layer;
            runs.set(layer);
        }
    }

    // a stored layer that no cache slot runs has weights nothing reads
    if (runs.count() != n_phys) {
        throw std::runtime_error(format("the loop runs %zu of the %u layers the file stores", runs.count(), n_phys));
    }

    for (uint32_t il = n_slot; il < n_layer_all; ++il) {
        loop.slot_phys[il] = il;
    }

    loop.n_phys     = n_phys;
    loop.core_start = 0;
    loop.core_end   = n_phys;
    loop.passes     = passes;
    loop.keys       = LLAMA_LOOP_KEYS_NONE; // the geometry follows from the slots this file describes
    loop.declared   = true;
    loop.n_stored   = n_layer_all; // the file describes a set of layers per pass, nextn layers included

    // the file describes every cache slot, so a slot that shares a layer's weights has to describe that layout
    match_loop_slot_layouts();
}

void llama_hparams::default_loop_geometry() {
    if (loop.n_phys == 0) {
        loop.n_phys     = n_layer();
        loop.core_start = 0;
        loop.core_end   = n_layer();
        loop.passes     = 1;
        loop.n_stored   = n_layer_all;

        // an arch that appended repeating slots filled the map in load_arch_hparams; fill the identity only
        // where it did not, so a slot alias never runs into the default below and overwrites it
        if (n_layer_all == n_layer()) {
            for (uint32_t il = 0; il < n_layer_all; ++il) {
                loop.slot_phys[il] = il;
            }
        }
    }
}

bool llama_hparams::use_mrope() const {
    return rope_sections[0] > 0 && rope_sections[1] > 0;
}

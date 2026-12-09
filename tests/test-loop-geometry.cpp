// geometry of looped (recurrent-depth) models: which stored layer a cache slot runs, how many layers
// hold weights, and how many layers a file has to describe. no model file is needed.
#include "llama-hparams.h"

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

static llama_hparams make_hparams(uint32_t n_layer) {
    llama_hparams h;

    h.n_layer_all = n_layer;

    for (uint32_t il = 0; il < n_layer; ++il) {
        h.n_head_kv_arr[il]        = il + 1;  // unique per layer, so a wrong copy is visible
        h.n_ff_arr[il]             = 1000 + il;
        h.is_swa_impl[il]          = il % 2 == 0;
        h.is_recr_impl[il]         = il % 3 == 0;
    }

    h.default_loop_geometry();

    return h;
}

// a file that stores the layers once and runs the core [core_start, core_end) once per pass
static void test_expand(const llama_hparams & h, const std::vector<int> & expect_phys) {
    const uint32_t n_slot = h.n_layer_all;

    if (n_slot != expect_phys.size()) {
        throw std::runtime_error("unexpected slot count " + std::to_string(n_slot));
    }

    for (uint32_t il = 0; il < n_slot; ++il) {
        if (h.layer_phys(il) != expect_phys[il]) {
            throw std::runtime_error("slot " + std::to_string(il) + " runs layer " + std::to_string(h.layer_phys(il)) + ", expected " + std::to_string(expect_phys[il]));
        }

        // a slot takes the layout of the layer it repeats
        if (h.n_head_kv(il) != h.n_head_kv_arr[expect_phys[il]] || h.n_ff(il) != h.n_ff_arr[expect_phys[il]] ||
            h.is_swa(il) != h.is_swa_impl[expect_phys[il]] || h.is_recr(il) != h.is_recr_impl[expect_phys[il]]) {
            throw std::runtime_error("slot " + std::to_string(il) + " does not repeat the layout of layer " + std::to_string(expect_phys[il]));
        }
    }
}

static void expect_error(const char * what, const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::runtime_error &) {
        printf("%-40s | rejected\n", what);
        return;
    }

    throw std::runtime_error(std::string("accepted: ") + what);
}

int main() {
    printf("%-40s | %s\n", "case", "result");
    printf("%-40s-+-------\n", "----------------------------------------");

    // inkling2_loop: 24 stored layers, core [6, 18), 3 passes
    {
        llama_hparams h = make_hparams(24);
        h.expand_loop_slots(6, 18, 3);

        if (h.n_layer_offload() != 24) {
            throw std::runtime_error("expected 24 layers holding weights");
        }
        if (h.n_layer_stored() != 24) {
            throw std::runtime_error("expected a file of 24 layers");
        }

        std::vector<int> phys;
        for (uint32_t il = 0; il < 24; ++il) {
            phys.push_back(il);
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (int il = 6; il < 18; ++il) {
                phys.push_back(il);
            }
        }

        test_expand(h, phys);
        printf("%-40s | %u slots\n", "inkling2_loop core [6,18) x3", h.n_layer_all);
    }

    // nanbeige: the whole model repeats
    {
        llama_hparams h = make_hparams(2);
        h.expand_loop_slots(0, 2, 2);

        if (h.n_layer_offload() != 2) {
            throw std::runtime_error("expected 2 layers holding weights");
        }
        if (h.n_layer_stored() != 2) {
            throw std::runtime_error("expected a file of 2 layers");
        }

        test_expand(h, { 0, 1, 0, 1 });
        printf("%-40s | %u slots\n", "nanbeige 2 layers x2", h.n_layer_all);
    }

    // metis16: the file already stores one set of cache slots per pass, so the layouts it stores repeat
    {
        llama_hparams h = make_hparams(4);
        for (uint32_t il = 2; il < 4; ++il) {
            h.n_head_kv_arr[il] = h.n_head_kv_arr[il - 2];
            h.n_ff_arr[il]      = h.n_ff_arr[il - 2];
            h.is_swa_impl[il]   = h.is_swa_impl[il - 2];
            h.is_recr_impl[il]  = h.is_recr_impl[il - 2];
        }

        h.set_loop_slots(2, 2);

        if (h.n_layer_all != 4) {
            throw std::runtime_error("the slots of this file must not be expanded");
        }
        if (h.n_layer_offload() != 2) {
            throw std::runtime_error("expected 2 layers holding weights");
        }
        if (h.n_layer_stored() != 4) {
            throw std::runtime_error("expected a file of 4 layers, this one stores a set per pass");
        }

        test_expand(h, { 0, 1, 0, 1 });
        printf("%-40s | %u slots\n", "metis16 4 slots / 2 passes", h.n_layer_all);
    }

    // a model without a loop visits each stored layer once, including nextn layers
    {
        llama_hparams h = make_hparams(8);

        for (uint32_t il = 0; il < 8; ++il) {
            if (h.layer_phys(il) != (int) il) {
                throw std::runtime_error("a model without a loop runs each layer itself");
            }
        }
        if (h.n_layer_offload() != 8) {
            throw std::runtime_error("expected 8 layers holding weights");
        }
        if (h.n_layer_stored() != 8) {
            throw std::runtime_error("expected a file of 8 layers");
        }

        llama_hparams nextn = make_hparams(10);
        nextn.n_layer_nextn = 2;
        nextn.default_loop_geometry();
        if (nextn.n_layer_offload() != 10) {
            throw std::runtime_error("expected the nextn layers to hold weights too");
        }

        printf("%-40s | ok\n", "no loop");
    }

    // the metadata comes from the file, so nothing below may reach the arrays
    expect_error("loop over a pass count of 0",      [] { make_hparams(4).expand_loop_slots(0, 4, 0); });
    expect_error("empty loop core",                  [] { make_hparams(4).expand_loop_slots(2, 2, 2); });
    expect_error("loop core past the layers",        [] { make_hparams(4).expand_loop_slots(0, 5, 2); });
    expect_error("loop past LLAMA_MAX_LAYERS",       [] { make_hparams(2).expand_loop_slots(0, 2, 1000); });
    expect_error("loop over a model with nextn",     [] { llama_hparams h = make_hparams(4); h.n_layer_nextn = 1; h.expand_loop_slots(0, 4, 2); });
    expect_error("slots that are not whole passes",  [] { make_hparams(3).set_loop_slots(2, 2); });

    return 0;
}

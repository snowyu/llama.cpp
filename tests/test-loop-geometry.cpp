// geometry of looped (recurrent-depth) models: which stored layer a cache slot runs, how many layers
// hold weights, and how many layers a file has to describe. no model file is needed.
#include "llama-hparams.h"
#include "llama-arch.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// every per-layer property that decides what a cache slot runs. the list mirrors
// llama_hparams::match_loop_slot_layouts: a property missing here is a property nothing checks, a property
// missing there is a slot running weights it cannot run
template <typename H, typename F>
static void each_slot_layout(H & h, F && f) {
    f("head count",                 h.n_head_arr);
    f("kv head count",              h.n_head_kv_arr);
    f("feed-forward size",          h.n_ff_arr);
    f("expert feed-forward size",   h.n_ff_exp_arr);
    f("experts used",               h.n_expert_used_arr);
    f("rope pattern",               h.rope_pattern);
    f("sliding window",             h.is_swa_impl);
    f("recurrent layer",            h.is_recr_impl);
    f("full indexer",               h.is_indexer_full_impl);
    f("PLE layer",                  h.is_ple_impl);
    f("compress ratio",             h.dsv4_compress_ratios);
    f("deepstack mapping",          h.deepstack_mapping_arr);
    f("xielu alpha n",              h.xielu_alpha_n);
    f("xielu alpha p",              h.xielu_alpha_p);
    f("xielu beta",                 h.xielu_beta);
    f("xielu eps",                  h.xielu_eps);
    f("swiglu clamp",               h.swiglu_clamp);
    f("swiglu clamp expert",        h.swiglu_clamp_exp);
    f("swiglu clamp shared expert", h.swiglu_clamp_shexp);
}

static llama_hparams make_hparams(uint32_t n_layer) {
    llama_hparams h;

    h.n_layer_all = n_layer;

    std::iota(h.kv_source_impl.begin(), h.kv_source_impl.end(), 0); // as load_hparams leaves it

    // a value unique to each layer, so a layout that was not repeated is visible
    each_slot_layout(h, [&] (const char *, auto & a) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            if constexpr (std::is_scalar_v<std::decay_t<decltype(a[il])>>) {
                a[il] = il + 1;
            } else {
                a[il] = il % 2 == 0; // the PLE layers
            }
        }
    });

    h.default_loop_geometry();

    return h;
}

// the order the trunk runs its steps, by the layer each step runs: [from, to) run once, [from, to) x passes
// run the core once per pass
struct run_range {
    int from;
    int to;
    int times = 1;
};

static std::vector<int> core_then_tails(const std::vector<run_range> & ranges) {
    std::vector<int> order;

    for (const auto & r : ranges) {
        for (int t = 0; t < r.times; ++t) {
            for (int il = r.from; il < r.to; ++il) {
                order.push_back(il);
            }
        }
    }

    return order;
}

// the walk a trunk graph takes: every step runs a cache slot of its own, and no slot is run twice
static void test_trunk_walk(const llama_hparams & h, const std::vector<int> & expect_phys) {
    if (h.n_layer() != expect_phys.size()) {
        throw std::runtime_error("the trunk runs " + std::to_string(h.n_layer()) + " steps, expected " + std::to_string(expect_phys.size()));
    }

    std::vector<bool> seen(h.n_layer_all, false);

    for (uint32_t step = 0; step < h.n_layer(); ++step) {
        const uint32_t slot = h.trunk_slot(step);

        if (slot >= h.n_layer_all) {
            throw std::runtime_error("step " + std::to_string(step) + " runs slot " + std::to_string(slot) + ", past the " + std::to_string(h.n_layer_all) + " slots");
        }
        if (seen[slot]) {
            throw std::runtime_error("step " + std::to_string(step) + " runs slot " + std::to_string(slot) + " twice");
        }

        seen[slot] = true;

        if (h.layer_phys(slot) != expect_phys[step]) {
            throw std::runtime_error("step " + std::to_string(step) + " runs layer " + std::to_string(h.layer_phys(slot)) + ", expected " + std::to_string(expect_phys[step]));
        }
    }
}

// where the model's carry takes the state entering a pass and leaves the state one pass produced: the places a
// graph reads and writes the carried state. a loop that carries nothing has none of them
static void test_pass_bounds(const llama_hparams & h, const std::vector<int> & starts, const std::vector<int> & ends) {
    std::vector<bool> want_start(h.n_layer(), false);
    std::vector<bool> want_end(h.n_layer(), false);

    for (int step : starts) {
        want_start[step] = true;
    }
    for (int step : ends) {
        want_end[step] = true;
    }

    for (uint32_t step = 0; step < h.n_layer(); ++step) {
        if (h.is_pass_entry(step) != want_start[step]) {
            throw std::runtime_error("step " + std::to_string(step) + " " +
                    (h.is_pass_entry(step) ? "starts" : "does not start") + " a pass");
        }
        if (h.is_pass_exit(step) != want_end[step]) {
            throw std::runtime_error("step " + std::to_string(step) + " " +
                    (h.is_pass_exit(step) ? "ends" : "does not end") + " a pass");
        }
    }

    // a carry with weights picks its gates by the pass a step stands in and the passes left after it, so the walk
    // has to be able to say which pass it stands in: entry, middle and exit of every pass
    if (h.loop.carry != LLAMA_LOOP_CARRY_NONE) {
        const uint32_t len = h.loop.core_end - h.loop.core_start;

        for (uint32_t pass = 0; pass < h.loop.passes; ++pass) {
            for (uint32_t off : { 0u, len / 2, len - 1 }) {
                const uint32_t step = h.loop.core_start + pass * len + off;

                if (h.loop_pass(step) != pass) {
                    throw std::runtime_error("step " + std::to_string(step) + " runs pass " +
                            std::to_string(h.loop_pass(step)) + ", not " + std::to_string(pass));
                }
            }
        }
    }
}

// a file that describes every cache slot: copy the layout of the layer each slot repeats, so the
// geometry under test is the one such a file can have
static void repeat_layout(llama_hparams & h, const std::vector<int> & expect_phys) {
    for (uint32_t il = 0; il < h.n_layer_all; ++il) {
        const uint32_t p = expect_phys[il];

        each_slot_layout(h, [&] (const char *, auto & a) { a[il] = a[p]; });
    }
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
    }

    // every slot runs the layout of the layer whose weights it shares, kept at the slot that runs that layer
    each_slot_layout(h, [&] (const char * what, const auto & a) {
        for (uint32_t il = 0; il < n_slot; ++il) {
            if (a[il] != a[h.slot_for_stored(expect_phys[il])]) {
                throw std::runtime_error("slot " + std::to_string(il) + " does not repeat the " + what + " of layer " + std::to_string(expect_phys[il]));
            }
        }
    });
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
        test_trunk_walk(h, core_then_tails({ {0, 6}, {6, 18, 3}, {18, 24} }));
        if (h.loop.keys != LLAMA_LOOP_KEYS_CORE) {
            throw std::runtime_error("a file naming its loop core has to save it back that way");
        }
        printf("%-40s | %u slots\n", "inkling2_loop core [6,18) x3", h.n_layer_all);
    }

    // nanbeige: the whole model repeats
    {
        llama_hparams h = make_hparams(2);
        h.expand_loop_slots(0, 2, 2, LLAMA_LOOP_KEYS_NUM_LOOPS);

        if (h.n_layer_offload() != 2) {
            throw std::runtime_error("expected 2 layers holding weights");
        }
        if (h.n_layer_stored() != 2) {
            throw std::runtime_error("expected a file of 2 layers");
        }

        test_expand(h, { 0, 1, 0, 1 });
        if (h.loop.keys != LLAMA_LOOP_KEYS_NUM_LOOPS) {
            throw std::runtime_error("a file naming its loop by num_loops has to save it back that way");
        }
        printf("%-40s | %u slots\n", "nanbeige 2 layers x2", h.n_layer_all);
    }

    // metis16: the file already stores one set of cache slots per pass, so the layouts it stores repeat
    {
        llama_hparams h = make_hparams(4);
        repeat_layout(h, { 0, 1, 0, 1 });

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
        if (h.loop.keys != LLAMA_LOOP_KEYS_NONE) {
            throw std::runtime_error("a file storing a slot per pass has no loop key to save back");
        }
        printf("%-40s | %u slots\n", "metis16 4 slots / 2 passes", h.n_layer_all);
    }

    // a file whose pass runs a low stack of 2 layers twice, then a high stack of 2 layers once
    {
        const std::vector<uint32_t> cycle = { 0, 1, 0, 1, 2, 3 };

        std::vector<int> phys;
        for (int pass = 0; pass < 2; ++pass) {
            phys.insert(phys.end(), cycle.begin(), cycle.end());
        }

        llama_hparams h = make_hparams(12);
        repeat_layout(h, phys);

        h.set_loop_slots(4, 2, cycle.data(), cycle.size());

        if (h.n_layer_all != 12) {
            throw std::runtime_error("the slots of this file must not be expanded");
        }
        if (h.n_layer_offload() != 4) {
            throw std::runtime_error("expected 4 layers holding weights");
        }
        if (h.n_layer_stored() != 12) {
            throw std::runtime_error("expected a file of 12 layers, this one stores a set per pass");
        }

        test_expand(h, phys);
        printf("%-40s | %u slots\n", "two stacks of 2, 2 passes", h.n_layer_all);
    }

    // a looped model that also carries nextn / MTP layers: qwen4exp as a converted Loop4-HC would have it,
    // 40 layers + 1 nextn block, core [12, 28) run 4 times. the nextn layer keeps the slot its file names it by
    // and runs itself, so the trunk walks around it
    {
        llama_hparams h = make_hparams(41);
        h.n_layer_nextn = 1;
        h.expand_loop_slots(12, 28, 4);

        if (h.n_layer() != 88) {
            throw std::runtime_error("expected 40 stored layers plus 48 cache slots");
        }
        if (h.n_layer_offload() != 41) {
            throw std::runtime_error("expected the 40 shared layers and the nextn layer to hold weights");
        }
        if (h.n_layer_stored() != 41) {
            throw std::runtime_error("expected a file of 41 layers");
        }
        if (h.n_layer_main() != 40 || h.layer_nextn(0) != 88 || h.layer_nextn_stored(0) != 40 || h.layer_phys(88) != 40) {
            throw std::runtime_error("expected the nextn slot after the trunk's, naming block 40");
        }
        // make_hparams gives every stored layer a layout of its own: the nextn layer's moved to its slot, and
        // the slot the file named it by now runs a pass of the core
        if (h.n_head_arr[88] != 41 || h.n_head_arr[40] != 13) {
            throw std::runtime_error("expected the nextn layout to move to its slot, leaving block 40 to the loop");
        }
        if (h.loop.keys != LLAMA_LOOP_KEYS_CORE) {
            throw std::runtime_error("a file naming its loop core has to save it back that way");
        }

        std::vector<int> phys;
        for (int il = 0; il < 40; ++il) {
            phys.push_back(il);
        }
        for (int pass = 1; pass < 4; ++pass) {
            for (int il = 12; il < 28; ++il) {
                phys.push_back(il);
            }
        }
        phys.push_back(40); // the nextn slot

        test_expand(h, phys);
        test_trunk_walk(h, core_then_tails({ {0, 12}, {12, 28, 4}, {28, 40} }));
        test_pass_bounds(h, {}, {}); // nothing carries between these passes, so the walk has no place to do it
        printf("%-40s | %u slots\n", "40 layers + nextn, core [12,28) x4", h.n_layer_all);
    }

    // more than one nextn layer, and a loop over every layer: the nextn layers keep their slots and the trunk
    // runs the passes over the layers before them
    {
        llama_hparams h = make_hparams(6);
        h.n_layer_nextn = 2;
        h.expand_loop_slots(0, 4, 3);

        if (h.n_layer() != 12 || h.n_layer_stored() != 6 || h.n_layer_offload() != 6) {
            throw std::runtime_error("expected 12 cache slots over a file of 6 layers");
        }
        if (h.layer_nextn(0) != 12 || h.layer_nextn(1) != 13 ||
                h.layer_nextn_stored(0) != 4 || h.layer_nextn_stored(1) != 5) {
            throw std::runtime_error("expected the nextn slots after the trunk's, naming blocks 4 and 5");
        }

        std::vector<int> phys = { 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5 };

        test_expand(h, phys);
        test_trunk_walk(h, core_then_tails({ {0, 4, 3} }));
        printf("%-40s | %u slots\n", "4 layers + 2 nextn, all x3", h.n_layer_all);
    }

    // the other dialect, where the file stores a set of cache slots per pass: the nextn layer is the block
    // after the slots it stores, and no pass runs it
    {
        llama_hparams h = make_hparams(5);
        h.n_layer_nextn = 1;
        repeat_layout(h, { 0, 1, 0, 1, 4 });

        h.set_loop_slots(2, 2);

        if (h.n_layer_offload() != 3) {
            throw std::runtime_error("expected 2 shared layers plus the nextn layer to hold weights");
        }
        if (h.n_layer_stored() != 5) {
            throw std::runtime_error("expected a file of 4 cache slots and a nextn layer");
        }
        if (h.n_layer_main() != 4 || h.layer_nextn(0) != 4) {
            throw std::runtime_error("expected the nextn layer to follow the stored cache slots");
        }

        test_expand(h, { 0, 1, 0, 1, 4 });
        printf("%-40s | %u slots\n", "2 layers x2 + nextn", h.n_layer_all);
    }

    // the carry a loop runs between its passes: the trunk walks the same steps, but the state entering each
    // pass after the first is the state that entered the core, moved towards the state the pass before it left
    {
        llama_hparams h = make_hparams(24);
        h.expand_loop_slots(6, 18, 3);
        h.set_loop_carry(LLAMA_LOOP_CARRY_FIXED, 0.5f);

        if (h.loop.carry != LLAMA_LOOP_CARRY_FIXED || h.loop.carry_gain != 0.5f) {
            throw std::runtime_error("expected the carry the file named");
        }
        if (strcmp(llama_loop_carry_name(h.loop.carry), "fixed") != 0) {
            throw std::runtime_error("a loaded carry has to be saved back under the name that loaded it");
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

        // the carry moves no slot and adds no step: it only decides what state a pass starts from
        test_expand(h, phys);
        test_trunk_walk(h, core_then_tails({ {0, 6}, {6, 18, 3}, {18, 24} }));
        test_pass_bounds(h, { 6, 18, 30 }, { 17, 29, 41 });
        printf("%-40s | fixed carry over 3 passes\n", "core [6,18) x3 with a carry");
    }

    // the same carry on a model that also has nextn layers: the trunk walks around the nextn slots, so the
    // pass boundaries stay where the core is in the walk
    {
        llama_hparams h = make_hparams(41);
        h.n_layer_nextn = 1;
        h.expand_loop_slots(12, 28, 4);
        h.set_loop_carry(LLAMA_LOOP_CARRY_FIXED, 0.25f);

        test_pass_bounds(h, { 12, 28, 44, 60 }, { 27, 43, 59, 75 });
        printf("%-40s | 4 passes over 16 of the 40 layers\n", "40 layers + nextn with a carry");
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
        if (nextn.n_layer_stored() != 10) {
            throw std::runtime_error("expected a file that describes the nextn layers too");
        }
        if (nextn.n_layer_main() != 8 || nextn.layer_nextn(0) != 8 || nextn.layer_nextn(1) != 9) {
            throw std::runtime_error("expected the nextn layers to sit after the layers the model runs");
        }
        for (uint32_t i = 0; i < nextn.n_layer_nextn; ++i) {
            if (nextn.layer_phys(nextn.layer_nextn(i)) != (int) nextn.layer_nextn(i)) {
                throw std::runtime_error("a nextn layer runs itself");
            }
        }

        printf("%-40s | ok\n", "no loop");
    }

    // the default for a nextn file runs after the arch took its nextn layers: n_layer_all no longer
    // equals n_layer(), and the identity must still cover every slot the file describes - the saver
    // dedups by tensor pointer, so a zeroed visit map would save layer 0 once per slot
    {
        llama_hparams h;
        h.n_layer_all = 10;
        h.n_layer_nextn = 2;
        h.default_loop_geometry();
        if (h.n_layer_stored() != 10 || h.n_layer_offload() != 10) {
            throw std::runtime_error("expected the nextn file to describe and run every layer");
        }
        for (uint32_t slot = 0; slot < h.n_layer_all; ++slot) {
            if (h.layer_phys(slot) != (int) slot) {
                throw std::runtime_error("expected every slot of a nextn file to run itself");
            }
        }

        // and the default must leave a visit map the arch declared alone
        llama_hparams g = make_hparams(24);
        g.expand_loop_slots(6, 18, 3);
        const auto declared_map = g.loop.slot_phys;
        g.default_loop_geometry();
        if (g.loop.slot_phys != declared_map) {
            throw std::runtime_error("the default never rewrites a declared visit map");
        }

        printf("%-40s | ok\n", "nextn file, default visit map");
    }

    // the metadata comes from the file, so nothing below may reach the arrays
    expect_error("loop over a pass count of 0",      [] { make_hparams(4).expand_loop_slots(0, 4, 0); });
    expect_error("empty loop core",                  [] { make_hparams(4).expand_loop_slots(2, 2, 2); });
    expect_error("loop core past the layers",        [] { make_hparams(4).expand_loop_slots(0, 5, 2); });
    expect_error("loop past LLAMA_MAX_LAYERS",       [] { make_hparams(2).expand_loop_slots(0, 2, 1000); });
    const auto with_nextn = [] (uint32_t n_layer_all, uint32_t n_nextn) {
        llama_hparams h = make_hparams(n_layer_all);
        h.n_layer_nextn = n_nextn;
        return h;
    };

    expect_error("loop core over the nextn layer",   [&] { with_nextn(4, 1).expand_loop_slots(0, 4, 2); });
    expect_error("cycle that runs the nextn layer",  [&] { with_nextn(5, 1).set_loop_slots(5, 1); });
    expect_error("slots that are not whole passes",  [] { make_hparams(3).set_loop_slots(2, 2); });
    expect_error("pass over no layers",              [] { make_hparams(4).set_loop_slots(0, 1); });

    const std::vector<uint32_t> cycle  = { 0, 1, 2, 3 };
    const std::vector<uint32_t> beyond = { 0, 4 };   // a stack the file does not store
    const std::vector<uint32_t> unused = { 0, 1 };   // 2 and 3 are stored but never run

    // a file of two passes over the cycle
    const auto two_passes = [] (const std::vector<uint32_t> & c, uint32_t n_phys) {
        return [&] { make_hparams(c.size() * 2).set_loop_slots(n_phys, 2, c.data(), c.size()); };
    };

    expect_error("cycle that is not whole passes",   [&] { make_hparams(6).set_loop_slots(4, 2, cycle.data(), cycle.size()); });
    expect_error("a pass over an unstored layer",    two_passes(beyond, 4));
    expect_error("stored layers no pass runs",       two_passes(unused, 4));

    // a slot sharing a layer's weights cannot describe a different shape, in any part of the layout
    const auto break_slot = [] (const std::function<void (llama_hparams &)> & break_field) {
        return [&] {
            llama_hparams h = make_hparams(4);
            repeat_layout(h, { 0, 1, 0, 1 });

            break_field(h); // slot 3 repeats layer 1

            h.set_loop_slots(2, 2);
        };
    };

    expect_error("a slot that does not repeat the shape",     break_slot([] (llama_hparams & h) { h.n_ff_arr[3]        = 999; }));
    expect_error("a slot that does not repeat the rope",      break_slot([] (llama_hparams & h) { h.rope_pattern[3]    = 0;   }));
    expect_error("a slot that is not the same PLE layer",     break_slot([] (llama_hparams & h) { h.is_ple_impl.set(3);      }));
    expect_error("a slot that does not repeat the pooling",   break_slot([] (llama_hparams & h) { h.swiglu_clamp[3]    = 1;   }));

    // the cache of a repeated layer belongs to the slot that runs it, or every pass reads one pass's cache
    expect_error("a repeated layer reading another layer's cache", [] {
        llama_hparams h = make_hparams(4);
        h.kv_source_impl[1] = 0;
        h.expand_loop_slots(0, 2, 2);
    });
    expect_error("a cache slot reading another layer's cache", [] {
        llama_hparams h = make_hparams(4);
        repeat_layout(h, { 0, 1, 0, 1 });
        h.kv_source_impl[3] = 0; // slot 3 repeats layer 1, but would read layer 0's cache
        h.set_loop_slots(2, 2);
    });

    // the carry of a loop is file-controlled too, and a carry that the code has no maths for is not a carry
    const auto carry = [] (const char * name) {
        enum llama_loop_carry kind = LLAMA_LOOP_CARRY_NONE;
        return llama_loop_carry_from_name(name, kind);
    };

    if (!carry("none") || !carry("fixed") || !carry("flat") || !carry("attn")) {
        throw std::runtime_error("the carry kinds this code can run have to load");
    }
    if (carry("attention") || carry("") || carry("Fixed")) {
        throw std::runtime_error("a carry this code has no maths for has to be rejected, not run as none");
    }
    printf("%-40s | none, fixed, flat and attn\n", "carry kinds");

    const auto with_carry = [] (uint32_t core_start, uint32_t core_end, uint32_t passes, float gain) {
        return [=] {
            llama_hparams h = make_hparams(24);
            h.expand_loop_slots(core_start, core_end, passes);
            h.set_loop_carry(LLAMA_LOOP_CARRY_FIXED, gain);
        };
    };

    expect_error("carry gain above 1",           with_carry(6, 18, 3, 1.5f));
    expect_error("carry gain below 0",           with_carry(6, 18, 3, -0.5f));
    expect_error("carry gain that is not a number", with_carry(6, 18, 3, std::nanf("")));
    expect_error("carry over one pass",          with_carry(6, 18, 1, 0.5f));

    // a carry that brings its own weights says how far it moves by those weights, so it has no gain to set:
    // the geometry it runs over is the same one a parameter-free carry runs over, whatever it carries between
    // the passes
    for (const enum llama_loop_carry kind : { LLAMA_LOOP_CARRY_FLAT, LLAMA_LOOP_CARRY_ATTN }) {
        llama_hparams h = make_hparams(24);
        h.expand_loop_slots(6, 18, 3);
        h.set_loop_carry(kind, 0.0f);

        if (h.loop.carry != kind) {
            throw std::runtime_error("expected the weighted carry the file named");
        }
        if (strcmp(llama_loop_carry_name(h.loop.carry), llama_loop_carry_name(kind)) != 0) {
            throw std::runtime_error("a loaded carry has to be saved back under the name that loaded it");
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
        test_pass_bounds(h, { 6, 18, 30 }, { 17, 29, 41 });
        printf("%-28s %-6s | the weights hold the gain, not a key\n",
                "weighted carry over 3 passes", llama_loop_carry_name(kind));
    }

    // a file that stores a set of cache slots per pass restarts where its slots say, not at a core boundary,
    // so a carry that restarts the trunk has nothing to restart in it
    expect_error("carry on a loop of stored slots", [] {
        llama_hparams h = make_hparams(4);
        repeat_layout(h, { 0, 1, 0, 1 });
        h.set_loop_slots(2, 2);
        h.set_loop_carry(LLAMA_LOOP_CARRY_FIXED, 0.5f);
    });

    // an `attn` carrier is a file somebody else made, so the names its tensors live under are the contract.
    // the flat family is locked end to end by the qwen4exp fixture in test-llama-archs; this locks the attn
    // family, which a fixture cannot hold alongside it (a model asks for the tensors of the carry it runs).
    // the two families are deliberately not spelled alike: an attn carry opens a fold with g_open / g_state and
    // a base gamma, a flat one with g_state and a kappa, and the entry side spells bases with `_base` while the
    // mixer side does not.
    struct { llm_tensor tensor; int bid; const char * name; } attn_names[] = {
        { LLM_TENSOR_LOOP_ENTRY_G_OPEN_BASE,   12, "blk.12.loop_entry_g_open_base.weight" },
        { LLM_TENSOR_LOOP_ENTRY_G_OPEN_PASS,   12, "blk.12.loop_entry_g_open_pass.weight" },
        { LLM_TENSOR_LOOP_ENTRY_G_OPEN_REM,    12, "blk.12.loop_entry_g_open_rem.weight" },
        { LLM_TENSOR_LOOP_ENTRY_QUERY,         12, "blk.12.loop_entry_q_proj.weight" },
        { LLM_TENSOR_LOOP_ENTRY_KEY,           12, "blk.12.loop_entry_k_proj.weight" },
        { LLM_TENSOR_LOOP_ENTRY_Q_PASS_EMB,    12, "blk.12.loop_entry_q_pass_emb.weight" },
        { LLM_TENSOR_LOOP_ENTRY_Q_REM_EMB,     12, "blk.12.loop_entry_q_rem_emb.weight" },
        { LLM_TENSOR_LOOP_ENTRY_SLOT_BIAS,     12, "blk.12.loop_entry_slot_bias.weight" },
        { LLM_TENSOR_LOOP_ENTRY_FIRST_BIAS,    12, "blk.12.loop_entry_anchor_logit_bias.weight" },
        { LLM_TENSOR_LOOP_MIX_G_STATE_BASE,    15, "blk.15.loop_g_state_base.weight" },
        { LLM_TENSOR_LOOP_MIX_G_STATE_PASS,    15, "blk.15.loop_g_state_pass.weight" },
        { LLM_TENSOR_LOOP_MIX_G_STATE_REM,     15, "blk.15.loop_g_state_rem.weight" },
        { LLM_TENSOR_LOOP_MIX_GAMMA_BASE,      15, "blk.15.loop_gamma_base.weight" },
        { LLM_TENSOR_LOOP_MIX_QUERY,           15, "blk.15.loop_q_proj.weight" },
        { LLM_TENSOR_LOOP_MIX_KEY,             15, "blk.15.loop_k_proj.weight" },
        { LLM_TENSOR_LOOP_MIX_Q_PASS_EMB,      15, "blk.15.loop_q_pass_emb.weight" },
        { LLM_TENSOR_LOOP_MIX_Q_REM_EMB,       15, "blk.15.loop_q_rem_emb.weight" },
        { LLM_TENSOR_LOOP_MIX_SLOT_BIAS,       15, "blk.15.loop_slot_bias.weight" },
        { LLM_TENSOR_LOOP_MIX_FIRST_BIAS,      15, "blk.15.loop_self_logit_bias.weight" },
    };

    for (const auto & w : attn_names) {
        const std::string got = LLM_TN(LLM_ARCH_QWEN4EXP)(w.tensor, "weight", w.bid).str();
        if (got != w.name) {
            throw std::runtime_error(std::string("a carrier writes its tensors under the names it wrote: ") +
                    "expected " + w.name + ", the table says " + got);
        }
    }
    printf("%-40s | %zu names\n", "attn carry tensor names",
            sizeof(attn_names) / sizeof(attn_names[0]));

    return 0;
}

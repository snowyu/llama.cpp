// which layers llama-fit picks when a device cannot keep all the tensors of every layer:
// the ones the model visits fewest first, ties by descending layer index, so a model without
// a loop keeps the back-to-front eviction it always had. the picks come back in ascending order,
// the lowest one overflows by a variable fraction, like the lowest partial layer used to
#include "fit.h"

#include <cstdio>
#include <vector>

static int n_fail = 0;

static void expect(const char * what, const std::vector<uint32_t> got, const std::vector<uint32_t> want) {
    if (got != want) {
        printf("FAIL %s: got [", what);
        for (uint32_t i : got) printf(" %u", i);
        printf(" ] want [");
        for (uint32_t i : want) printf(" %u", i);
        printf(" ]\n");
        n_fail++;
    }
}

int main(void) {
    // no loop: every layer visits once, eviction takes the end of the window first, as before
    std::vector<uint32_t> visits(24, 1);
    expect("flat n=4",  common_fit_overflow_layers(0, 24, 4, visits),  { 20, 21, 22, 23 });
    expect("flat win",  common_fit_overflow_layers(6, 10, 3, visits),  { 13, 14, 15 });

    // inkling-2-mini geometry: 24 layers, the core [6, 18) runs 3 passes
    visits.assign(24, 1);
    for (uint32_t il = 6; il < 18; ++il) {
        visits[il] = 3;
    }
    expect("loop n=4",  common_fit_overflow_layers(0, 24, 4, visits),  { 20, 21, 22, 23 });
    expect("loop n=8",  common_fit_overflow_layers(0, 24, 8, visits),  { 4, 5, 18, 19, 20, 21, 22, 23 });
    expect("loop n=12", common_fit_overflow_layers(0, 24, 12, visits), { 0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23 });
    expect("loop n=16", common_fit_overflow_layers(0, 24, 16, visits), { 0, 1, 2, 3, 4, 5, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 });
    // only the layers of the window are candidates, the ones below belong to another device
    expect("loop win",  common_fit_overflow_layers(6, 12, 2, visits),  { 16, 17 });
    // a window of cold layers alone still evicts from the end of the window
    expect("cold win",  common_fit_overflow_layers(18, 6, 3, visits),  { 21, 22, 23 });

    if (n_fail == 0) {
        printf("all OK\n");
    }
    return n_fail != 0;
}

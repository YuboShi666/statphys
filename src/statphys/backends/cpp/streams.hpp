#pragma once
#include <cstdint>

namespace streams {
// SplitMix64 maps path indices to distinct engine seeds, independent of scheduling.
inline uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

inline uint64_t path_seed(uint64_t seed, uint64_t index) {
    return mix(mix(seed)+index);
}
} // namespace streams

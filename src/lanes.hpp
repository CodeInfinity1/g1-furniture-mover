// Eight numbers side by side, one for each of eight robots. GCC and Clang turn every operation on
// them into SIMD instructions, on Intel, AMD and Apple processors alike.
#pragma once

inline constexpr int kLanes = 8;

using Lanes = float __attribute__((vector_size(kLanes * sizeof(float))));
using IntLanes = int __attribute__((vector_size(kLanes * sizeof(int))));

// e^x for x <= 0, right to about seven digits. The usual trick: x = n ln2 + r, a polynomial for e^r,
// and 2^n written straight into the exponent bits.
inline Lanes exp_of_negative(Lanes x) {
    const Lanes low = x - x - 87.0f;  // below this, the result is not a normal float any more
    x = x < low ? low : x;
    const IntLanes n = __builtin_convertvector(x * 1.44269504f - 0.5f, IntLanes);
    const Lanes whole = __builtin_convertvector(n, Lanes);
    const Lanes r = x - whole * 0.693359375f + whole * 2.12194440e-4f;
    const Lanes power =
        1.0f +
        r * (1.0f + r * (0.5f + r * (1.0f / 6 + r * (1.0f / 24 + r * (1.0f / 120 + r / 720.0f)))));
    return power * reinterpret_cast<Lanes>((n + 127) << 23);
}

inline Lanes elu(Lanes x) {
    return x > 0.0f ? x : exp_of_negative(x) - 1.0f;
}

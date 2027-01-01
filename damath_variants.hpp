#pragma once
// ============================================================================
// damath_variants.hpp — All 6 Official DepEd Damath Variants + Custom Sets
// ============================================================================
// Every variant's 12 chips are mapped to the EXACT val_idx slots used by
// Position::standard_start() so EVERY chip lands on its official DepEd (x,y):
//
//   Blue starting squares in Position::standard_start():
//     y=2: (1,2):idx 9  | (3,2):idx 6  | (5,2):idx 1  | (7,2):idx 4
//     y=1: (0,1):idx 0  | (2,1):idx 3  | (4,1):idx 10 | (6,1):idx 7
//     y=0: (1,0):idx 11 | (3,0):idx 8  | (5,0):idx 5  | (7,0):idx 2
//   Red starting squares (y=5,6,7) are the exact 180-degree rotation (7-x,7-y).
//
// Variants (exact x100 fixed-point, 1.00 = 100):
//   0: whole      — Official DepEd Whole Numbers (0..11)
//   1: integer    — Official DepEd Integer Damath (0, -1, 2, -3, ..., -11)
//   2: rational   — Official DepEd Rational Damath (0, -1/10, 2/10, ..., -11/10)
//   3: decimal    — Official DepEd Fraction/Decimal Damath (1/10..12/10)
//   4: radical    — Official DepEd Grade 9 Radical Damath (-9sqrt2..144sqrt8)
//   5: polynomial — Official DepEd Grade 10 Polynomial Damath (-3x^2y..78xy^2)
//   6: custom     — Randomized numeric chip sets (0.05..25.00, mixed signs)
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>

#include "damath_rules.hpp"

namespace damath_variants {

enum VariantId : uint8_t {
    VARIANT_WHOLE      = 0,
    VARIANT_INTEGER    = 1,
    VARIANT_RATIONAL   = 2,
    VARIANT_DECIMAL    = 3,
    VARIANT_RADICAL    = 4,
    VARIANT_POLYNOMIAL = 5,
    VARIANT_CUSTOM     = 6,
};

static constexpr uint8_t NUM_OFFICIAL_VARIANTS = 6;

inline const char* variant_name(uint8_t v) noexcept {
    switch (v) {
        case VARIANT_WHOLE:      return "whole";
        case VARIANT_INTEGER:    return "integer";
        case VARIANT_RATIONAL:   return "rational";
        case VARIANT_DECIMAL:    return "decimal";
        case VARIANT_RADICAL:    return "radical";
        case VARIANT_POLYNOMIAL: return "polynomial";
        case VARIANT_CUSTOM:     return "custom";
        default:                 return "unknown";
    }
}

inline bool parse_variant_name(const std::string& s, uint8_t& out_v) noexcept {
    if (s == "whole" || s == "counting")      { out_v = VARIANT_WHOLE; return true; }
    if (s == "integer" || s == "int")         { out_v = VARIANT_INTEGER; return true; }
    if (s == "rational" || s == "rat")        { out_v = VARIANT_RATIONAL; return true; }
    if (s == "decimal" || s == "fraction" || s == "dec") { out_v = VARIANT_DECIMAL; return true; }
    if (s == "radical" || s == "rad")         { out_v = VARIANT_RADICAL; return true; }
    if (s == "polynomial" || s == "poly")     { out_v = VARIANT_POLYNOMIAL; return true; }
    if (s == "custom")                        { out_v = VARIANT_CUSTOM; return true; }
    return false;
}

// Helper: evaluate official DepEd Grade 10 Polynomial Damath at (x, y) via
// exact ring/field homomorphism (default x=1, y=1 for deterministic Arena).
// Official Blue starting layout:
//   y=2: (1,2):-3x^2y [idx 9],  (3,2):-xy^2 [idx 6],  (5,2):6x [idx 1],    (7,2):10y [idx 4]
//   y=1: (0,1):-21xy^2 [idx 0], (2,1):-15x [idx 3],   (4,1):28y [idx 10],  (6,1):36x^2y [idx 7]
//   y=0: (1,0):-55x [idx 11],   (3,0):-45y [idx 8],   (5,0):66x^2y [idx 5],(7,0):78xy^2 [idx 2]
inline std::array<int32_t, 12> eval_polynomial_chips_x100(int32_t x, int32_t y) noexcept {
    const int32_t x2y = x * x * y;
    const int32_t xy2 = x * y * y;
    return {{
        -21 * xy2 * 100, // idx 0  -> (0,1): -21xy^2
          6 * x   * 100, // idx 1  -> (5,2): 6x
         78 * xy2 * 100, // idx 2  -> (7,0): 78xy^2
        -15 * x   * 100, // idx 3  -> (2,1): -15x
         10 * y   * 100, // idx 4  -> (7,2): 10y
         66 * x2y * 100, // idx 5  -> (5,0): 66x^2y
         -1 * xy2 * 100, // idx 6  -> (3,2): -xy^2
         36 * x2y * 100, // idx 7  -> (6,1): 36x^2y
        -45 * y   * 100, // idx 8  -> (3,0): -45y
         -3 * x2y * 100, // idx 9  -> (1,2): -3x^2y
         28 * y   * 100, // idx 10 -> (4,1): 28y
        -55 * x   * 100, // idx 11 -> (1,0): -55x
    }};
}

inline damath::RulesConfig make_variant_config(uint8_t variant_id, std::mt19937_64* rng = nullptr) noexcept {
    damath::RulesConfig cfg{};
    switch (variant_id) {
        case VARIANT_WHOLE:
            // Official DepEd Whole Damath (0..11) on exact Integer magnitude slots:
            //   y=2: 9, 6, 1, 4 | y=1: 0, 3, 10, 7 | y=0: 11, 8, 5, 2
            cfg.chip_vals_x100 = {{ 0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100 }};
            break;
        case VARIANT_INTEGER:
            // Official DepEd Integer Damath:
            //   y=2: -9, 6, -1, 4 | y=1: 0, -3, 10, -7 | y=0: -11, 8, -5, 2
            cfg.chip_vals_x100 = damath::default_integer_chips_x100();
            break;
        case VARIANT_RATIONAL:
            // Official DepEd Rational Damath (Integer / 10):
            //   y=2: -9/10, 6/10, -1/10, 4/10 | y=1: 0, -3/10, 10/10, -7/10 | y=0: -11/10, 8/10, -5/10, 2/10
            cfg.chip_vals_x100 = {{ 0, -10, 20, -30, 40, -50, 60, -70, 80, -90, 100, -110 }};
            break;
        case VARIANT_DECIMAL:
            // Official DepEd Fraction / Decimal Damath (1/10..12/10 = 0.1..1.2):
            //   y=2: 1.0, 0.7, 0.2, 0.5 | y=1: 0.1, 0.4, 1.1, 0.8 | y=0: 1.2, 0.9, 0.6, 0.3
            cfg.chip_vals_x100 = {{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120 }};
            break;
        case VARIANT_RADICAL:
            // Official DepEd Grade 9 Radical Damath mapped to exact standard_start() val_idx:
            //   y=2: (1,2):-9sqrt(2) [9],   (3,2):-sqrt(8) [6],    (5,2):4sqrt(18) [1],  (7,2):16sqrt(32) [4]
            //   y=1: (0,1):-49sqrt(8) [0],  (2,1):-25sqrt(18) [3], (4,1):36sqrt(32) [10],(6,1):64sqrt(2) [7]
            //   y=0: (1,0):-121sqrt(18)[11],(3,0):-81sqrt(32) [8], (5,0):100sqrt(2) [5], (7,0):144sqrt(8) [2]
            cfg.chip_vals_x100 = {{
                -13859, // idx 0  -> (0,1): -49sqrt(8)  = -138.5929
                  1697, // idx 1  -> (5,2): 4sqrt(18)   =  +16.9706
                 40729, // idx 2  -> (7,0): 144sqrt(8)  = +407.2935
                -10607, // idx 3  -> (2,1): -25sqrt(18) = -106.0660
                  9051, // idx 4  -> (7,2): 16sqrt(32)  =  +90.5097
                 14142, // idx 5  -> (5,0): 100sqrt(2)  = +141.4214
                  -283, // idx 6  -> (3,2): -sqrt(8)    =   -2.8284
                  9051, // idx 7  -> (6,1): 64sqrt(2)   =  +90.5097
                -45821, // idx 8  -> (3,0): -81sqrt(32) = -458.2052
                 -1273, // idx 9  -> (1,2): -9sqrt(2)   =  -12.7279
                 20365, // idx 10 -> (4,1): 36sqrt(32)  = +203.6468
                -51336, // idx 11 -> (1,0): -121sqrt(18)= -513.3595
            }};
            break;
        case VARIANT_POLYNOMIAL: {
            // Official DepEd Grade 10 Polynomial Damath:
            // Deterministic (x=1, y=1) when rng == nullptr (Arena / eval-bench),
            // or sampled non-zero (x, y) in {-2,-1,1,2} during self-play training!
            int32_t x = 1;
            int32_t y = 1;
            if (rng != nullptr) {
                static constexpr int32_t VALS[4] = { -2, -1, 1, 2 };
                std::uniform_int_distribution<int> d(0, 3);
                x = VALS[d(*rng)];
                y = VALS[d(*rng)];
            }
            cfg.chip_vals_x100 = eval_polynomial_chips_x100(x, y);
            break;
        }
        case VARIANT_CUSTOM:
        default: {
            // Randomized custom numeric chip set (scales from 0.20 to 25.00, mixed signs & <1)
            std::mt19937_64 local_rng(0xC05701ULL);
            std::mt19937_64& r = rng ? *rng : local_rng;
            std::uniform_int_distribution<int> mode_dist(0, 3);
            const int mode = mode_dist(r);
            int32_t max_mag = 1000;
            if (mode == 0) max_mag = 100;       // tiny fractional scale (0..1.00)
            else if (mode == 1) max_mag = 300;  // decimal scale (0..3.00)
            else if (mode == 2) max_mag = 1200; // integer/radical scale (0..12.00)
            else max_mag = 2500;                // large custom scale (0..25.00)

            const bool allow_neg = (std::uniform_int_distribution<int>(0, 3)(r) != 0); // 75% signed, 25% positive-only
            std::uniform_int_distribution<int32_t> val_dist(5, max_mag);
            cfg.chip_vals_x100[0] = 0; // keep one 0 chip for div-by-zero tactics
            for (int i = 1; i < 12; ++i) {
                int32_t v = val_dist(r);
                if (allow_neg && (std::uniform_int_distribution<int>(0, 1)(r) == 1)) v = -v;
                cfg.chip_vals_x100[i] = v;
            }
            break;
        }
    }
    return cfg;
}

// Curriculum mix across all 6 DepEd variants + Custom:
//   20% Integer | 15% Rational | 15% Whole | 10% Decimal | 15% Radical | 15% Polynomial | 10% Custom
inline uint8_t sample_curriculum_variant(std::mt19937_64& rng) noexcept {
    const int p = std::uniform_int_distribution<int>(0, 99)(rng);
    if (p < 20) return VARIANT_INTEGER;
    if (p < 35) return VARIANT_RATIONAL;
    if (p < 50) return VARIANT_WHOLE;
    if (p < 60) return VARIANT_DECIMAL;
    if (p < 75) return VARIANT_RADICAL;
    if (p < 90) return VARIANT_POLYNOMIAL;
    return VARIANT_CUSTOM;
}

inline uint64_t hash_chip_vals(const std::array<int32_t, 12>& vals) noexcept {
    uint64_t h = 0x517CC1B727220A95ULL;
    for (int i = 0; i < 12; ++i) {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(vals[i])) ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        h ^= x;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    }
    return h ^ (h >> 31);
}

} // namespace damath_variants

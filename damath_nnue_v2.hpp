#pragma once
// ============================================================================
// damath_nnue_v2.hpp — Stockfish-19-Style ~4.3 MB Universal Damath NNUE
// Supports BOTH legacy DNNUE002 (pure NNUE) AND DNNUE003 (Residual Material Skip)
// ============================================================================
// Architecture:
//   - Sparse Value-Bucket x Square Table: 4,096 x 512 int16 (4.19 MB)
//     feat = ((rel_color * 2 + is_dama) * 32 + val_bucket) * 32 + rel_sq
//   - Continuous Value Residual: 24 x 512 int16 (4 slots x 6 exact features)
//   - Dual-Perspective Accumulator: H = 512 (concat -> 1024) with SCReLU
//   - 4 Game-Phase Output LayerStacks: 1024 -> 32 (SCReLU) -> 1
//   - DNNUE003 Residual Skip (PSQT-style):
//       eval_x100 = exact_remaining_material_x100(pos, cfg) + nnue_residual_x100
//     Guarantees exact 1x/2x chip arithmetic on all-positive boards (Whole/Decimal)
//     while dedicating 100% of NNUE capacity to tactics, sign traps & positioning!
//   - Binary format: DNNUE002 / DNNUE003, exact 4,482,880 bytes (~4.28 MB), CRC32 verified
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "damath_rules.hpp"

namespace damath_nnue_v2 {

static constexpr char     MAGIC[8]         = {'D','N','N','U','E','0','0','2'};
static constexpr char     MAGIC_V3[8]      = {'D','N','N','U','E','0','0','3'};
static constexpr uint32_t INPUT_SIZE       = 4096;
static constexpr uint32_t CONT_SLOTS       = 24;   // 4 (color,dama) x 6 cont features
static constexpr uint32_t HIDDEN_SIZE      = 512;
static constexpr uint32_t L2_SIZE          = 32;
static constexpr uint32_t NUM_BUCKETS      = 4;
static constexpr int32_t  QA               = 255;
static constexpr int32_t  QB               = 64;
static constexpr int32_t  QC               = 64;
static constexpr int32_t  SCALE_MULT       = 10;   // eval_scale_x100 = 10 * board_scale_x100

static constexpr std::size_t HEADER_BYTES  = 48;
static constexpr std::size_t PAYLOAD_BYTES =
    (static_cast<std::size_t>(INPUT_SIZE) * HIDDEN_SIZE * sizeof(int16_t)) +
    (static_cast<std::size_t>(HIDDEN_SIZE) * sizeof(int16_t)) +
    (static_cast<std::size_t>(CONT_SLOTS) * HIDDEN_SIZE * sizeof(int16_t)) +
    (static_cast<std::size_t>(NUM_BUCKETS) * L2_SIZE * (HIDDEN_SIZE * 2) * sizeof(int16_t)) +
    (static_cast<std::size_t>(NUM_BUCKETS) * L2_SIZE * sizeof(int32_t)) +
    (static_cast<std::size_t>(NUM_BUCKETS) * L2_SIZE * sizeof(int16_t)) +
    (static_cast<std::size_t>(NUM_BUCKETS) * sizeof(int32_t));
static constexpr std::size_t EXPECTED_FILE_BYTES = HEADER_BYTES + PAYLOAD_BYTES; // 4,482,880

#pragma pack(push, 1)
struct HeaderV2 {
    char     magic[8];
    uint32_t input_size;
    uint32_t cont_slots;
    uint32_t hidden_size;
    uint32_t l2_size;
    uint32_t num_buckets;
    uint32_t qa;
    uint32_t qb;
    uint32_t qc;
    uint32_t scale_mult;
    uint32_t crc32;
};
#pragma pack(pop)
static_assert(sizeof(HeaderV2) == HEADER_BYTES, "HeaderV2 must be exact 48 bytes");

inline uint32_t compute_crc32(const uint8_t* data, std::size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

// Deterministic universal 32-bucket value quantizer (matches Python 1:1)
inline int value_to_bucket(int32_t val_x100, int32_t board_scale_x100) noexcept {
    if (val_x100 == 0) return 0;
    const bool neg = val_x100 < 0;
    const int32_t abs_v = neg ? -val_x100 : val_x100;
    const int32_t scale = (board_scale_x100 > 100) ? board_scale_x100 : 100;

    if (abs_v < 100) {
        // Sub-unit regime (0 < |v| < 1.00): 5 bins of width 20 -> 1..5 (pos) or 16..20 (neg)
        int bin = (abs_v - 1) / 20;
        if (bin > 4) bin = 4;
        return neg ? (16 + bin) : (1 + bin);
    }
    if (abs_v > scale) return 31;

    // Normalized magnitude in [0, 1] -> 10 bins -> 6..15 (pos) or 21..30 (neg)
    const double ratio = static_cast<double>(abs_v) / static_cast<double>(scale);
    int bin = static_cast<int>(ratio * 10.0);
    if (bin > 9) bin = 9;
    return neg ? (21 + bin) : (6 + bin);
}

// 6 exact continuous value features per piece (matches Python 1:1)
inline void compute_cont_features(int32_t val_x100, int32_t board_scale_x100, float out[6]) noexcept {
    const float scale = static_cast<float>((board_scale_x100 > 100) ? board_scale_x100 : 100);
    const float norm = std::clamp(static_cast<float>(val_x100) / scale, -1.5f, 1.5f);
    const float abs_v = std::fabs(static_cast<float>(val_x100));
    out[0] = norm;
    out[1] = std::fabs(norm);
    out[2] = (val_x100 > 0) ? 1.0f : ((val_x100 < 0) ? -1.0f : 0.0f);
    out[3] = std::log1p(abs_v * 0.01f) / 3.5f;
    out[4] = (val_x100 == 0) ? 1.0f : 0.0f;
    out[5] = (val_x100 != 0 && abs_v < 100.0f) ? 1.0f : 0.0f;
}

class NetworkV2 {
public:
    std::vector<int16_t> ft_weights;   // [4096 * 512]
    std::vector<int16_t> ft_bias;      // [512]
    std::vector<int16_t> cont_weights;
    std::vector<float>   cont_weights_f32; // [24 * 512]
    std::vector<int16_t> l1_weights;   // [4 * 32 * 1024]
    std::vector<int32_t> l1_bias;      // [4 * 32]
    std::vector<int16_t> l2_weights;   // [4 * 32]
    std::vector<int32_t> l2_bias;      // [4]

    int32_t qa = QA;
    int32_t qb = QB;
    int32_t qc = QC;
    int32_t scale_mult = SCALE_MULT;
    bool    residual_material = false; // true for DNNUE003, false for legacy DNNUE002
    bool    loaded = false;
    std::string err_;

    const std::string& last_error() const noexcept { return err_; }

    bool load_from_file(const std::string& path) {
        loaded = false;
        residual_material = false;
        err_.clear();
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) {
            err_ = "Cannot open file: " + path;
            return false;
        }
        std::fseek(fp, 0, SEEK_END);
        const long fsize = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        if (fsize != static_cast<long>(EXPECTED_FILE_BYTES)) {
            std::fclose(fp);
            err_ = "Unexpected file size: " + std::to_string(fsize) +
                   " (expected " + std::to_string(EXPECTED_FILE_BYTES) + ")";
            return false;
        }
        std::vector<uint8_t> buf(EXPECTED_FILE_BYTES);
        if (std::fread(buf.data(), 1, EXPECTED_FILE_BYTES, fp) != EXPECTED_FILE_BYTES) {
            std::fclose(fp);
            err_ = "Short read on " + path;
            return false;
        }
        std::fclose(fp);

        HeaderV2 hdr{};
        std::memcpy(&hdr, buf.data(), HEADER_BYTES);
        if (std::memcmp(hdr.magic, MAGIC_V3, 8) == 0) {
            residual_material = true;
        } else if (std::memcmp(hdr.magic, MAGIC, 8) == 0) {
            residual_material = false;
        } else {
            err_ = "Invalid magic (expected DNNUE002 or DNNUE003)";
            return false;
        }
        if (hdr.input_size != INPUT_SIZE || hdr.cont_slots != CONT_SLOTS ||
            hdr.hidden_size != HIDDEN_SIZE || hdr.l2_size != L2_SIZE ||
            hdr.num_buckets != NUM_BUCKETS) {
            err_ = "Dimension mismatch in DNNUE header";
            return false;
        }
        const uint32_t calc_crc = compute_crc32(buf.data() + HEADER_BYTES, PAYLOAD_BYTES);
        if (calc_crc != hdr.crc32) {
            err_ = "CRC32 mismatch in DNNUE file";
            return false;
        }

        qa = static_cast<int32_t>(hdr.qa);
        qb = static_cast<int32_t>(hdr.qb);
        qc = static_cast<int32_t>(hdr.qc);
        scale_mult = static_cast<int32_t>(hdr.scale_mult);

        ft_weights.resize(static_cast<std::size_t>(INPUT_SIZE) * HIDDEN_SIZE);
        ft_bias.resize(HIDDEN_SIZE);
        cont_weights.resize(static_cast<std::size_t>(CONT_SLOTS) * HIDDEN_SIZE);
        l1_weights.resize(static_cast<std::size_t>(NUM_BUCKETS) * L2_SIZE * (HIDDEN_SIZE * 2));
        l1_bias.resize(static_cast<std::size_t>(NUM_BUCKETS) * L2_SIZE);
        l2_weights.resize(static_cast<std::size_t>(NUM_BUCKETS) * L2_SIZE);
        l2_bias.resize(NUM_BUCKETS);

        const uint8_t* ptr = buf.data() + HEADER_BYTES;
        auto read_vec = [&](auto& vec) {
            const std::size_t bytes = vec.size() * sizeof(vec[0]);
            std::memcpy(vec.data(), ptr, bytes);
            ptr += bytes;
        };
        read_vec(ft_weights);
        read_vec(ft_bias);
        read_vec(cont_weights);
        read_vec(l1_weights);
        read_vec(l1_bias);
        read_vec(l2_weights);
        read_vec(l2_bias);

        cont_weights_f32.resize(cont_weights.size());
        for (std::size_t i = 0; i < cont_weights.size(); ++i) {
            cont_weights_f32[i] = static_cast<float>(cont_weights[i]);
        }
        loaded = true;
        return true;
    }

    // Fast SIMD-vectorized fixed-point inference (mathematically equivalent to Python ref)
    int32_t evaluate(const damath::Position& pos, const damath::RulesConfig& cfg) const noexcept {
        if (!loaded) return 0;

        int32_t acc_stm[HIDDEN_SIZE];
        int32_t acc_opp[HIDDEN_SIZE];
        const int16_t* __restrict__ fb = ft_bias.data();
        for (uint32_t h = 0; h < HIDDEN_SIZE; ++h) {
            const int32_t b = fb[h];
            acc_stm[h] = b;
            acc_opp[h] = b;
        }

        // Factor continuous features linearly across pieces (24 floats instead of 24*512*2 lrintf calls!)
        float cont_stm[CONT_SLOTS] = {};
        float cont_opp[CONT_SLOTS] = {};

        const int32_t bscale = cfg.board_scale_x100();
        const uint8_t stm = pos.stm;
        const uint8_t opp = stm ^ 1u;
        int total_pieces = 0;
        int64_t mat_stm = 0;
        int64_t mat_opp = 0;

        const int16_t* __restrict__ ft_base = ft_weights.data();
        uint32_t occ = pos.bb_blue | pos.bb_red;
        while (occ) {
            const int sq = std::countr_zero(occ);
            occ &= occ - 1;
            const uint8_t p = pos.sq_piece[sq];
            if (p == damath::EMPTY_SQ) continue;
            ++total_pieces;

            const uint8_t color = (p >> 5) & 1u;
            const uint8_t is_dama = (p >> 4) & 1u;
            const uint8_t val_idx = p & 0x0Fu;
            const int32_t val_x100 = cfg.chip_vals_x100[val_idx];
            const int vbucket = value_to_bucket(val_x100, bscale);

            const int64_t piece_mat = is_dama ? (static_cast<int64_t>(val_x100) * 2) : static_cast<int64_t>(val_x100);
            if (color == stm) mat_stm += piece_mat;
            else              mat_opp += piece_mat;

            float cf[6];
            compute_cont_features(val_x100, bscale, cf);

            // STM perspective (pure SIMD int16 -> int32 accumulation)
            const int rel_c_stm = (color == stm) ? 0 : 1;
            const int rel_sq_stm = (stm == 0) ? sq : (31 - sq);
            const int slot_stm = rel_c_stm * 2 + static_cast<int>(is_dama);
            const int feat_stm = (slot_stm * 32 + vbucket) * 32 + rel_sq_stm;
            const int16_t* __restrict__ fw_stm = ft_base + static_cast<std::size_t>(feat_stm) * HIDDEN_SIZE;

            // OPP perspective (pure SIMD int16 -> int32 accumulation)
            const int rel_c_opp = rel_c_stm ^ 1;
            const int rel_sq_opp = (opp == 0) ? sq : (31 - sq);
            const int slot_opp = rel_c_opp * 2 + static_cast<int>(is_dama);
            const int feat_opp = (slot_opp * 32 + vbucket) * 32 + rel_sq_opp;
            const int16_t* __restrict__ fw_opp = ft_base + static_cast<std::size_t>(feat_opp) * HIDDEN_SIZE;

            for (uint32_t h = 0; h < HIDDEN_SIZE; ++h) {
                acc_stm[h] += static_cast<int32_t>(fw_stm[h]);
                acc_opp[h] += static_cast<int32_t>(fw_opp[h]);
            }

            float* cs = cont_stm + slot_stm * 6;
            float* co = cont_opp + slot_opp * 6;
            for (int k = 0; k < 6; ++k) {
                cs[k] += cf[k];
                co[k] += cf[k];
            }
        }

        // Apply only non-zero continuous slots ONCE per board (vectorized float FMA)
        float facc_stm[HIDDEN_SIZE] = {};
        float facc_opp[HIDDEN_SIZE] = {};
        const float* __restrict__ cw_base = cont_weights_f32.data();
        for (uint32_t k = 0; k < CONT_SLOTS; ++k) {
            const float c_s = cont_stm[k];
            if (c_s != 0.0f) {
                const float* __restrict__ cw = cw_base + static_cast<std::size_t>(k) * HIDDEN_SIZE;
                for (uint32_t h = 0; h < HIDDEN_SIZE; ++h) facc_stm[h] += c_s * cw[h];
            }
            const float c_o = cont_opp[k];
            if (c_o != 0.0f) {
                const float* __restrict__ cw = cw_base + static_cast<std::size_t>(k) * HIDDEN_SIZE;
                for (uint32_t h = 0; h < HIDDEN_SIZE; ++h) facc_opp[h] += c_o * cw[h];
            }
        }

        // SCReLU on concatenated dual accumulator
        int16_t h1_q[HIDDEN_SIZE * 2];
        const int32_t qa_i = qa;
        for (uint32_t h = 0; h < HIDDEN_SIZE; ++h) {
            const int32_t a_raw = acc_stm[h] + static_cast<int32_t>(facc_stm[h]);
            const int32_t a = std::clamp(a_raw, 0, qa_i);
            h1_q[h] = static_cast<int16_t>((a * a) / qa_i);

            const int32_t b_raw = acc_opp[h] + static_cast<int32_t>(facc_opp[h]);
            const int32_t b = std::clamp(b_raw, 0, qa_i);
            h1_q[HIDDEN_SIZE + h] = static_cast<int16_t>((b * b) / qa_i);
        }

        const int bucket = std::clamp((std::max(1, total_pieces) - 1) / 6, 0, static_cast<int>(NUM_BUCKETS - 1));
        const int16_t* __restrict__ l1w_base = l1_weights.data() + static_cast<std::size_t>(bucket) * L2_SIZE * (HIDDEN_SIZE * 2);
        const int32_t* __restrict__ l1b_base = l1_bias.data() + static_cast<std::size_t>(bucket) * L2_SIZE;
        const int16_t* __restrict__ l2w_base = l2_weights.data() + static_cast<std::size_t>(bucket) * L2_SIZE;
        const int32_t  l2b      = l2_bias[static_cast<std::size_t>(bucket)];

        int64_t out_raw = l2b;
        for (uint32_t j = 0; j < L2_SIZE; ++j) {
            const int16_t* __restrict__ row = l1w_base + static_cast<std::size_t>(j) * (HIDDEN_SIZE * 2);
            int32_t dot = l1b_base[j];
            for (uint32_t i = 0; i < HIDDEN_SIZE * 2; ++i) {
                dot += static_cast<int32_t>(h1_q[i]) * static_cast<int32_t>(row[i]);
            }
            const int32_t l1_pre = dot / qb;
            const int32_t c = std::clamp(l1_pre, 0, qa_i);
            const int32_t h2_q = (c * c) / qa_i;
            out_raw += static_cast<int64_t>(h2_q) * static_cast<int64_t>(l2w_base[j]);
        }

        const int64_t eval_scale_x100 = static_cast<int64_t>(scale_mult) * static_cast<int64_t>(bscale);
        const int64_t denom = static_cast<int64_t>(qa) * static_cast<int64_t>(qc);
        int64_t res = (out_raw * eval_scale_x100) / denom;
        if (residual_material) {
            res += (mat_stm - mat_opp);
        }
        return static_cast<int32_t>(std::clamp<int64_t>(res, -10000000LL, 10000000LL));
    }
};

} // namespace damath_nnue_v2

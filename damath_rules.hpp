#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace damath {

// -----------------------------------------------------------------------------
// Constants & Types
// -----------------------------------------------------------------------------

static constexpr int BOARD_SIZE = 8;
static constexpr int NUM_SQ = 32;
static constexpr int MAX_CHIPS_PER_SIDE = 12;
static constexpr int32_t SCORE_SCALE = 100; // Fixed-point: 1.00 = 100

static constexpr uint8_t COLOR_BLUE = 0; // Bottom (y=0,1,2), moves +y, promotes at y=7
static constexpr uint8_t COLOR_RED  = 1; // Top (y=5,6,7), moves -y, promotes at y=0
static constexpr uint8_t EMPTY_SQ   = 0xFF;

static constexpr int8_t CHIP_VALUES[12] = {
    0, -1, 2, -3, 4, -5, 6, -7, 8, -9, 10, -11
};

enum Op : uint8_t {
    OP_ADD = 0,
    OP_SUB = 1,
    OP_MUL = 2,
    OP_DIV = 3
};

// Directions: 0=NE(+1,+1), 1=NW(-1,+1), 2=SE(+1,-1), 3=SW(-1,-1)
static constexpr int DIR_DX[4] = { +1, -1, +1, -1 };
static constexpr int DIR_DY[4] = { +1, +1, -1, -1 };

// -----------------------------------------------------------------------------
// Coordinate <-> Square Bijection (playable squares satisfy (x + y) % 2 == 1)
// -----------------------------------------------------------------------------

[[nodiscard]] constexpr bool is_playable(int x, int y) noexcept {
    return x >= 0 && x < 8 && y >= 0 && y < 8 && (((x + y) & 1) == 1);
}

[[nodiscard]] constexpr int xy_to_sq(int x, int y) noexcept {
    return y * 4 + (x >> 1);
}

[[nodiscard]] constexpr int sq_to_y(int sq) noexcept {
    return sq >> 2;
}

[[nodiscard]] constexpr int sq_to_x(int sq) noexcept {
    const int y = sq >> 2;
    return ((sq & 3) << 1) + ((y & 1) ? 0 : 1);
}

[[nodiscard]] constexpr int rotate_180(int sq) noexcept {
    return 31 - sq;
}

// -----------------------------------------------------------------------------
// Piece Packing (.dbin format)
// Empty: 0xFF
// Occupied: (color << 5) | (is_dama << 4) | val_idx
// -----------------------------------------------------------------------------

[[nodiscard]] constexpr uint8_t pack_piece(uint8_t color, bool is_dama, uint8_t val_idx) noexcept {
    return static_cast<uint8_t>(((color & 1u) << 5) | (is_dama ? 0x10u : 0x00u) | (val_idx & 0x0Fu));
}

[[nodiscard]] constexpr uint8_t piece_color(uint8_t p) noexcept {
    return static_cast<uint8_t>((p >> 5) & 1u);
}

[[nodiscard]] constexpr bool piece_is_dama(uint8_t p) noexcept {
    return ((p >> 4) & 1u) != 0;
}

[[nodiscard]] constexpr uint8_t piece_val_idx(uint8_t p) noexcept {
    return static_cast<uint8_t>(p & 0x0Fu);
}

[[nodiscard]] constexpr int8_t piece_value(uint8_t p) noexcept {
    return CHIP_VALUES[piece_val_idx(p)];
}

// -----------------------------------------------------------------------------
// Operator Matrix & Rules Configuration
// -----------------------------------------------------------------------------

// Official DepEd 4-row periodic operator layout on the 32 playable squares:
//   y=0: (1,0):+, (3,0):−, (5,0):÷, (7,0):×
//   y=1: (0,1):−, (2,1):+, (4,1):×, (6,1):÷
//   y=2: (1,2):÷, (3,2):×, (5,2):+, (7,2):−
//   y=3: (0,3):×, (2,3):÷, (4,3):−, (6,3):+
//   y=4..7 repeats y=0..3 (180-deg symmetric: (x,y) <-> (7-x,7-y)).
[[nodiscard]] constexpr std::array<Op, NUM_SQ> default_integer_ops() noexcept {
    return {{
        // y=0 (sq 0..3)
        OP_ADD, OP_SUB, OP_DIV, OP_MUL,
        // y=1 (sq 4..7)
        OP_SUB, OP_ADD, OP_MUL, OP_DIV,
        // y=2 (sq 8..11)
        OP_DIV, OP_MUL, OP_ADD, OP_SUB,
        // y=3 (sq 12..15)
        OP_MUL, OP_DIV, OP_SUB, OP_ADD,
        // y=4 (sq 16..19)
        OP_ADD, OP_SUB, OP_DIV, OP_MUL,
        // y=5 (sq 20..23)
        OP_SUB, OP_ADD, OP_MUL, OP_DIV,
        // y=6 (sq 24..27)
        OP_DIV, OP_MUL, OP_ADD, OP_SUB,
        // y=7 (sq 28..31)
        OP_MUL, OP_DIV, OP_SUB, OP_ADD
    }};
}

[[nodiscard]] constexpr std::array<int32_t, 12> default_integer_chips_x100() noexcept {
    return {{ 0, -100, 200, -300, 400, -500, 600, -700, 800, -900, 1000, -1100 }};
}

struct RulesConfig {
    std::array<Op, NUM_SQ> ops = default_integer_ops();
    std::array<int32_t, 12> chip_vals_x100 = default_integer_chips_x100();
    bool div_by_zero_illegal = true;
    bool mayor_dama_tiebreak = true;

    [[nodiscard]] constexpr int32_t board_scale_x100() const noexcept {
        int32_t mx = 100;
        for (int i = 0; i < 12; ++i) {
            const int32_t a = chip_vals_x100[i] < 0 ? -chip_vals_x100[i] : chip_vals_x100[i];
            if (a > mx) mx = a;
        }
        return mx;
    }
};

[[nodiscard]] constexpr const char* op_symbol(Op op) noexcept {
    switch (op) {
        case OP_ADD: return "+";
        case OP_SUB: return "-";
        case OP_MUL: return "*";
        case OP_DIV: return "/";
    }
    return "?";
}

// -----------------------------------------------------------------------------
// Exact Fixed-Point Jump Scoring
// -----------------------------------------------------------------------------

// Round (taker * 100) / taken to nearest integer (round-half-away-from-zero).
[[nodiscard]] constexpr int32_t div_round_half_away(int32_t taker, int32_t taken) noexcept {
    const int64_t num = static_cast<int64_t>(taker) * SCORE_SCALE;
    const int64_t den = static_cast<int64_t>(taken);
    const bool neg = (num < 0) ^ (den < 0);
    const uint64_t anum = (num < 0) ? static_cast<uint64_t>(-num) : static_cast<uint64_t>(num);
    const uint64_t aden = (den < 0) ? static_cast<uint64_t>(-den) : static_cast<uint64_t>(den);
    uint64_t q = anum / aden;
    const uint64_t r = anum % aden;
    if (r * 2 >= aden) {
        ++q;
    }
    return neg ? -static_cast<int32_t>(q) : static_cast<int32_t>(q);
}

// Round (a_x100 * b_x100) / 100 to nearest x100 fixed-point (half away from zero).
[[nodiscard]] constexpr int32_t mul_round_half_away_x100(int32_t a_x100, int32_t b_x100) noexcept {
    const int64_t prod = static_cast<int64_t>(a_x100) * static_cast<int64_t>(b_x100);
    const bool neg = prod < 0;
    const uint64_t ap = neg ? static_cast<uint64_t>(-prod) : static_cast<uint64_t>(prod);
    uint64_t q = ap / static_cast<uint64_t>(SCORE_SCALE);
    const uint64_t r = ap % static_cast<uint64_t>(SCORE_SCALE);
    if (r * 2 >= static_cast<uint64_t>(SCORE_SCALE)) ++q;
    return neg ? -static_cast<int32_t>(q) : static_cast<int32_t>(q);
}

// Universal x100 fixed-point jump scorer. Returns false iff op == OP_DIV && taken == 0 && div_by_zero_illegal.
[[nodiscard]] constexpr bool score_jump_x100(
    int32_t taker_x100, bool taker_dama,
    int32_t taken_x100, bool taken_dama,
    Op op, const RulesConfig& cfg,
    int32_t& out_score_x100) noexcept
{
    int64_t base = 0;
    switch (op) {
        case OP_ADD:
            base = static_cast<int64_t>(taker_x100) + static_cast<int64_t>(taken_x100);
            break;
        case OP_SUB:
            base = static_cast<int64_t>(taker_x100) - static_cast<int64_t>(taken_x100);
            break;
        case OP_MUL:
            base = mul_round_half_away_x100(taker_x100, taken_x100);
            break;
        case OP_DIV:
            if (taken_x100 == 0) {
                if (cfg.div_by_zero_illegal) {
                    out_score_x100 = 0;
                    return false;
                }
                base = 0;
            } else {
                base = div_round_half_away(taker_x100, taken_x100);
            }
            break;
    }

    int64_t mult = 1;
    if (taker_dama && taken_dama) mult = 4;
    else if (taker_dama || taken_dama) mult = 2;

    const int64_t res = base * mult;
    out_score_x100 = static_cast<int32_t>(std::clamp<int64_t>(res, -100000000LL, 100000000LL));
    return true;
}

// Backward-compatible wrapper for legacy integer tests (verify_5x)
[[nodiscard]] constexpr bool score_jump(
    int32_t taker_val, bool taker_dama,
    int8_t taken_val, bool taken_dama,
    Op op, const RulesConfig& cfg,
    int32_t& out_score_x100) noexcept
{
    return score_jump_x100(
        static_cast<int32_t>(taker_val) * SCORE_SCALE, taker_dama,
        static_cast<int32_t>(taken_val) * SCORE_SCALE, taken_dama,
        op, cfg, out_score_x100
    );
}

// -----------------------------------------------------------------------------
// Precomputed Board Geometry Tables
// -----------------------------------------------------------------------------

struct Tables {
    int8_t neighbor[NUM_SQ][4];
    int8_t ray[NUM_SQ][4][7];
    uint8_t ray_len[NUM_SQ][4];
    uint64_t zob_piece[NUM_SQ][64];
    uint64_t zob_stm;
};

constexpr uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

constexpr Tables build_tables() noexcept {
    Tables t{};
    for (int sq = 0; sq < NUM_SQ; ++sq) {
        const int x0 = sq_to_x(sq);
        const int y0 = sq_to_y(sq);
        for (int d = 0; d < 4; ++d) {
            int nx = x0 + DIR_DX[d];
            int ny = y0 + DIR_DY[d];
            t.neighbor[sq][d] = is_playable(nx, ny) ? static_cast<int8_t>(xy_to_sq(nx, ny)) : int8_t(-1);

            uint8_t len = 0;
            while (is_playable(nx, ny)) {
                t.ray[sq][d][len++] = static_cast<int8_t>(xy_to_sq(nx, ny));
                nx += DIR_DX[d];
                ny += DIR_DY[d];
            }
            t.ray_len[sq][d] = len;
            for (int k = len; k < 7; ++k) {
                t.ray[sq][d][k] = -1;
            }
        }
    }

    uint64_t seed = 0xDA4A7C0DE2026001ULL;
    for (int sq = 0; sq < NUM_SQ; ++sq) {
        for (int p = 0; p < 64; ++p) {
            t.zob_piece[sq][p] = splitmix64_next(seed);
        }
    }
    t.zob_stm = splitmix64_next(seed);
    return t;
}

inline constexpr Tables TABLES = build_tables();

// -----------------------------------------------------------------------------
// Move & Undo Structures
// -----------------------------------------------------------------------------

static constexpr uint8_t FLAG_PROMOTION = 0x01;
static constexpr uint8_t FLAG_DAMA_MOVE = 0x02;

struct Move {
    uint8_t from = 0;
    uint8_t to = 0;
    uint8_t cap_count = 0;
    uint8_t flags = 0;
    int32_t score_delta_x100 = 0;
    uint8_t captured_sq[MAX_CHIPS_PER_SIDE]{};
    uint8_t path_sq[MAX_CHIPS_PER_SIDE]{};

    [[nodiscard]] bool is_capture() const noexcept { return cap_count > 0; }
    [[nodiscard]] bool is_promotion() const noexcept { return (flags & FLAG_PROMOTION) != 0; }
    [[nodiscard]] bool is_dama_move() const noexcept { return (flags & FLAG_DAMA_MOVE) != 0; }

    [[nodiscard]] bool operator==(const Move& o) const noexcept {
        if (from != o.from || to != o.to || cap_count != o.cap_count ||
            flags != o.flags || score_delta_x100 != o.score_delta_x100) {
            return false;
        }
        for (uint8_t i = 0; i < cap_count; ++i) {
            if (captured_sq[i] != o.captured_sq[i] || path_sq[i] != o.path_sq[i]) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool operator<(const Move& o) const noexcept {
        if (from != o.from) return from < o.from;
        if (to != o.to) return to < o.to;
        if (cap_count != o.cap_count) return cap_count < o.cap_count;
        if (flags != o.flags) return flags < o.flags;
        if (score_delta_x100 != o.score_delta_x100) return score_delta_x100 < o.score_delta_x100;
        for (uint8_t i = 0; i < cap_count; ++i) {
            if (captured_sq[i] != o.captured_sq[i]) return captured_sq[i] < o.captured_sq[i];
            if (path_sq[i] != o.path_sq[i]) return path_sq[i] < o.path_sq[i];
        }
        return false;
    }
};

struct Undo {
    uint8_t moved_piece = EMPTY_SQ;
    uint8_t captured_piece[MAX_CHIPS_PER_SIDE]{};
    uint32_t prev_bb_blue = 0;
    uint32_t prev_bb_red = 0;
    uint32_t prev_bb_dama = 0;
    uint64_t prev_hash = 0;
};

// -----------------------------------------------------------------------------
// Compact Position Representation
// -----------------------------------------------------------------------------

struct Position {
    uint32_t bb_blue = 0;
    uint32_t bb_red  = 0;
    uint32_t bb_dama = 0;
    uint8_t  sq_piece[NUM_SQ]{};
    uint8_t  stm = COLOR_BLUE;
    uint64_t hash = 0;

    Position() noexcept { clear(); }

    void clear() noexcept {
        bb_blue = 0;
        bb_red  = 0;
        bb_dama = 0;
        std::memset(sq_piece, EMPTY_SQ, sizeof(sq_piece));
        stm = COLOR_BLUE;
        hash = 0;
    }

    void set_piece_xy(int x, int y, uint8_t color, bool is_dama, uint8_t val_idx) noexcept {
        set_piece_sq(xy_to_sq(x, y), pack_piece(color, is_dama, val_idx));
    }

    void set_piece_sq(int sq, uint8_t packed) noexcept {
        const uint32_t bit = 1u << sq;
        if (sq_piece[sq] != EMPTY_SQ) {
            hash ^= TABLES.zob_piece[sq][sq_piece[sq]];
            bb_blue &= ~bit;
            bb_red  &= ~bit;
            bb_dama &= ~bit;
        }
        sq_piece[sq] = packed;
        if (packed != EMPTY_SQ) {
            hash ^= TABLES.zob_piece[sq][packed];
            if (piece_color(packed) == COLOR_BLUE) bb_blue |= bit;
            else bb_red |= bit;
            if (piece_is_dama(packed)) bb_dama |= bit;
        }
    }

    void set_stm(uint8_t side) noexcept {
        if (stm != side) {
            stm = side;
            hash ^= TABLES.zob_stm;
        }
    }

    [[nodiscard]] uint64_t compute_hash() const noexcept {
        uint64_t h = 0;
        for (int sq = 0; sq < NUM_SQ; ++sq) {
            if (sq_piece[sq] != EMPTY_SQ) {
                h ^= TABLES.zob_piece[sq][sq_piece[sq]];
            }
        }
        if (stm == COLOR_RED) {
            h ^= TABLES.zob_stm;
        }
        return h;
    }

    [[nodiscard]] uint32_t occupied() const noexcept {
        return bb_blue | bb_red;
    }

    [[nodiscard]] static Position standard_start() noexcept {
        Position p;
        // Blue (y=0,1,2)
        // y=2: (1,2):-9, (3,2):+6, (5,2):-1, (7,2):+4
        p.set_piece_xy(1, 2, COLOR_BLUE, false, 9);
        p.set_piece_xy(3, 2, COLOR_BLUE, false, 6);
        p.set_piece_xy(5, 2, COLOR_BLUE, false, 1);
        p.set_piece_xy(7, 2, COLOR_BLUE, false, 4);
        // y=1: (0,1):0, (2,1):-3, (4,1):+10, (6,1):-7
        p.set_piece_xy(0, 1, COLOR_BLUE, false, 0);
        p.set_piece_xy(2, 1, COLOR_BLUE, false, 3);
        p.set_piece_xy(4, 1, COLOR_BLUE, false, 10);
        p.set_piece_xy(6, 1, COLOR_BLUE, false, 7);
        // y=0: (1,0):-11, (3,0):+8, (5,0):-5, (7,0):+2
        p.set_piece_xy(1, 0, COLOR_BLUE, false, 11);
        p.set_piece_xy(3, 0, COLOR_BLUE, false, 8);
        p.set_piece_xy(5, 0, COLOR_BLUE, false, 5);
        p.set_piece_xy(7, 0, COLOR_BLUE, false, 2);

        // Red (y=5,6,7): exact 180-degree rotation (7-x, 7-y)
        // y=5: (6,5):-9, (4,5):+6, (2,5):-1, (0,5):+4
        p.set_piece_xy(6, 5, COLOR_RED, false, 9);
        p.set_piece_xy(4, 5, COLOR_RED, false, 6);
        p.set_piece_xy(2, 5, COLOR_RED, false, 1);
        p.set_piece_xy(0, 5, COLOR_RED, false, 4);
        // y=6: (7,6):0, (5,6):-3, (3,6):+10, (1,6):-7
        p.set_piece_xy(7, 6, COLOR_RED, false, 0);
        p.set_piece_xy(5, 6, COLOR_RED, false, 3);
        p.set_piece_xy(3, 6, COLOR_RED, false, 10);
        p.set_piece_xy(1, 6, COLOR_RED, false, 7);
        // y=7: (6,7):-11, (4,7):+8, (2,7):-5, (0,7):+2
        p.set_piece_xy(6, 7, COLOR_RED, false, 11);
        p.set_piece_xy(4, 7, COLOR_RED, false, 8);
        p.set_piece_xy(2, 7, COLOR_RED, false, 5);
        p.set_piece_xy(0, 7, COLOR_RED, false, 2);

        p.stm = COLOR_BLUE;
        p.hash = p.compute_hash();
        return p;
    }

    // Endgame bonus from remaining chips owned by `color`:
    // value * 100 for ordinary chips, value * 200 for Dama.
    [[nodiscard]] int32_t remaining_chip_bonus(uint8_t color, const RulesConfig& cfg = RulesConfig{}) const noexcept {
        uint32_t bb = (color == COLOR_BLUE) ? bb_blue : bb_red;
        int32_t total = 0;
        while (bb) {
            const int sq = std::countr_zero(bb);
            bb &= bb - 1;
            const uint8_t p = sq_piece[sq];
            const int32_t v = cfg.chip_vals_x100[piece_val_idx(p)];
            total += piece_is_dama(p) ? (v * 2) : v;
        }
        return total;
    }

    void make_move(const Move& m, Undo& u) noexcept {
        u.prev_bb_blue = bb_blue;
        u.prev_bb_red  = bb_red;
        u.prev_bb_dama = bb_dama;
        u.prev_hash    = hash;
        u.moved_piece  = sq_piece[m.from];

        const uint32_t from_bit = 1u << m.from;
        const uint32_t to_bit   = 1u << m.to;

        // Remove moving piece from origin
        hash ^= TABLES.zob_piece[m.from][u.moved_piece];
        sq_piece[m.from] = EMPTY_SQ;
        if (stm == COLOR_BLUE) bb_blue &= ~from_bit;
        else bb_red &= ~from_bit;
        bb_dama &= ~from_bit;

        // Remove captured pieces
        for (uint8_t i = 0; i < m.cap_count; ++i) {
            const uint8_t csq = m.captured_sq[i];
            const uint8_t cp  = sq_piece[csq];
            u.captured_piece[i] = cp;
            hash ^= TABLES.zob_piece[csq][cp];
            sq_piece[csq] = EMPTY_SQ;
            const uint32_t cbit = 1u << csq;
            bb_blue &= ~cbit;
            bb_red  &= ~cbit;
            bb_dama &= ~cbit;
        }

        // Place moving piece at destination (with optional promotion)
        uint8_t placed = u.moved_piece;
        if (m.is_promotion()) {
            placed = pack_piece(piece_color(placed), true, piece_val_idx(placed));
        }
        sq_piece[m.to] = placed;
        hash ^= TABLES.zob_piece[m.to][placed];
        if (stm == COLOR_BLUE) bb_blue |= to_bit;
        else bb_red |= to_bit;
        if (piece_is_dama(placed)) bb_dama |= to_bit;

        // Flip side to move
        stm ^= 1u;
        hash ^= TABLES.zob_stm;
    }

    void unmake_move(const Move& m, const Undo& u) noexcept {
        stm ^= 1u;
        // Clear destination
        sq_piece[m.to] = EMPTY_SQ;
        // Restore captured pieces
        for (uint8_t i = 0; i < m.cap_count; ++i) {
            sq_piece[m.captured_sq[i]] = u.captured_piece[i];
        }
        // Restore origin piece
        sq_piece[m.from] = u.moved_piece;
        bb_blue = u.prev_bb_blue;
        bb_red  = u.prev_bb_red;
        bb_dama = u.prev_bb_dama;
        hash    = u.prev_hash;
    }

    [[nodiscard]] bool is_terminal(const RulesConfig& cfg = RulesConfig{}) const noexcept {
        if (bb_blue == 0 || bb_red == 0) return true;
        std::vector<Move> moves;
        generate_legal_moves(moves, cfg);
        return moves.empty();
    }

    void generate_legal_moves(std::vector<Move>& out, const RulesConfig& cfg = RulesConfig{}) const {
        out.clear();
        const uint8_t side = stm;
        const uint32_t my_bb = (side == COLOR_BLUE) ? bb_blue : bb_red;
        const uint32_t opp_bb = (side == COLOR_BLUE) ? bb_red : bb_blue;
        const uint32_t occ = my_bb | opp_bb;

        int max_cap = 0;
        bool best_has_dama = false;

        auto consider_capture = [&](const Move& m) {
            if (m.cap_count == 0) return;
            const bool is_d = m.is_dama_move();
            if (m.cap_count > max_cap) {
                max_cap = m.cap_count;
                best_has_dama = is_d;
                out.clear();
                out.push_back(m);
            } else if (m.cap_count == max_cap) {
                if (cfg.mayor_dama_tiebreak) {
                    if (is_d && !best_has_dama) {
                        best_has_dama = true;
                        out.clear();
                        out.push_back(m);
                    } else if (is_d == best_has_dama) {
                        out.push_back(m);
                    }
                } else {
                    out.push_back(m);
                }
            }
        };

        // Phase 1: Explore all capture chains (Mayor max count + Mayor Dama tiebreak)
        uint32_t pieces = my_bb;
        while (pieces) {
            const int origin = std::countr_zero(pieces);
            pieces &= pieces - 1;
            const uint8_t p = sq_piece[origin];
            const bool is_d = piece_is_dama(p);
            const int32_t taker_val = cfg.chip_vals_x100[piece_val_idx(p)];

            Move cur{};
            cur.from = static_cast<uint8_t>(origin);
            cur.to = static_cast<uint8_t>(origin);
            cur.flags = is_d ? FLAG_DAMA_MOVE : 0;

            const uint32_t occ_without_origin = occ & ~(1u << origin);

            if (!is_d) {
                dfs_ord_captures(
                    origin, origin, taker_val, side,
                    occ_without_origin, opp_bb, 0u,
                    cur, cfg, consider_capture);
            } else {
                dfs_dama_captures(
                    origin, origin, taker_val, side,
                    occ_without_origin, opp_bb, 0u,
                    cur, cfg, consider_capture);
            }
        }

        if (max_cap > 0) {
            return;
        }

        // Phase 2: Quiet (non-capture) moves
        pieces = my_bb;
        while (pieces) {
            const int origin = std::countr_zero(pieces);
            pieces &= pieces - 1;
            const uint8_t p = sq_piece[origin];
            const bool is_d = piece_is_dama(p);

            if (!is_d) {
                const int d0 = (side == COLOR_BLUE) ? 0 : 2;
                const int d1 = d0 + 1;
                for (int d = d0; d <= d1; ++d) {
                    const int to = TABLES.neighbor[origin][d];
                    if (to >= 0 && ((occ & (1u << to)) == 0)) {
                        Move m{};
                        m.from = static_cast<uint8_t>(origin);
                        m.to = static_cast<uint8_t>(to);
                        m.cap_count = 0;
                        m.score_delta_x100 = 0;
                        const int ty = sq_to_y(to);
                        if ((side == COLOR_BLUE && ty == 7) || (side == COLOR_RED && ty == 0)) {
                            m.flags |= FLAG_PROMOTION;
                        }
                        out.push_back(m);
                    }
                }
            } else {
                for (int d = 0; d < 4; ++d) {
                    const uint8_t len = TABLES.ray_len[origin][d];
                    for (uint8_t k = 0; k < len; ++k) {
                        const int to = TABLES.ray[origin][d][k];
                        if ((occ & (1u << to)) != 0) break;
                        Move m{};
                        m.from = static_cast<uint8_t>(origin);
                        m.to = static_cast<uint8_t>(to);
                        m.cap_count = 0;
                        m.flags = FLAG_DAMA_MOVE;
                        m.score_delta_x100 = 0;
                        out.push_back(m);
                    }
                }
            }
        }
    }

private:
    template <typename EmitFn>
    void dfs_ord_captures(
        int origin,
        int cur_sq,
        int32_t taker_val,
        uint8_t side,
        uint32_t occ_no_origin,
        uint32_t opp_bb,
        uint32_t captured_mask,
        Move& cur,
        const RulesConfig& cfg,
        EmitFn& emit) const
    {
        bool extended = false;
        for (int d = 0; d < 4; ++d) {
            const int mid = TABLES.neighbor[cur_sq][d];
            if (mid < 0) continue;
            const uint32_t mid_bit = 1u << mid;
            if ((opp_bb & mid_bit) == 0) continue;
            if ((captured_mask & mid_bit) != 0) continue; // Turkish strike: already jumped

            const int land = TABLES.neighbor[mid][d];
            if (land < 0) continue;
            const uint32_t land_bit = 1u << land;
            // Jumped pieces stay on board as blockers until chain finishes (occ_no_origin includes them).
            if ((occ_no_origin & land_bit) != 0) continue;

            const uint8_t cp = sq_piece[mid];
            int32_t delta = 0;
            if (!score_jump_x100(taker_val, false, cfg.chip_vals_x100[piece_val_idx(cp)], piece_is_dama(cp), cfg.ops[land], cfg, delta)) {
                continue; // Illegal jump (e.g. division by zero)
            }

            extended = true;
            const uint8_t idx = cur.cap_count;
            const int32_t prev_score = cur.score_delta_x100;
            const uint8_t prev_to = cur.to;

            cur.captured_sq[idx] = static_cast<uint8_t>(mid);
            cur.path_sq[idx] = static_cast<uint8_t>(land);
            cur.cap_count = idx + 1;
            cur.to = static_cast<uint8_t>(land);
            cur.score_delta_x100 = prev_score + delta;

            dfs_ord_captures(
                origin, land, taker_val, side,
                occ_no_origin, opp_bb, captured_mask | mid_bit,
                cur, cfg, emit);

            cur.cap_count = idx;
            cur.to = prev_to;
            cur.score_delta_x100 = prev_score;
        }

        if (!extended && cur.cap_count > 0) {
            const int ty = sq_to_y(cur.to);
            const bool promo = (side == COLOR_BLUE && ty == 7) || (side == COLOR_RED && ty == 0);
            if (promo) cur.flags |= FLAG_PROMOTION;
            else cur.flags &= ~FLAG_PROMOTION;
            emit(cur);
            cur.flags &= ~FLAG_PROMOTION;
        }
    }

    template <typename EmitFn>
    void dfs_dama_captures(
        int origin,
        int cur_sq,
        int32_t taker_val,
        uint8_t side,
        uint32_t occ_no_origin,
        uint32_t opp_bb,
        uint32_t captured_mask,
        Move& cur,
        const RulesConfig& cfg,
        EmitFn& emit) const
    {
        bool extended = false;
        for (int d = 0; d < 4; ++d) {
            const uint8_t len = TABLES.ray_len[cur_sq][d];
            uint8_t k = 0;
            int enemy_sq = -1;
            while (k < len) {
                const int s = TABLES.ray[cur_sq][d][k++];
                const uint32_t s_bit = 1u << s;
                if ((occ_no_origin & s_bit) != 0) {
                    if ((opp_bb & s_bit) != 0 && (captured_mask & s_bit) == 0) {
                        enemy_sq = s;
                    }
                    break;
                }
            }
            if (enemy_sq < 0) continue;

            const uint32_t mid_bit = 1u << enemy_sq;
            const uint8_t cp = sq_piece[enemy_sq];
            const int32_t cp_val = cfg.chip_vals_x100[piece_val_idx(cp)];
            const bool cp_dama = piece_is_dama(cp);

            while (k < len) {
                const int land = TABLES.ray[cur_sq][d][k++];
                const uint32_t land_bit = 1u << land;
                if ((occ_no_origin & land_bit) != 0) break;

                int32_t delta = 0;
                if (!score_jump_x100(taker_val, true, cp_val, cp_dama, cfg.ops[land], cfg, delta)) {
                    continue; // Jump landing here is illegal (e.g. div-by-zero), other landings on same ray remain legal!
                }

                extended = true;
                const uint8_t idx = cur.cap_count;
                const int32_t prev_score = cur.score_delta_x100;
                const uint8_t prev_to = cur.to;

                cur.captured_sq[idx] = static_cast<uint8_t>(enemy_sq);
                cur.path_sq[idx] = static_cast<uint8_t>(land);
                cur.cap_count = idx + 1;
                cur.to = static_cast<uint8_t>(land);
                cur.score_delta_x100 = prev_score + delta;

                dfs_dama_captures(
                    origin, land, taker_val, side,
                    occ_no_origin, opp_bb, captured_mask | mid_bit,
                    cur, cfg, emit);

                cur.cap_count = idx;
                cur.to = prev_to;
                cur.score_delta_x100 = prev_score;
            }
        }

        if (!extended && cur.cap_count > 0) {
            emit(cur);
        }
    }
};

// -----------------------------------------------------------------------------
// Repetition Detection Helper
// -----------------------------------------------------------------------------

[[nodiscard]] inline bool is_threefold_repetition(
    const std::vector<uint64_t>& history_hashes,
    uint64_t current_hash,
    int required_count = 3) noexcept
{
    int count = 0;
    for (uint64_t h : history_hashes) {
        if (h == current_hash && ++count >= required_count) {
            return true;
        }
    }
    return false;
}

} // namespace damath

#ifdef DAMATH_USE_GLOBAL_ADAPTER
// -----------------------------------------------------------------------------
// Global Compatibility Adapter for damath_nnue.hpp / damath_search.hpp / datagen
// -----------------------------------------------------------------------------
using damath::CHIP_VALUES;
using damath::SCORE_SCALE;
using damath::Position;

struct Move {
    uint8_t from = 0;
    uint8_t to = 0;
    uint8_t num_caps = 0;
    uint8_t is_dama_move = 0;
    uint8_t promotes = 0;
    uint8_t cap_sqs[12]{};
    int32_t score_delta_x100 = 0;
    uint8_t path_sq[12]{};
    uint8_t raw_flags = 0;
};

inline int generate_moves(const Position& pos, Move* out_moves, const damath::RulesConfig& cfg = damath::RulesConfig{}) {
    std::vector<damath::Move> buf;
    buf.reserve(64);
    pos.generate_legal_moves(buf, cfg);
    const int n = static_cast<int>(buf.size() < 256 ? buf.size() : 256);
    for (int i = 0; i < n; ++i) {
        const damath::Move& dm = buf[static_cast<std::size_t>(i)];
        Move m{};
        m.from = dm.from;
        m.to = dm.to;
        m.num_caps = dm.cap_count;
        m.is_dama_move = dm.is_dama_move() ? 1u : 0u;
        m.promotes = dm.is_promotion() ? 1u : 0u;
        m.score_delta_x100 = dm.score_delta_x100;
        m.raw_flags = dm.flags;
        for (uint8_t c = 0; c < dm.cap_count; ++c) {
            m.cap_sqs[c] = dm.captured_sq[c];
            m.path_sq[c] = dm.path_sq[c];
        }
        out_moves[i] = m;
    }
    return n;
}

inline void apply_move(Position& pos, const Move& m) {
    damath::Move dm{};
    dm.from = m.from;
    dm.to = m.to;
    dm.cap_count = m.num_caps;
    dm.flags = m.raw_flags;
    if (m.promotes) dm.flags |= damath::FLAG_PROMOTION;
    if (m.is_dama_move) dm.flags |= damath::FLAG_DAMA_MOVE;
    dm.score_delta_x100 = m.score_delta_x100;
    for (uint8_t c = 0; c < m.num_caps; ++c) {
        dm.captured_sq[c] = m.cap_sqs[c];
        dm.path_sq[c] = m.path_sq[c];
    }
    damath::Undo u{};
    pos.make_move(dm, u);
}

#endif // DAMATH_USE_GLOBAL_ADAPTER

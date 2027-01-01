#pragma once
// ============================================================================
// damath_search_v2.hpp — Multi-Variant Markovian Alpha-Beta Search + Quiescence
// ============================================================================
// Works identically across Whole, Integer, Rational, Decimal, Radical, and
// arbitrary custom numeric chip sets via `damath::RulesConfig`.
// ============================================================================

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

#include "damath_nnue_v2.hpp"
#include "damath_rules.hpp"

namespace damath_search_v2 {

static constexpr int     MAX_MOVES = 256;
static constexpr int     MAX_PLY   = 64;
static constexpr int32_t INF_SCORE = 50000000;

enum TTFlag : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_ALPHA = 2, TT_BETA = 3 };

struct TTEntry {
    uint64_t key = 0;
    int32_t  score = 0;
    int16_t  depth = 0;
    uint8_t  flag = TT_NONE;
    uint8_t  best_from = 0;
    uint8_t  best_to = 0;
    uint8_t  pad[3]{};
};

struct SearchLimits {
    int max_depth = 16;
    uint64_t max_nodes = 4000;
    const std::atomic<bool>* stop_flag = nullptr;
};

struct SearchResult {
    Move best_move{};
    bool has_move = false;
    int32_t best_score_x100 = 0;
    int depth_reached = 0;
    uint64_t nodes = 0;
};

// Scale-invariant Universal Hand-Crafted Evaluation (used only for Gen 1 bootstrap)
inline int32_t evaluate_universal_hce(const Position& pos, const damath::RulesConfig& cfg) noexcept {
    const int32_t bscale = cfg.board_scale_x100();
    int64_t blue_ev = 0;
    int64_t red_ev  = 0;

    uint32_t occ = pos.bb_blue | pos.bb_red;
    while (occ) {
        const int sq = std::countr_zero(occ);
        occ &= occ - 1;
        const uint8_t p = pos.sq_piece[sq];
        if (p == damath::EMPTY_SQ) continue;

        const uint8_t color = (p >> 5) & 1u;
        const bool is_dama = ((p >> 4) & 1u) != 0;
        const uint8_t vidx = p & 0x0Fu;
        const int32_t val = cfg.chip_vals_x100[vidx];
        const int y = sq >> 2;
        const int adv = (color == 0) ? y : (7 - y);

        // Remaining-chip value (2x for Dama) + scale-proportional positional/mobility bonus
        int64_t chip_score = is_dama ? (static_cast<int64_t>(val) * 2) : static_cast<int64_t>(val);
        const int64_t dama_mob_bonus = (static_cast<int64_t>(bscale) * 35) / 100; // +0.35 * scale for Dama control
        const int64_t adv_bonus = (static_cast<int64_t>(bscale) * adv * 3) / 100;
        if (is_dama) chip_score += dama_mob_bonus;
        else         chip_score += adv_bonus;

        // Center control bonus
        const int x = ((sq & 3) << 1) + ((y & 1) ? 0 : 1);
        if (x >= 2 && x <= 5 && y >= 2 && y <= 5) {
            chip_score += (static_cast<int64_t>(bscale) * 4) / 100;
        }

        if (color == 0) blue_ev += chip_score;
        else            red_ev  += chip_score;
    }

    const int64_t diff = (pos.stm == 0) ? (blue_ev - red_ev) : (red_ev - blue_ev);
    return static_cast<int32_t>(std::clamp<int64_t>(diff, -10000000LL, 10000000LL));
}

class Searcher {
public:
    explicit Searcher(std::size_t tt_mb = 16) {
        std::size_t entries = (tt_mb * 1024ULL * 1024ULL) / sizeof(TTEntry);
        std::size_t pow2 = 1;
        while (pow2 * 2 <= entries) pow2 *= 2;
        tt_.assign(pow2, TTEntry{});
        tt_mask_ = pow2 - 1;
    }

    void set_nnue(const damath_nnue_v2::NetworkV2* net) noexcept { nnue_ = net; }
    void set_rules(const damath::RulesConfig& cfg) noexcept { cfg_ = cfg; }

    void clear_state() {
        std::fill(tt_.begin(), tt_.end(), TTEntry{});
        std::memset(history_, 0, sizeof(history_));
    }

    SearchResult search(const Position& root, const SearchLimits& limits) {
        limits_ = limits;
        nodes_ = 0;
        aborted_ = false;
        hist_ply_ = 0;

        Move* root_moves = &ply_moves_[0];
        const int n_root = generate_moves(root, root_moves, cfg_);
        SearchResult res{};
        if (n_root <= 0) return res;

        res.best_move = root_moves[0];
        res.has_move = true;

        if (n_root == 1) {
            Position child = root;
            apply_move(child, root_moves[0]);
            res.best_score_x100 = root_moves[0].score_delta_x100 - eval_leaf(child);
            res.depth_reached = 1;
            res.nodes = 1;
            return res;
        }

        int32_t prev_score = 0;
        for (int depth = 1; depth <= limits.max_depth; ++depth) {
            int32_t alpha = -INF_SCORE;
            int32_t beta  =  INF_SCORE;
            if (depth >= 4) {
                const int32_t window = std::max<int32_t>(cfg_.board_scale_x100() * 2, 400);
                alpha = prev_score - window;
                beta  = prev_score + window;
            }

            Move iter_best = res.best_move;
            int32_t score = negamax_root(root, depth, alpha, beta, root_moves, n_root, iter_best);
            if (!aborted_ && (score <= alpha || score >= beta)) {
                score = negamax_root(root, depth, -INF_SCORE, INF_SCORE, root_moves, n_root, iter_best);
            }
            if (aborted_) break;

            res.best_move = iter_best;
            res.best_score_x100 = score;
            res.depth_reached = depth;
            prev_score = score;

            if (nodes_ >= limits_.max_nodes) break;
        }

        res.nodes = nodes_;
        return res;
    }

private:
    std::vector<TTEntry> tt_;
    std::size_t tt_mask_ = 0;
    const damath_nnue_v2::NetworkV2* nnue_ = nullptr;
    damath::RulesConfig cfg_{};
    SearchLimits limits_{};
    uint64_t nodes_ = 0;
    bool aborted_ = false;
    int32_t history_[2][32][32]{};
    uint64_t path_hashes_[MAX_PLY + 4]{};
    std::vector<Move> ply_moves_ = std::vector<Move>(static_cast<std::size_t>(MAX_PLY + 4) * MAX_MOVES);
    int hist_ply_ = 0;

    bool check_abort() noexcept {
        if (aborted_) return true;
        if ((nodes_ & 255ULL) == 0) {
            if (nodes_ >= limits_.max_nodes) {
                aborted_ = true;
                return true;
            }
            if (limits_.stop_flag && limits_.stop_flag->load(std::memory_order_relaxed)) {
                aborted_ = true;
                return true;
            }
        }
        return false;
    }

    int32_t eval_leaf(const Position& pos) const noexcept {
        if (nnue_ && nnue_->loaded) return nnue_->evaluate(pos, cfg_);
        return evaluate_universal_hce(pos, cfg_);
    }

    int32_t eval_terminal(const Position& pos) const noexcept {
        const int32_t b = pos.remaining_chip_bonus(damath::COLOR_BLUE, cfg_);
        const int32_t r = pos.remaining_chip_bonus(damath::COLOR_RED, cfg_);
        return (pos.stm == 0) ? (b - r) : (r - b);
    }

    void order_moves(Move* moves, int n, uint8_t stm, uint8_t tt_from, uint8_t tt_to) const noexcept {
        int32_t scores[MAX_MOVES];
        for (int i = 0; i < n; ++i) {
            int32_t s = moves[i].score_delta_x100;
            if (moves[i].from == tt_from && moves[i].to == tt_to) s += 20000000;
            if (moves[i].num_caps > 0) s += 1000000 + moves[i].num_caps * 50000;
            if (moves[i].promotes) s += 200000;
            s += history_[stm][moves[i].from][moves[i].to];
            scores[i] = s;
        }
        for (int i = 1; i < n; ++i) {
            const Move km = moves[i];
            const int32_t ks = scores[i];
            int j = i - 1;
            while (j >= 0 && scores[j] < ks) {
                moves[j + 1] = moves[j];
                scores[j + 1] = scores[j];
                --j;
            }
            moves[j + 1] = km;
            scores[j + 1] = ks;
        }
    }

    int32_t qsearch(const Position& pos, int32_t alpha, int32_t beta, int ply) {
        ++nodes_;
        if (check_abort()) return 0;

        Move* moves = &ply_moves_[static_cast<std::size_t>(std::clamp(ply, 1, MAX_PLY + 2)) * MAX_MOVES];
        const int n = generate_moves(pos, moves, cfg_);
        if (n <= 0) return eval_terminal(pos);

        const bool has_cap = (moves[0].num_caps > 0);
        if (!has_cap || ply >= MAX_PLY - 1) {
            return eval_leaf(pos);
        }

        order_moves(moves, n, pos.stm, 255, 255);
        int32_t best = -INF_SCORE;
        for (int i = 0; i < n; ++i) {
            Position child = pos;
            apply_move(child, moves[i]);
            const int32_t d = moves[i].score_delta_x100;
            const int32_t ca = static_cast<int32_t>(std::clamp<int64_t>(static_cast<int64_t>(d) - beta, -INF_SCORE, INF_SCORE));
            const int32_t cb = static_cast<int32_t>(std::clamp<int64_t>(static_cast<int64_t>(d) - alpha, -INF_SCORE, INF_SCORE));
            const int32_t sc = d - qsearch(child, ca, cb, ply + 1);
            if (aborted_) return 0;
            if (sc > best) best = sc;
            if (sc > alpha) alpha = sc;
            if (alpha >= beta) break;
        }
        return best;
    }

    int32_t negamax(const Position& pos, int depth, int32_t alpha, int32_t beta, int ply) {
        ++nodes_;
        if (check_abort()) return 0;

        // Repetition check along search path
        for (int i = hist_ply_ - 2; i >= 0; i -= 2) {
            if (path_hashes_[i] == pos.hash) return eval_terminal(pos);
        }

        const int32_t orig_alpha = alpha;
        TTEntry& tte = tt_[pos.hash & tt_mask_];
        uint8_t tt_from = 255, tt_to = 255;
        if (tte.key == pos.hash && tte.flag != TT_NONE) {
            tt_from = tte.best_from;
            tt_to   = tte.best_to;
            if (tte.depth >= depth) {
                if (tte.flag == TT_EXACT) return tte.score;
                if (tte.flag == TT_ALPHA && tte.score <= alpha) return tte.score;
                if (tte.flag == TT_BETA  && tte.score >= beta)  return tte.score;
            }
        }

        if (depth <= 0 || ply >= MAX_PLY - 2) {
            return qsearch(pos, alpha, beta, ply);
        }

        Move* moves = &ply_moves_[static_cast<std::size_t>(std::clamp(ply, 1, MAX_PLY + 2)) * MAX_MOVES];
        const int n = generate_moves(pos, moves, cfg_);
        if (n <= 0) return eval_terminal(pos);

        order_moves(moves, n, pos.stm, tt_from, tt_to);

        path_hashes_[hist_ply_++] = pos.hash;
        int32_t best_score = -INF_SCORE;
        Move best_move = moves[0];

        for (int i = 0; i < n; ++i) {
            Position child = pos;
            apply_move(child, moves[i]);

            int ext = (n == 1) ? 1 : 0;
            int next_d = depth - 1 + ext;
            int32_t score = 0;

            const int32_t d = moves[i].score_delta_x100;
            const int32_t full_a = static_cast<int32_t>(std::clamp<int64_t>(static_cast<int64_t>(d) - beta, -INF_SCORE, INF_SCORE));
            const int32_t full_b = static_cast<int32_t>(std::clamp<int64_t>(static_cast<int64_t>(d) - alpha, -INF_SCORE, INF_SCORE));
            if (i == 0) {
                score = d - negamax(child, next_d, full_a, full_b, ply + 1);
            } else {
                // Late Move Reduction for quiet non-promoting late moves
                int red = (depth >= 3 && i >= 3 && moves[i].num_caps == 0 && !moves[i].promotes) ? 1 : 0;
                const int32_t zw_b = full_b;
                const int32_t zw_a = static_cast<int32_t>(std::clamp<int64_t>(static_cast<int64_t>(zw_b) - 1, -INF_SCORE, INF_SCORE));
                score = d - negamax(child, next_d - red, zw_a, zw_b, ply + 1);
                if (!aborted_ && score > alpha && (red > 0 || score < beta)) {
                    score = d - negamax(child, next_d, full_a, full_b, ply + 1);
                }
            }

            if (aborted_) {
                --hist_ply_;
                return 0;
            }

            if (score > best_score) {
                best_score = score;
                best_move = moves[i];
            }
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) {
                    if (moves[i].num_caps == 0) {
                        history_[pos.stm][moves[i].from][moves[i].to] =
                            std::min<int32_t>(history_[pos.stm][moves[i].from][moves[i].to] + depth * depth, 500000);
                    }
                    break;
                }
            }
        }
        --hist_ply_;

        tte.key = pos.hash;
        tte.score = best_score;
        tte.depth = static_cast<int16_t>(depth);
        tte.best_from = best_move.from;
        tte.best_to = best_move.to;
        if (best_score <= orig_alpha) tte.flag = TT_ALPHA;
        else if (best_score >= beta)  tte.flag = TT_BETA;
        else                          tte.flag = TT_EXACT;

        return best_score;
    }

    int32_t negamax_root(const Position& root, int depth, int32_t alpha, int32_t beta,
                         Move* moves, int n, Move& best_out) {
        order_moves(moves, n, root.stm, best_out.from, best_out.to);
        path_hashes_[0] = root.hash;
        hist_ply_ = 1;

        int32_t best_score = -INF_SCORE;
        for (int i = 0; i < n; ++i) {
            Position child = root;
            apply_move(child, moves[i]);
            int32_t sc = 0;
            const int32_t d = moves[i].score_delta_x100;
            const int32_t full_a = static_cast<int32_t>(std::clamp<int64_t>(static_cast<int64_t>(d) - beta, -INF_SCORE, INF_SCORE));
            const int32_t full_b = static_cast<int32_t>(std::clamp<int64_t>(static_cast<int64_t>(d) - alpha, -INF_SCORE, INF_SCORE));
            if (i == 0) {
                sc = d - negamax(child, depth - 1, full_a, full_b, 1);
            } else {
                const int32_t zw_b = full_b;
                const int32_t zw_a = static_cast<int32_t>(std::clamp<int64_t>(static_cast<int64_t>(zw_b) - 1, -INF_SCORE, INF_SCORE));
                sc = d - negamax(child, depth - 1, zw_a, zw_b, 1);
                if (!aborted_ && sc > alpha && sc < beta) {
                    sc = d - negamax(child, depth - 1, full_a, full_b, 1);
                }
            }
            if (aborted_) return 0;
            if (sc > best_score) {
                best_score = sc;
                best_out = moves[i];
            }
            if (sc > alpha) alpha = sc;
            if (alpha >= beta) break;
        }
        return best_score;
    }
};

} // namespace damath_search_v2

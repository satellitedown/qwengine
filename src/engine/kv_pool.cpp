#include "engine/kv_pool.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qwengine::engine {
namespace {

inline std::uint64_t mix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

}  // namespace

KvBlockPool::KvBlockPool(std::int32_t total_pages, std::uint32_t max_checkpoints,
                         std::size_t checkpoint_bytes)
    : total_pages_(total_pages),
      max_checkpoints_(max_checkpoints),
      checkpoint_bytes_(checkpoint_bytes),
      page_ref_(std::size_t(std::max<std::int32_t>(0, total_pages)), 0),
      page_node_(std::size_t(std::max<std::int32_t>(0, total_pages)), -1) {
    if (total_pages <= 0) throw std::invalid_argument("KvBlockPool: total_pages must be positive");
    free_pages_.reserve(std::size_t(total_pages));
    for (std::int32_t p = total_pages - 1; p >= 0; --p) free_pages_.push_back(p);
    Node root;
    root.id = 0;
    nodes_.emplace(0, std::move(root));
}

KvBlockPool::BlockHash KvBlockPool::hash_block(BlockHash parent,
                                               std::span<const std::int32_t> blk_tokens,
                                               std::uint64_t vision_digest) noexcept {
    std::uint64_t h1 = mix64(parent.h1 ^ vision_digest ^ 0x243f6a8885a308d3ull);
    std::uint64_t h2 = mix64(parent.h2 ^ (vision_digest * 0x13198a2e03707344ull));
    for (std::int32_t tok : blk_tokens) {
        const std::uint64_t v = static_cast<std::uint64_t>(static_cast<std::uint32_t>(tok));
        h1                    = mix64(h1 ^ v);
        h2                    = mix64(h2 + v * 0x9e3779b97f4a7c15ull);
    }
    return {h1, h2};
}

std::uint64_t KvBlockPool::vision_digest_for_range(std::span<const PoolVisionSpan> vision,
                                                   std::int32_t begin, std::int32_t end) noexcept {
    std::uint64_t d = 0;
    for (const auto& v : vision) {
        const std::int32_t v_end = v.offset + v.count;
        if (v_end <= begin || v.offset >= end) continue;
        d = mix64(d ^ static_cast<std::uint64_t>(v.offset - begin) ^
                  (static_cast<std::uint64_t>(v.count) << 32) ^ v.hash);
    }
    return d;
}

void KvBlockPool::retain_page(std::int32_t page) {
    if (page < 0 || page >= total_pages_) throw std::out_of_range("KvBlockPool::retain_page");
    ++page_ref_[std::size_t(page)];
}

void KvBlockPool::release_page(std::int32_t page) {
    if (page < 0 || page >= total_pages_) throw std::out_of_range("KvBlockPool::release_page");
    auto& ref = page_ref_[std::size_t(page)];
    if (ref <= 0) throw std::logic_error("KvBlockPool::release_page underflow");
    --ref;
    if (ref == 0 && page_node_[std::size_t(page)] < 0) {
        free_pages_.push_back(page);
    }
}

void KvBlockPool::release_pages(std::span<const std::int32_t> pages) {
    for (std::int32_t p : pages) {
        if (p >= 0) release_page(p);
    }
}

bool KvBlockPool::evict_one_leaf() {
    std::int32_t victim_id  = -1;
    std::uint64_t best_tick = std::numeric_limits<std::uint64_t>::max();
    for (const auto& [id, node] : nodes_) {
        if (id == 0) continue;
        if (!node.children.empty()) continue;
        if (node.phys_page < 0 || page_ref_[std::size_t(node.phys_page)] > 0) continue;
        if (node.last_use < best_tick) {
            best_tick = node.last_use;
            victim_id = id;
        }
    }
    if (victim_id < 0) {
        // Also try freeing an unreferenced tail checkpoint page if any checkpoint holds one.
        if (live_checkpoints_ > 0) {
            evict_oldest_checkpoint();
            if (!free_pages_.empty()) return true;
        }
        return false;
    }

    Node& victim             = nodes_.at(victim_id);
    const std::int32_t p     = victim.phys_page;
    const std::int32_t par   = victim.parent;
    const BlockHash key      = victim.key;
    for (auto& ck : victim.checkpoints) {
        if (ck.tail_page >= 0) release_page(ck.tail_page);
        if (ck.buffer) free_ckpt_bufs_.push_back(std::move(ck.buffer));
        --live_checkpoints_;
    }
    victim.checkpoints.clear();
    if (par >= 0) {
        auto it = nodes_.find(par);
        if (it != nodes_.end()) it->second.children.erase(key);
    }
    nodes_.erase(victim_id);
    page_node_[std::size_t(p)] = -1;
    if (page_ref_[std::size_t(p)] == 0) free_pages_.push_back(p);
    return true;
}

void KvBlockPool::evict_oldest_checkpoint() {
    std::int32_t best_node = -1;
    std::size_t best_idx   = 0;
    std::uint64_t best_use = std::numeric_limits<std::uint64_t>::max();
    for (auto& [id, node] : nodes_) {
        for (std::size_t i = 0; i < node.checkpoints.size(); ++i) {
            if (node.checkpoints[i].last_use < best_use) {
                best_use  = node.checkpoints[i].last_use;
                best_node = id;
                best_idx  = i;
            }
        }
    }
    if (best_node < 0) return;
    auto& vec = nodes_.at(best_node).checkpoints;
    auto& ck  = vec[best_idx];
    if (ck.tail_page >= 0) release_page(ck.tail_page);
    if (ck.buffer) free_ckpt_bufs_.push_back(std::move(ck.buffer));
    vec.erase(vec.begin() + static_cast<std::ptrdiff_t>(best_idx));
    --live_checkpoints_;
}

std::unique_ptr<PinnedHostBuffer> KvBlockPool::acquire_checkpoint_buffer() {
    if (max_checkpoints_ == 0 || checkpoint_bytes_ == 0) return nullptr;
    if (static_cast<std::uint32_t>(live_checkpoints_) >= max_checkpoints_) {
        evict_oldest_checkpoint();
    }
    if (!free_ckpt_bufs_.empty()) {
        auto buf = std::move(free_ckpt_bufs_.back());
        free_ckpt_bufs_.pop_back();
        return buf;
    }
    try {
        return std::make_unique<PinnedHostBuffer>(checkpoint_bytes_);
    } catch (const std::exception& e) {
        spdlog::warn("KvBlockPool: pinned checkpoint allocation failed: {}", e.what());
        if (live_checkpoints_ > 0) {
            evict_oldest_checkpoint();
            if (!free_ckpt_bufs_.empty()) {
                auto buf = std::move(free_ckpt_bufs_.back());
                free_ckpt_bufs_.pop_back();
                return buf;
            }
        }
        return nullptr;
    }
}

std::vector<std::int32_t> KvBlockPool::alloc_pages(std::int32_t count) {
    if (count <= 0) return {};
    while (static_cast<std::int32_t>(free_pages_.size()) < count) {
        if (!evict_one_leaf()) return {};
    }
    std::vector<std::int32_t> out;
    out.reserve(std::size_t(count));
    for (std::int32_t i = 0; i < count; ++i) {
        const std::int32_t p = free_pages_.back();
        free_pages_.pop_back();
        page_ref_[std::size_t(p)] = 1;
        out.push_back(p);
    }
    return out;
}

std::int32_t KvBlockPool::insert_full_pages(std::span<const std::int32_t> tokens,
                                            std::span<const PoolVisionSpan> vision,
                                            std::vector<std::int32_t>& slot_pages,
                                            std::int32_t num_full) {
    std::int32_t cur_id = 0;
    BlockHash cur_hash{};
    const std::uint64_t now = ++clock_;
    nodes_.at(0).last_use   = now;

    for (std::int32_t b = 0; b < num_full; ++b) {
        const std::int32_t begin = b * kPageTokens;
        const std::int32_t end   = begin + kPageTokens;
        const auto blk_toks      = tokens.subspan(std::size_t(begin), std::size_t(kPageTokens));
        const std::uint64_t vis  = vision_digest_for_range(vision, begin, end);
        const BlockHash h        = hash_block(cur_hash, blk_toks, vis);

        Node& parent = nodes_.at(cur_id);
        auto it      = parent.children.find(h);
        if (it != parent.children.end()) {
            Node& existing = nodes_.at(it->second);
            if (existing.vision_digest == vis &&
                std::equal(existing.tokens.begin(), existing.tokens.end(), blk_toks.begin())) {
                existing.last_use = now;
                // Deduplicate: switch slot_pages[b] to canonical cached page if different.
                const std::int32_t old_p = slot_pages[std::size_t(b)];
                if (old_p != existing.phys_page) {
                    retain_page(existing.phys_page);
                    release_page(old_p);
                    slot_pages[std::size_t(b)] = existing.phys_page;
                }
                cur_id   = existing.id;
                cur_hash = h;
                continue;
            }
            // Rare hash collision with different tokens: stop extending radix tree here.
            return cur_id;
        }

        const std::int32_t p = slot_pages[std::size_t(b)];
        if (page_node_[std::size_t(p)] >= 0) {
            // Physical page already owned by another radix node (cannot dual-own).
            return cur_id;
        }
        Node child;
        child.id            = next_node_id_++;
        child.parent        = cur_id;
        child.phys_page     = p;
        child.key           = h;
        child.tokens.assign(blk_toks.begin(), blk_toks.end());
        child.vision_digest = vis;
        child.last_use      = now;
        const std::int32_t child_id = child.id;
        parent.children.emplace(h, child_id);
        nodes_.emplace(child_id, std::move(child));
        page_node_[std::size_t(p)] = child_id;
        cur_id                     = child_id;
        cur_hash                   = h;
    }
    return cur_id;
}

PrefixMatch KvBlockPool::match_prefix(std::span<const std::int32_t> tokens,
                                      std::span<const PoolVisionSpan> vision) {
    PrefixMatch best;
    const std::int32_t n = static_cast<std::int32_t>(tokens.size());
    if (n <= 1) return best;  // must leave at least 1 token to prefill

    const std::int32_t max_pos  = n - 1;
    const std::int32_t max_full = max_pos / kPageTokens;
    const std::uint64_t now     = ++clock_;

    std::int32_t cur_id = 0;
    BlockHash cur_hash{};
    std::vector<std::int32_t> path_pages;
    path_pages.reserve(std::size_t(max_full));

    auto consider_node = [&](Node& node, std::int32_t base_pos) {
        for (auto& ck : node.checkpoints) {
            if (ck.position <= best.reused_tokens || ck.position > max_pos) continue;
            const std::int32_t tail_len = ck.position - base_pos;
            if (tail_len < 0 || tail_len >= kPageTokens) continue;
            if (tail_len > 0) {
                if (ck.tail_page < 0 ||
                    static_cast<std::int32_t>(ck.tail_tokens.size()) != tail_len) {
                    continue;
                }
                const std::uint64_t vis = vision_digest_for_range(vision, base_pos, ck.position);
                if (vis != ck.tail_vision_hash) continue;
                if (!std::equal(ck.tail_tokens.begin(), ck.tail_tokens.end(),
                                tokens.begin() + base_pos)) {
                    continue;
                }
            }
            ck.last_use          = now;
            best.reused_tokens   = ck.position;
            best.rope_delta      = ck.rope_delta;
            best.history         = ck.history;
            best.checkpoint_data = ck.buffer->data();
            best.full_pages      = path_pages;
            best.tail_src_page   = tail_len > 0 ? ck.tail_page : -1;
        }
    };

    // Check root node (checkpoints with position < 64).
    consider_node(nodes_.at(0), 0);

    for (std::int32_t b = 0; b < max_full; ++b) {
        const std::int32_t begin = b * kPageTokens;
        const std::int32_t end   = begin + kPageTokens;
        const auto blk_toks      = tokens.subspan(std::size_t(begin), std::size_t(kPageTokens));
        const std::uint64_t vis  = vision_digest_for_range(vision, begin, end);
        const BlockHash h        = hash_block(cur_hash, blk_toks, vis);

        Node& parent = nodes_.at(cur_id);
        auto it      = parent.children.find(h);
        if (it == parent.children.end()) break;
        Node& child = nodes_.at(it->second);
        if (child.vision_digest != vis ||
            !std::equal(child.tokens.begin(), child.tokens.end(), blk_toks.begin())) {
            break;
        }
        child.last_use = now;
        path_pages.push_back(child.phys_page);
        consider_node(child, end);
        cur_id   = child.id;
        cur_hash = h;
    }

    // Retain the winning match's full pages so they cannot be evicted while in use.
    for (std::int32_t p : best.full_pages) retain_page(p);
    return best;
}

std::int32_t KvBlockPool::available_pages() const noexcept {
    std::int32_t avail = static_cast<std::int32_t>(free_pages_.size());
    for (std::int32_t p = 0; p < total_pages_; ++p) {
        if (page_ref_[std::size_t(p)] == 0 && page_node_[std::size_t(p)] >= 0) ++avail;
    }
    return avail;
}

KvPoolStats KvBlockPool::stats() const noexcept {
    KvPoolStats s;
    s.total_pages = total_pages_;
    s.free_pages  = static_cast<std::int32_t>(free_pages_.size());
    s.checkpoints = live_checkpoints_;
    for (std::int32_t p = 0; p < total_pages_; ++p) {
        if (page_ref_[std::size_t(p)] > 0) ++s.active_pages;
        else if (page_node_[std::size_t(p)] >= 0) ++s.cached_pages;
    }
    s.pinned_bytes =
        static_cast<std::size_t>(live_checkpoints_ + static_cast<std::int32_t>(free_ckpt_bufs_.size())) *
        checkpoint_bytes_;
    return s;
}

void KvBlockPool::clear() {
    for (auto& [id, node] : nodes_) {
        for (auto& ck : node.checkpoints) {
            if (ck.tail_page >= 0) release_page(ck.tail_page);
            if (ck.buffer) free_ckpt_bufs_.push_back(std::move(ck.buffer));
        }
    }
    nodes_.clear();
    live_checkpoints_ = 0;
    next_node_id_     = 1;
    std::fill(page_node_.begin(), page_node_.end(), -1);
    free_pages_.clear();
    for (std::int32_t p = total_pages_ - 1; p >= 0; --p) {
        if (page_ref_[std::size_t(p)] == 0) free_pages_.push_back(p);
    }
    Node root;
    root.id = 0;
    nodes_.emplace(0, std::move(root));
}

}  // namespace qwengine::engine

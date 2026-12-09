#pragma once

// Paged physical KV-block allocator + hash-indexed Radix prefix cache + LRU pinned-RAM
// recurrent checkpoints (GDN + PLE + QSA raw-key rings + DFlash2 rings) for multi-session
// and continuous-batching serving in qwengine.
#include "core/arena.h"
#include "core/host_memory.h"
#include "io/ple_store.h"
#include "kernels/qsa/qsa.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace qwengine::engine {

struct PoolVisionSpan {
    std::int32_t offset = 0;
    std::int32_t count  = 0;
    std::uint64_t hash  = 0;
};

struct PrefixMatch {
    std::int32_t reused_tokens = 0;
    std::int32_t rope_delta    = 0;
    io::NgramHistory history{};
    const void* checkpoint_data = nullptr;
    std::vector<std::int32_t> full_pages;  // ref-counted physical pages for [0 .. reused/64)
    std::int32_t tail_src_page = -1;       // if reused % 64 != 0, physical page to CoW-copy
};

struct KvPoolStats {
    std::int32_t total_pages   = 0;
    std::int32_t free_pages    = 0;
    std::int32_t cached_pages  = 0;
    std::int32_t active_pages  = 0;
    std::int32_t checkpoints   = 0;
    std::size_t pinned_bytes   = 0;
};

class KvBlockPool {
public:
    static constexpr std::int32_t kPageTokens = kernels::kQsaKvPageTokens;  // 64

    KvBlockPool(std::int32_t total_pages, std::uint32_t max_checkpoints,
                std::size_t checkpoint_bytes);

    // Reserve `count` fresh private physical pages (ref_count = 1 each). Evicts unreferenced
    // LRU radix leaf pages if needed. Returns empty vector if insufficient pages are available.
    [[nodiscard]] std::vector<std::int32_t> alloc_pages(std::int32_t count);

    // Increment/decrement active reference count on a physical page.
    void retain_page(std::int32_t page);
    void release_page(std::int32_t page);
    void release_pages(std::span<const std::int32_t> pages);

    // Find the deepest cached recurrent checkpoint matching a strict prefix of `tokens`
    // (position <= min(lcp - 1, tokens.size() - 1)). Retains all returned `full_pages`!
    // Caller must later release them (and allocate + CoW-copy `tail_src_page` if >= 0).
    [[nodiscard]] PrefixMatch match_prefix(std::span<const std::int32_t> tokens,
                                           std::span<const PoolVisionSpan> vision);

    // Register full 64-token prefix pages [0 .. pos/64) into the Radix tree (deduplicating
    // against already-cached identical blocks — updates `slot_pages` in place to point to the
    // canonical shared page and releases duplicates!) and attach a pinned recurrent checkpoint
    // at `pos`. `fill_checkpoint(void* host_dst)` populates the pinned buffer.
    template <class FillFn>
    bool record_checkpoint(std::span<const std::int32_t> tokens,
                           std::span<const PoolVisionSpan> vision,
                           std::vector<std::int32_t>& slot_pages, std::int32_t pos,
                           std::int32_t rope_delta, const io::NgramHistory& history,
                           FillFn&& fill_checkpoint);

    [[nodiscard]] std::int32_t available_pages() const noexcept;
    [[nodiscard]] KvPoolStats stats() const noexcept;
    void clear();

private:
    struct BlockHash {
        std::uint64_t h1 = 0;
        std::uint64_t h2 = 0;
        bool operator==(const BlockHash& o) const noexcept { return h1 == o.h1 && h2 == o.h2; }
    };
    struct BlockHashHasher {
        std::size_t operator()(const BlockHash& b) const noexcept {
            return static_cast<std::size_t>(b.h1 ^ (b.h2 * 0x9e3779b97f4a7c15ull));
        }
    };

    struct Checkpoint {
        std::int32_t position    = 0;  // exact token position
        std::int32_t rope_delta  = 0;
        io::NgramHistory history{};
        std::vector<std::int32_t> tail_tokens;  // tokens [floor(pos/64)*64 .. pos)
        std::uint64_t tail_vision_hash = 0;
        std::int32_t tail_page         = -1;    // retained physical page if pos % 64 != 0
        std::uint64_t last_use         = 0;
        std::unique_ptr<PinnedHostBuffer> buffer;
    };

    struct Node {
        std::int32_t id        = 0;
        std::int32_t parent    = -1;
        std::int32_t phys_page = -1;  // -1 for root
        BlockHash key{};
        std::vector<std::int32_t> tokens;  // exact 64 tokens for collision-free verification
        std::uint64_t vision_digest = 0;
        std::uint64_t last_use      = 0;
        std::unordered_map<BlockHash, std::int32_t, BlockHashHasher> children;
        std::vector<Checkpoint> checkpoints;  // checkpoints anchored at this node's full-page prefix
    };

    static BlockHash hash_block(BlockHash parent, std::span<const std::int32_t> blk_tokens,
                                std::uint64_t vision_digest) noexcept;
    static std::uint64_t vision_digest_for_range(std::span<const PoolVisionSpan> vision,
                                                 std::int32_t begin, std::int32_t end) noexcept;

    bool evict_one_leaf();
    void evict_oldest_checkpoint();
    std::unique_ptr<PinnedHostBuffer> acquire_checkpoint_buffer();
    std::int32_t insert_full_pages(std::span<const std::int32_t> tokens,
                                   std::span<const PoolVisionSpan> vision,
                                   std::vector<std::int32_t>& slot_pages, std::int32_t num_full);

    std::int32_t total_pages_      = 0;
    std::uint32_t max_checkpoints_ = 0;
    std::size_t checkpoint_bytes_  = 0;
    std::uint64_t clock_           = 0;

    std::vector<std::int32_t> free_pages_;
    std::vector<std::int32_t> page_ref_;   // active slot + checkpoint refs per physical page
    std::vector<std::int32_t> page_node_;  // radix node owning this physical page (-1 if none)

    std::unordered_map<std::int32_t, Node> nodes_;
    std::int32_t next_node_id_ = 1;  // 0 = root
    std::int32_t live_checkpoints_ = 0;
    std::vector<std::unique_ptr<PinnedHostBuffer>> free_ckpt_bufs_;
};

template <class FillFn>
bool KvBlockPool::record_checkpoint(std::span<const std::int32_t> tokens,
                                    std::span<const PoolVisionSpan> vision,
                                    std::vector<std::int32_t>& slot_pages, std::int32_t pos,
                                    std::int32_t rope_delta, const io::NgramHistory& history,
                                    FillFn&& fill_checkpoint) {
    if (max_checkpoints_ == 0 || pos <= 0 || pos > static_cast<std::int32_t>(tokens.size())) {
        return false;
    }
    const std::int32_t num_full = pos / kPageTokens;
    const std::int32_t tail_len = pos % kPageTokens;
    const std::int32_t req_pages = num_full + (tail_len > 0 ? 1 : 0);
    if (static_cast<std::int32_t>(slot_pages.size()) < req_pages) return false;

    const std::int32_t node_id = insert_full_pages(tokens, vision, slot_pages, num_full);
    Node& node                 = nodes_.at(node_id);
    const std::int32_t tail_begin = num_full * kPageTokens;
    const std::uint64_t tail_vis =
        tail_len > 0 ? vision_digest_for_range(vision, tail_begin, pos) : 0;

    // Check if an identical checkpoint already exists on this node.
    for (auto& ck : node.checkpoints) {
        if (ck.position == pos && ck.rope_delta == rope_delta && ck.tail_vision_hash == tail_vis &&
            static_cast<std::int32_t>(ck.tail_tokens.size()) == tail_len &&
            std::equal(ck.tail_tokens.begin(), ck.tail_tokens.end(), tokens.begin() + tail_begin)) {
            ck.last_use = ++clock_;
            return true;
        }
    }

    auto buf = acquire_checkpoint_buffer();
    if (!buf) return false;
    fill_checkpoint(buf->data());

    Checkpoint ck;
    ck.position         = pos;
    ck.rope_delta       = rope_delta;
    ck.history          = history;
    ck.tail_vision_hash = tail_vis;
    ck.last_use         = ++clock_;
    ck.buffer           = std::move(buf);
    if (tail_len > 0) {
        ck.tail_tokens.assign(tokens.begin() + tail_begin, tokens.begin() + pos);
        ck.tail_page = slot_pages[std::size_t(num_full)];
        retain_page(ck.tail_page);
    }
    node.checkpoints.push_back(std::move(ck));
    ++live_checkpoints_;
    return true;
}

}  // namespace qwengine::engine

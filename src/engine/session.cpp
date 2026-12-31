#include "engine/session.h"

#include "model/runtime.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <signal.h>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace qwengine::engine {

namespace {
constexpr std::int32_t kMinBranchPosition = 256;
constexpr std::size_t kDefaultBranchBudgetBytes = 1536ULL << 20;  // 1.5 GiB pageable host RAM
constexpr char kDiskMagic[8] = {'Q', 'W', 'K', 'V', 'C', '0', '0', '1'};
constexpr std::uint32_t kDiskVersion = 3;

struct DiskHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t flags;  // bit0=dense_bf16, bit1=mtp, bit2=dflash
    std::uint64_t fingerprint;
    std::uint64_t prefix_hash;
    std::uint64_t snapshot_bytes;
    std::int32_t position;
    std::uint32_t token_count;
    std::int32_t loop_passes;
    std::uint8_t kv_format;
    std::uint8_t reserved[3];
    std::int32_t hist_prev1;
    std::int32_t hist_prev2;
    std::int32_t rope_delta;
    std::uint32_t vision_count;
    std::uint64_t payload_hash;
    std::uint64_t header_crc;
};
static_assert(sizeof(DiskHeader) == 88, "DiskHeader must be tightly packed (88 bytes)");
static_assert(sizeof(VisionSpan) == 16, "VisionSpan must be tightly packed (16 bytes)");

std::uint64_t fnv1a_update(std::uint64_t h, const void* data, std::size_t n) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::vector<VisionSpan> filter_vision_spans(std::span<const VisionSpan> spans,
                                            std::int32_t position) {
    std::vector<VisionSpan> out;
    for (const VisionSpan& s : spans) {
        if (s.offset <= position) out.push_back(s);
    }
    return out;
}

std::uint64_t fnv1a_prefix(std::span<const std::int32_t> tokens,
                           std::span<const VisionSpan> vision) noexcept {
    std::uint64_t h =
        fnv1a_update(14695981039346656037ULL, tokens.data(), tokens.size() * sizeof(std::int32_t));
    if (!vision.empty()) {
        h = fnv1a_update(h, vision.data(), vision.size() * sizeof(VisionSpan));
    }
    return h;
}

std::uint64_t fnv1a_payload(std::span<const std::uint8_t> payload) noexcept {
    return fnv1a_update(14695981039346656037ULL, payload.data(), payload.size());
}

std::uint64_t compute_header_crc(const DiskHeader& hdr, std::span<const std::int32_t> tokens,
                                 std::span<const VisionSpan> vision) noexcept {
    std::uint64_t h = fnv1a_update(14695981039346656037ULL, &hdr,
                                   offsetof(DiskHeader, header_crc));
    h = fnv1a_update(h, tokens.data(), tokens.size() * sizeof(std::int32_t));
    if (!vision.empty()) {
        h = fnv1a_update(h, vision.data(), vision.size() * sizeof(VisionSpan));
    }
    return h;
}

std::uint32_t make_disk_flags(const SessionStore::DiskCacheConfig& cfg) noexcept {
    return (cfg.dense_bf16 ? 1u : 0u) | (cfg.mtp ? 2u : 0u) | (cfg.dflash ? 4u : 0u);
}

std::uint64_t process_nonce() {
    static const std::uint64_t nonce = [] {
        std::random_device rd;
        std::uint64_t n = (static_cast<std::uint64_t>(rd()) << 32) ^
                          static_cast<std::uint64_t>(rd());
        n ^= static_cast<std::uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        return n;
    }();
    return nonce;
}

std::uint64_t next_write_nonce() {
    static std::atomic<std::uint64_t> counter{0};
    const std::uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::uint64_t n   = process_nonce() ^ (seq * 1099511628211ULL);
    return n != 0 ? n : seq;
}

std::string disk_filename(std::uint64_t fp, std::uint64_t prefix_hash, std::int32_t pos,
                          std::uint64_t nonce) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%016llx_%016llx_p%d_%016llx.qwkv",
                  static_cast<unsigned long long>(fp),
                  static_cast<unsigned long long>(prefix_hash), pos,
                  static_cast<unsigned long long>(nonce));
    return std::string(buf);
}

long current_process_pid() {
#if defined(_WIN32)
    return static_cast<long>(_getpid());
#else
    return static_cast<long>(::getpid());
#endif
}

std::string tmp_suffix(std::uint64_t nonce) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), ".tmp.%ld.%016llx", current_process_pid(),
                  static_cast<unsigned long long>(nonce));
    return std::string(buf);
}

// Owner PID of a `<name>.qwkv.tmp.<pid>.<nonce>` temp file, or -1 for a legacy name.
long tmp_owner_pid(const std::string& fname) {
    static const std::string mark = ".qwkv.tmp.";
    const std::size_t pos         = fname.rfind(mark);
    if (pos == std::string::npos) return -1;
    const std::size_t start = pos + mark.size();
    const std::size_t dot   = fname.find('.', start);
    if (dot == std::string::npos || dot == start || dot + 1 >= fname.size()) return -1;
    long pid = 0;
    for (std::size_t i = start; i < dot; ++i) {
        if (fname[i] < '0' || fname[i] > '9') return -1;
        if (pid > (std::numeric_limits<long>::max() - 9) / 10) return -1;
        pid = pid * 10 + (fname[i] - '0');
    }
    for (std::size_t i = dot + 1; i < fname.size(); ++i) {
        const char c = fname[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return -1;
    }
    return pid;
}

// Serializes disk-cache mutations across processes sharing one --kv-cache-dir. The lock file is
// not a .qwkv snapshot and is ignored by scans. Failure to lock is non-fatal (the save path will
// still report its own I/O failure if the directory is unusable).
class DiskCacheLock {
public:
    explicit DiskCacheLock(const std::filesystem::path& dir) {
#if defined(_WIN32)
        const std::filesystem::path lock_path = dir / ".qwkv.lock";
        handle_ = CreateFileW(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                              OPEN_ALWAYS, FILE_ATTRIBUTE_HIDDEN, nullptr);
        if (handle_ != INVALID_HANDLE_VALUE) {
            OVERLAPPED ov{};
            if (!LockFileEx(handle_, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &ov)) {
                CloseHandle(handle_);
                handle_ = INVALID_HANDLE_VALUE;
            }
        }
#else
        const std::string lock_path = (dir / ".qwkv.lock").string();
        for (;;) {
            fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
            if (fd_ >= 0 || errno != EINTR) break;
        }
        if (fd_ >= 0) {
            while (::flock(fd_, LOCK_EX) != 0) {
                if (errno == EINTR) continue;
                ::close(fd_);
                fd_ = -1;
                break;
            }
        }
#endif
    }

    ~DiskCacheLock() {
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) {
            OVERLAPPED ov{};
            (void)UnlockFileEx(handle_, 0, 1, 0, &ov);
            (void)CloseHandle(handle_);
        }
#else
        if (fd_ >= 0) {
            (void)::flock(fd_, LOCK_UN);
            (void)::close(fd_);
        }
#endif
    }

    DiskCacheLock(const DiskCacheLock&)            = delete;
    DiskCacheLock& operator=(const DiskCacheLock&) = delete;

private:
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

bool disk_file_matches_duplicate(const std::filesystem::path& path,
                                 const SessionStore::DiskCacheConfig& cfg,
                                 std::int32_t position, std::span<const std::int32_t> prefix,
                                 std::span<const VisionSpan> prefix_vision,
                                 std::uint64_t prefix_hash, std::uint64_t payload_hash,
                                 std::uint64_t snapshot_bytes) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) return false;
    const std::uint64_t fsize = std::filesystem::file_size(path, ec);
    if (ec || fsize < sizeof(DiskHeader)) return false;
    std::ifstream ifs(path, std::ios::binary);
    DiskHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
    if (std::memcmp(hdr.magic, kDiskMagic, sizeof(kDiskMagic)) != 0 ||
        hdr.version != kDiskVersion || hdr.fingerprint != cfg.fingerprint ||
        hdr.flags != make_disk_flags(cfg) || hdr.kv_format != cfg.kv_format ||
        hdr.loop_passes != cfg.loop_passes || hdr.position != position ||
        hdr.snapshot_bytes != snapshot_bytes || hdr.prefix_hash != prefix_hash ||
        hdr.payload_hash != payload_hash || hdr.token_count != prefix.size() ||
        hdr.vision_count != prefix_vision.size()) {
        return false;
    }
    const std::uint64_t token_bytes =
        static_cast<std::uint64_t>(prefix.size()) * sizeof(std::int32_t);
    const std::uint64_t vision_bytes =
        static_cast<std::uint64_t>(prefix_vision.size()) * sizeof(VisionSpan);
    std::uint64_t remaining = fsize - sizeof(DiskHeader);
    if (token_bytes > remaining || vision_bytes > remaining - token_bytes) return false;
    remaining -= token_bytes + vision_bytes;
    if (remaining != snapshot_bytes) return false;
    std::vector<std::int32_t> tokens(prefix.size());
    std::vector<VisionSpan> vision(prefix_vision.size());
    if (token_bytes > 0 &&
        !ifs.read(reinterpret_cast<char*>(tokens.data()), static_cast<std::streamsize>(token_bytes))) {
        return false;
    }
    if (vision_bytes > 0 &&
        !ifs.read(reinterpret_cast<char*>(vision.data()),
                  static_cast<std::streamsize>(vision_bytes))) {
        return false;
    }
    return tokens == std::vector<std::int32_t>(prefix.begin(), prefix.end()) &&
           vision == std::vector<VisionSpan>(prefix_vision.begin(), prefix_vision.end()) &&
           compute_header_crc(hdr, tokens, vision) == hdr.header_crc;
}

bool find_existing_disk_duplicate(const SessionStore::DiskCacheConfig& cfg,
                                  std::int32_t position, std::span<const std::int32_t> prefix,
                                  std::span<const VisionSpan> prefix_vision,
                                  std::uint64_t prefix_hash, std::uint64_t payload_hash,
                                  std::uint64_t snapshot_bytes) {
    char name_prefix[128];
    std::snprintf(name_prefix, sizeof(name_prefix), "%016llx_%016llx_p%d_",
                  static_cast<unsigned long long>(cfg.fingerprint),
                  static_cast<unsigned long long>(prefix_hash), position);
    const std::string prefix_string(name_prefix);
    std::error_code iter_ec;
    for (std::filesystem::directory_iterator it(cfg.dir, iter_ec), end; !iter_ec && it != end;
         it.increment(iter_ec)) {
        const std::filesystem::directory_entry& dirent = *it;
        std::error_code ec;
        if (!dirent.is_regular_file(ec) || ec) continue;
        if (dirent.path().extension() != ".qwkv") continue;
        const std::string fname = dirent.path().filename().string();
        if (fname.rfind(prefix_string, 0) != 0) continue;
        if (disk_file_matches_duplicate(dirent.path(), cfg, position, prefix, prefix_vision,
                                        prefix_hash, payload_hash, snapshot_bytes)) {
            return true;
        }
    }
    return false;
}

bool process_is_alive(long pid) {
    if (pid <= 0) return false;
#if defined(_WIN32)
    const HANDLE handle =
        OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (handle == nullptr) { return GetLastError() == ERROR_ACCESS_DENIED; }
    DWORD code = 0;
    const bool alive =
        GetExitCodeProcess(handle, &code) != 0 && code == STILL_ACTIVE;
    CloseHandle(handle);
    return alive;
#else
    if (::kill(static_cast<pid_t>(pid), 0) == 0) return true;
    return errno == EPERM;
#endif
}

} // namespace

SessionStore::SessionStore(std::uint32_t slots, bool mtp_layer)
    : slots_(slots), mtp_layer_(mtp_layer) {
    branch_budget_bytes_ = slots_ > 0 ? kDefaultBranchBudgetBytes : 0;
    if (const char* env = std::getenv("QWENGINE_BRANCH_CACHE_MB")) {
        const long mb        = std::atol(env);
        branch_budget_bytes_ = mb > 0 ? (static_cast<std::size_t>(mb) << 20) : 0;
    }
    if (const char* env = std::getenv("QWENGINE_MAX_BRANCHES")) {
        const long n  = std::atol(env);
        max_branches_ = n > 0 ? static_cast<std::size_t>(std::min<long>(n, 256)) : 0;
    }
}

SessionStore::~SessionStore() {
    if (pending_async_ && async_done_ != nullptr) {
        cudaEventSynchronize(async_done_);
        pending_async_ = false;
    }
    if (async_ready_ != nullptr) cudaEventDestroy(async_ready_);
    if (async_done_ != nullptr) cudaEventDestroy(async_done_);
}

void SessionStore::preallocate(std::size_t snapshot_bytes) {
    if (slots_ == 0 || snapshot_bytes == 0 || !free_.empty() || !entries_.empty()) return;
    try {
        free_.push_back(std::make_unique<PinnedHostBuffer>(snapshot_bytes));
    } catch (const std::exception& error) {
        spdlog::warn("session snapshot preallocation failed: {}", error.what());
    }
}

void SessionStore::sync_async() {
    if (!pending_async_) return;
    if (async_done_ != nullptr) {
        const cudaError_t err = cudaEventSynchronize(async_done_);
        if (err != cudaSuccess) {
            pending_async_ = false;
            throw std::runtime_error(std::string("session async snapshot sync failed: ") +
                                     cudaGetErrorString(err));
        }
    }
    pending_async_ = false;
}

std::size_t common_prefix(std::span<const std::int32_t> a,
                          std::span<const std::int32_t> b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i       = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

std::size_t common_prefix_with_vision(std::span<const std::int32_t> a,
                                      std::span<const std::int32_t> b,
                                      std::span<const VisionSpan> a_vision,
                                      std::span<const VisionSpan> b_vision) noexcept {
    std::size_t lcp         = common_prefix(a, b);
    const std::size_t min_i = std::min(a_vision.size(), b_vision.size());
    for (std::size_t i = 0; i < min_i; ++i) {
        const VisionSpan& va = a_vision[i];
        const VisionSpan& vb = b_vision[i];
        const std::size_t sa = static_cast<std::size_t>(va.offset);
        const std::size_t sb = static_cast<std::size_t>(vb.offset);
        if (sa >= lcp && sb >= lcp) break;
        if (va.offset != vb.offset || va.count != vb.count || va.hash != vb.hash) {
            lcp = std::min(lcp, std::min(sa, sb));
            break;
        }
    }
    if (a_vision.size() > min_i) {
        lcp = std::min(lcp, static_cast<std::size_t>(a_vision[min_i].offset));
    }
    if (b_vision.size() > min_i) {
        lcp = std::min(lcp, static_cast<std::size_t>(b_vision[min_i].offset));
    }
    return lcp;
}

std::size_t reuse_limit(std::size_t lcp, std::size_t prompt_len, bool mtp_layer) noexcept {
    const std::size_t need = mtp_layer ? 1 : 0;
    if (lcp <= need || prompt_len == 0) return 0;
    return std::min(lcp - need, prompt_len - 1);
}

std::optional<std::size_t> select_snapshot(std::span<const std::int32_t> positions,
                                           std::size_t lcp, std::size_t prompt_len,
                                           bool mtp_layer) {
    const std::size_t limit = reuse_limit(lcp, prompt_len, mtp_layer);
    if (limit == 0) return std::nullopt;
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        const std::int32_t p = positions[i];
        if (p <= 0 || static_cast<std::size_t>(p) > limit) continue;
        if (!best || p > positions[*best]) best = i;
    }
    return best;
}

std::int32_t SessionStore::preview_live_reuse(std::size_t lcp, std::size_t prompt_len) const {
    std::vector<std::int32_t> positions;
    positions.reserve(entries_.size());
    for (const Entry& e : entries_) positions.push_back(e.position);
    const auto index = select_snapshot(positions, lcp, prompt_len, mtp_layer_);
    return index ? entries_[*index].position : 0;
}

std::int32_t SessionStore::restore_best(model::ModelRuntime& rt, std::size_t lcp,
                                        std::size_t prompt_len) {
    sync_async();
    std::vector<std::int32_t> positions;
    positions.reserve(entries_.size());
    for (const Entry& e : entries_) positions.push_back(e.position);
    const auto index = select_snapshot(positions, lcp, prompt_len, mtp_layer_);
    if (!index) return 0;
    Entry& entry   = entries_[*index];
    entry.last_use = ++clock_;
    rt.restore_from(entry.buffer->data(), entry.position, entry.history);
    rt.set_rope_delta(entry.rope_delta);
    return entry.position;
}

std::optional<SessionStore::BranchMatch>
SessionStore::find_best_branch(std::span<const std::int32_t> prompt,
                               std::span<const VisionSpan> prompt_vision) const {
    if (branches_.empty() || prompt.size() <= 1) return std::nullopt;
    std::optional<BranchMatch> best;
    for (const Branch& b : branches_) {
        const std::size_t lcp =
            common_prefix_with_vision(b.tokens, prompt, b.vision, prompt_vision);
        const std::size_t limit = reuse_limit(lcp, prompt.size(), mtp_layer_);
        std::int32_t match_pos  = 0;
        if (b.position > 0 && static_cast<std::size_t>(b.position) <= limit) {
            match_pos = b.position;
        } else if (b.checkpoint.has_value() && b.checkpoint->position > 0 &&
                   static_cast<std::size_t>(b.checkpoint->position) <= limit) {
            match_pos = b.checkpoint->position;
        }
        if (match_pos <= 0) continue;
        if (!best || match_pos > best->position) {
            best = BranchMatch{b.id, match_pos};
        }
    }
    return best;
}

bool SessionStore::park_branch_raw(std::int32_t position, std::int32_t rope_delta,
                                   const io::NgramHistory& history,
                                   std::span<const std::int32_t> seq,
                                   std::span<const std::uint8_t> payload,
                                   std::uint64_t protect_branch_id,
                                   std::span<const VisionSpan> seq_vision,
                                   std::optional<BranchCheckpoint> checkpoint) {
    if (slots_ == 0 || branch_budget_bytes_ == 0 || max_branches_ == 0) return false;
    if (position < kMinBranchPosition || static_cast<std::size_t>(position) >= seq.size()) {
        return false;
    }
    const std::size_t need = payload.size();
    if (need == 0 || need > branch_budget_bytes_) return false;
    if (checkpoint.has_value()) {
        if (checkpoint->position < kMinBranchPosition || checkpoint->position >= position ||
            checkpoint->fixed_state.empty() ||
            need + checkpoint->fixed_state.size() > branch_budget_bytes_) {
            checkpoint.reset();
        }
    }
    const std::size_t total_need = need + (checkpoint ? checkpoint->fixed_state.size() : 0);
    const std::vector<VisionSpan> prefix_vision = filter_vision_spans(seq_vision, position);

    // Deduplicate: if a parked branch is an earlier turn of the same conversation (its end or
    // prompt-end checkpoint is a reusable prefix of `seq`) and is not protected, replace in place.
    for (auto it = branches_.begin(); it != branches_.end();) {
        const std::int32_t dedup_pos =
            it->checkpoint.has_value() ? it->checkpoint->position : it->position;
        const std::size_t lcp =
            common_prefix_with_vision(it->tokens, seq, it->vision, prefix_vision);
        if (it->id != protect_branch_id && it->position <= position &&
            reuse_limit(lcp, seq.size(), mtp_layer_) >= static_cast<std::size_t>(dedup_pos)) {
            branch_bytes_ -= it->total_bytes();
            it = branches_.erase(it);
        } else {
            ++it;
        }
    }

    // Evict LRU non-protected branches until within both slot and byte budgets.
    while (!branches_.empty() && (branches_.size() >= max_branches_ ||
                                  branch_bytes_ + total_need > branch_budget_bytes_)) {
        auto victim = branches_.end();
        for (auto it = branches_.begin(); it != branches_.end(); ++it) {
            if (it->id == protect_branch_id) continue;
            if (victim == branches_.end() || it->last_use < victim->last_use) victim = it;
        }
        if (victim == branches_.end()) return false;
        branch_bytes_ -= victim->total_bytes();
        branches_.erase(victim);
    }

    try {
        Branch b;
        b.id         = next_branch_id_++;
        b.position   = position;
        b.rope_delta = rope_delta;
        b.history    = history;
        b.last_use   = ++clock_;
        b.tokens.assign(seq.begin(), seq.begin() + static_cast<std::ptrdiff_t>(position) + 1);
        b.vision     = prefix_vision;
        b.data.assign(payload.begin(), payload.end());
        b.checkpoint = std::move(checkpoint);
        branch_bytes_ += b.total_bytes();
        branches_.push_back(std::move(b));
        spdlog::debug("parked branch {} at {} tokens (ckpt={}, {:.1f} MiB, {}/{} cached)",
                      branches_.back().id, position,
                      branches_.back().checkpoint ? branches_.back().checkpoint->position : 0,
                      double(branches_.back().total_bytes()) / double(1 << 20), branches_.size(),
                      max_branches_);
        return true;
    } catch (const std::exception& error) {
        spdlog::warn("branch cache park failed: {}", error.what());
        return false;
    }
}

bool SessionStore::park_branch(const model::ModelRuntime& rt, std::span<const std::int32_t> seq,
                               std::uint64_t protect_branch_id,
                               std::span<const VisionSpan> seq_vision,
                               SessionStore* linear_source,
                               const model::KvSpill* spill) {
    sync_async();
    SessionStore* src = linear_source != nullptr ? linear_source : this;
    if (src != this) src->sync_async();
    if (slots_ == 0 || branch_budget_bytes_ == 0 || max_branches_ == 0) return false;
    const std::int32_t pos = rt.position();
    if (pos < kMinBranchPosition || static_cast<std::size_t>(pos) >= seq.size()) return false;
    const std::size_t need = rt.full_snapshot_bytes(pos);
    if (need == 0 || need > branch_budget_bytes_) return false;

    // Pick the deepest linear snapshot before `pos` (typically the prompt-end snapshot) so the
    // parked branch remains reusable even if the next turn diverges in the generated tail.
    std::optional<BranchCheckpoint> checkpoint;
    const Entry* best_ckpt = nullptr;
    for (const Entry& e : src->entries_) {
        if (e.position >= kMinBranchPosition && e.position < pos && e.buffer != nullptr &&
            e.buffer->data() != nullptr && e.buffer->size() > 0) {
            if (best_ckpt == nullptr || e.position > best_ckpt->position) best_ckpt = &e;
        }
    }
    try {
        if (best_ckpt != nullptr && need + best_ckpt->buffer->size() <= branch_budget_bytes_) {
            BranchCheckpoint ck;
            ck.position   = best_ckpt->position;
            ck.rope_delta = best_ckpt->rope_delta;
            ck.history    = best_ckpt->history;
            const auto* p = static_cast<const std::uint8_t*>(best_ckpt->buffer->data());
            ck.fixed_state.assign(p, p + best_ckpt->buffer->size());
            checkpoint = std::move(ck);
        }
        std::vector<std::uint8_t> payload(need);
        rt.snapshot_full_to(payload.data(), pos, spill);
        return park_branch_raw(pos, rt.rope_delta(), rt.ngram_history(), seq, payload,
                               protect_branch_id, seq_vision, std::move(checkpoint));
    } catch (const std::exception& error) {
        spdlog::warn("branch cache park failed: {}", error.what());
        return false;
    }
}

std::int32_t SessionStore::restore_branch(model::ModelRuntime& rt, std::uint64_t branch_id,
                                          std::int32_t target_position,
                                          std::vector<VisionSpan>* out_vision,
                                          SessionStore* live) {
    sync_async();
    auto it = std::find_if(branches_.begin(), branches_.end(),
                           [branch_id](const Branch& b) { return b.id == branch_id; });
    if (it == branches_.end()) return 0;
    it->last_use = ++clock_;
    std::int32_t pos = 0;
    if (target_position <= 0 || target_position == it->position) {
        pos = it->position;
        rt.restore_full_from(it->data.data(), pos, it->history);
        rt.set_rope_delta(it->rope_delta);
    } else if (it->checkpoint.has_value() && target_position == it->checkpoint->position) {
        pos = it->checkpoint->position;
        rt.restore_full_from_at(it->data.data(), it->position, it->checkpoint->fixed_state.data(),
                                pos, it->checkpoint->history);
        rt.set_rope_delta(it->checkpoint->rope_delta);
    } else {
        return 0;
    }
    if (out_vision != nullptr) *out_vision = filter_vision_spans(it->vision, pos);
    SessionStore& dst = live != nullptr ? *live : *this;
    dst.clear();
    dst.take(rt);
    return pos;
}

bool SessionStore::take(model::ModelRuntime& rt) {
    sync_async();
    if (slots_ == 0) return false;
    const std::int32_t position = rt.position();
    if (position <= 0) return false;
    Entry* target = nullptr;
    for (Entry& e : entries_) {
        if (e.position == position) target = &e;
    }
    if (target == nullptr) {
        if (entries_.size() < slots_) {
            std::unique_ptr<PinnedHostBuffer> buffer;
            if (!free_.empty()) {
                buffer = std::move(free_.back());
                free_.pop_back();
            } else {
                try {
                    buffer = std::make_unique<PinnedHostBuffer>(rt.snapshot_bytes());
                } catch (const std::exception& error) {
                    spdlog::warn("session snapshot buffer allocation failed: {}", error.what());
                    return false;
                }
            }
            entries_.push_back(Entry{.buffer = std::move(buffer)});
            target = &entries_.back();
        } else {
            target = &*std::min_element(entries_.begin(), entries_.end(),
                                        [](const Entry& a, const Entry& b) {
                                            return a.last_use < b.last_use;
                                        });
        }
    }
    rt.snapshot_to(target->buffer->data());
    target->position   = position;
    target->rope_delta = rt.rope_delta();
    target->history    = rt.ngram_history();
    target->last_use   = ++clock_;
    return true;
}

bool SessionStore::take_async(model::ModelRuntime& rt) {
    sync_async();
    if (slots_ == 0) return false;
    const std::int32_t position = rt.position();
    if (position <= 0) return false;
    // Create the event pair before mutating entries_: a failed creation falls back to take()
    // without stranding an entry, and never leaves only one event set.
    if (async_ready_ == nullptr) {
        cudaEvent_t ready = nullptr;
        cudaEvent_t done  = nullptr;
        if (cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&done, cudaEventDisableTiming) != cudaSuccess) {
            if (ready != nullptr) cudaEventDestroy(ready);
            if (done != nullptr) cudaEventDestroy(done);
            return take(rt);
        }
        async_ready_ = ready;
        async_done_  = done;
    }
    Entry* target = nullptr;
    for (Entry& e : entries_) {
        if (e.position == position) target = &e;
    }
    if (target == nullptr) {
        if (entries_.size() < slots_) {
            std::unique_ptr<PinnedHostBuffer> buffer;
            if (!free_.empty()) {
                buffer = std::move(free_.back());
                free_.pop_back();
            } else {
                try {
                    buffer = std::make_unique<PinnedHostBuffer>(rt.snapshot_bytes());
                } catch (const std::exception& error) {
                    spdlog::warn("session snapshot buffer allocation failed: {}", error.what());
                    return false;
                }
            }
            entries_.push_back(Entry{.buffer = std::move(buffer)});
            target = &entries_.back();
        } else {
            target = &*std::min_element(entries_.begin(), entries_.end(),
                                        [](const Entry& a, const Entry& b) {
                                            return a.last_use < b.last_use;
                                        });
        }
    }
    rt.snapshot_to_async(target->buffer->data(), async_ready_, async_done_);
    target->position   = position;
    target->rope_delta = rt.rope_delta();
    target->history    = rt.ngram_history();
    target->last_use   = ++clock_;
    pending_async_     = true;
    return true;
}

bool SessionStore::take_staged_async(model::ModelRuntime& rt) {
    sync_async();
    if (slots_ == 0) return false;
    const std::int32_t position = rt.position();
    if (position <= 0) return false;
    // Create the event pair before mutating entries_: a failed creation falls back to take()
    // without stranding an entry, and never leaves only one event set.
    if (async_ready_ == nullptr) {
        cudaEvent_t ready = nullptr;
        cudaEvent_t done  = nullptr;
        if (cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&done, cudaEventDisableTiming) != cudaSuccess) {
            if (ready != nullptr) cudaEventDestroy(ready);
            if (done != nullptr) cudaEventDestroy(done);
            return take(rt);
        }
        async_ready_ = ready;
        async_done_  = done;
    }
    Entry* target = nullptr;
    for (Entry& e : entries_) {
        if (e.position == position) target = &e;
    }
    if (target == nullptr) {
        if (entries_.size() < slots_) {
            std::unique_ptr<PinnedHostBuffer> buffer;
            if (!free_.empty()) {
                buffer = std::move(free_.back());
                free_.pop_back();
            } else {
                try {
                    buffer = std::make_unique<PinnedHostBuffer>(rt.snapshot_bytes());
                } catch (const std::exception& error) {
                    spdlog::warn("session snapshot buffer allocation failed: {}", error.what());
                    return false;
                }
            }
            entries_.push_back(Entry{.buffer = std::move(buffer)});
            target = &entries_.back();
        } else {
            target = &*std::min_element(entries_.begin(), entries_.end(),
                                        [](const Entry& a, const Entry& b) {
                                            return a.last_use < b.last_use;
                                        });
        }
    }
    if (rt.snapshot_to_staged_async(target->buffer->data(), async_ready_, async_done_)) {
        target->position   = position;
        target->rope_delta = rt.rope_delta();
        target->history    = rt.ngram_history();
        target->last_use   = ++clock_;
        pending_async_     = true;
        return true;
    }
    rt.snapshot_to(target->buffer->data());
    target->position   = position;
    target->rope_delta = rt.rope_delta();
    target->history    = rt.ngram_history();
    target->last_use   = ++clock_;
    return true;
}

void SessionStore::drop_above(std::int32_t position) {
    sync_async();
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->position > position) {
            free_.push_back(std::move(it->buffer));
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
}

std::optional<std::int32_t> SessionStore::newest_position() const noexcept {
    std::optional<std::int32_t> best;
    for (const Entry& e : entries_) {
        if (!best || e.position > *best) best = e.position;
    }
    return best;
}

std::size_t SessionStore::pinned_bytes() const noexcept {
    std::size_t bytes = 0;
    for (const Entry& e : entries_) bytes += e.buffer->size();
    for (const auto& b : free_) bytes += b->size();
    return bytes;
}

void SessionStore::enable_disk_cache(const DiskCacheConfig& cfg) {
    disk_entries_.clear();
    disk_bytes_   = 0;
    disk_enabled_ = false;
    disk_cfg_     = cfg;
    if (cfg.dir.empty() || cfg.max_bytes == 0) return;

    std::error_code ec;
    std::filesystem::create_directories(cfg.dir, ec);
    if (ec) {
        spdlog::warn("disk KV cache disabled: cannot create {}: {}", cfg.dir.string(), ec.message());
        return;
    }
    DiskCacheLock dir_lock(cfg.dir);

    const std::uint32_t expect_flags = make_disk_flags(cfg);
    struct Loaded {
        DiskEntry entry;
        std::filesystem::file_time_type mtime;
    };
    std::vector<Loaded> loaded;
    std::error_code iter_ec;
    for (std::filesystem::directory_iterator it(cfg.dir, iter_ec), end; !iter_ec && it != end;
         it.increment(iter_ec)) {
        const std::filesystem::directory_entry& dirent = *it;
        std::error_code ec;
        if (!dirent.is_regular_file(ec) || ec) continue;
        const std::filesystem::path p = dirent.path();
        const std::string fname       = p.filename().string();
        if (fname.find(".qwkv.tmp") != std::string::npos) {
            // A concurrent process sharing the directory may be writing a fresh snapshot:
            // drop legacy names, our own leftovers, dead owners, or hour-old temps only.
            const long owner = tmp_owner_pid(fname);
            bool remove_tmp  = owner < 0 || owner == current_process_pid() ||
                              !process_is_alive(owner);
            if (!remove_tmp) {
                std::error_code tec;
                const auto mtime = dirent.last_write_time(tec);
                if (!tec) {
                    constexpr auto kStaleTmpAge = std::chrono::hours(1);
                    remove_tmp =
                        std::filesystem::file_time_type::clock::now() - mtime > kStaleTmpAge;
                }
            }
            if (remove_tmp) {
                std::error_code tec;
                std::filesystem::remove(p, tec);
            }
            continue;
        }
        if (p.extension() != ".qwkv") continue;

        const std::uint64_t fsize = dirent.file_size(ec);
        if (ec || fsize < sizeof(DiskHeader)) continue;

        std::ifstream ifs(p, std::ios::binary);
        DiskHeader hdr{};
        if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) continue;
        if (std::memcmp(hdr.magic, kDiskMagic, sizeof(kDiskMagic)) != 0) continue;
        if (hdr.version != kDiskVersion) {
            // v2 snapshots cannot be used by v3 and would otherwise sit outside the disk cap
            // indefinitely after an upgrade. Reclaim recognizable older versions on scan.
            if (hdr.version < kDiskVersion) {
                ifs.close();
                std::error_code rm_ec;
                std::filesystem::remove(p, rm_ec);
                if (rm_ec && rm_ec != std::errc::no_such_file_or_directory) {
                    spdlog::warn("disk KV cache failed to remove obsolete {}: {}", fname,
                                 rm_ec.message());
                }
            }
            continue;
        }
        if (hdr.fingerprint != cfg.fingerprint || hdr.flags != expect_flags ||
            hdr.kv_format != cfg.kv_format || hdr.loop_passes != cfg.loop_passes) {
            continue;
        }
        if (hdr.position <= 0 || (cfg.max_context > 0 && hdr.position > cfg.max_context) ||
            hdr.token_count != static_cast<std::uint32_t>(hdr.position) + 1u ||
            hdr.snapshot_bytes == 0) {
            continue;
        }
        if (hdr.vision_count > hdr.token_count) continue;
        const std::uint64_t token_bytes =
            static_cast<std::uint64_t>(hdr.token_count) * sizeof(std::int32_t);
        const std::uint64_t vision_bytes =
            static_cast<std::uint64_t>(hdr.vision_count) * sizeof(VisionSpan);
        // Subtract sequentially so an untrusted snapshot_bytes cannot wrap the size check.
        std::uint64_t remaining = fsize - sizeof(DiskHeader);
        if (token_bytes > remaining || vision_bytes > remaining - token_bytes) {
            spdlog::warn("disk KV cache ignoring truncated file {}", fname);
            continue;
        }
        remaining -= token_bytes + vision_bytes;
        if (hdr.snapshot_bytes == 0 || hdr.snapshot_bytes != remaining) {
            spdlog::warn("disk KV cache ignoring truncated file {}", fname);
            continue;
        }

        std::vector<std::int32_t> tokens(hdr.token_count);
        if (!ifs.read(reinterpret_cast<char*>(tokens.data()),
                      static_cast<std::streamsize>(token_bytes))) {
            continue;
        }
        std::vector<VisionSpan> vision(hdr.vision_count);
        if (vision_bytes > 0 && !ifs.read(reinterpret_cast<char*>(vision.data()),
                                          static_cast<std::streamsize>(vision_bytes))) {
            continue;
        }
        bool spans_ok = true;
        for (const VisionSpan& span : vision) {
            if (span.offset < 0 || span.count <= 0 ||
                static_cast<std::uint64_t>(span.offset) + static_cast<std::uint64_t>(span.count) >
                    hdr.token_count) {
                spans_ok = false;
                break;
            }
        }
        if (!spans_ok || fnv1a_prefix(tokens, vision) != hdr.prefix_hash ||
            compute_header_crc(hdr, tokens, vision) != hdr.header_crc) {
            spdlog::warn("disk KV cache ignoring corrupted header {}", fname);
            continue;
        }

        DiskEntry de;
        de.id             = next_disk_id_++;
        de.path           = p;
        de.position       = hdr.position;
        de.rope_delta     = hdr.rope_delta;
        de.history        = io::NgramHistory{hdr.hist_prev1, hdr.hist_prev2};
        de.prefix_hash    = hdr.prefix_hash;
        de.snapshot_bytes = hdr.snapshot_bytes;
        de.file_bytes     = fsize;
        de.tokens         = std::move(tokens);
        de.vision         = std::move(vision);
        const auto mtime  = dirent.last_write_time(ec);
        if (ec) continue;
        loaded.push_back(Loaded{std::move(de), mtime});
    }
    if (iter_ec) {
        spdlog::warn("disk KV cache disabled: directory scan of {} stopped: {}", cfg.dir.string(),
                     iter_ec.message());
        return;
    }

    // Order oldest-first so LRU clocks mirror on-disk recency.
    std::sort(loaded.begin(), loaded.end(),
              [](const Loaded& a, const Loaded& b) { return a.mtime < b.mtime; });
    for (auto& item : loaded) {
        item.entry.last_use = ++clock_;
        disk_bytes_ += item.entry.file_bytes;
        disk_entries_.push_back(std::move(item.entry));
    }

    // Enforce max_bytes cap if user lowered --kv-cache-max-gb across restarts.
    if (disk_bytes_ > disk_cfg_.max_bytes) {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> lru;  // last_use, id
        lru.reserve(disk_entries_.size());
        for (const DiskEntry& e : disk_entries_) lru.emplace_back(e.last_use, e.id);
        std::sort(lru.begin(), lru.end());
        for (const auto& item : lru) {
            if (disk_bytes_ <= disk_cfg_.max_bytes) break;
            const std::uint64_t id = item.second;
            auto it = std::find_if(disk_entries_.begin(), disk_entries_.end(),
                                   [id](const DiskEntry& e) { return e.id == id; });
            if (it == disk_entries_.end()) continue;
            std::error_code rm_ec;
            std::filesystem::remove(it->path, rm_ec);
            if (rm_ec) {
                spdlog::warn("disk KV cache failed to remove {}: {}",
                             it->path.filename().string(), rm_ec.message());
                continue;
            }
            disk_bytes_ -= it->file_bytes;
            disk_entries_.erase(it);
        }
    }

    enforce_disk_directory_cap_locked({});
    disk_enabled_ = true;
    spdlog::info("disk KV prefix cache: {} entries ({:.1f} MiB / {:.1f} GiB cap) in {}",
                 disk_entries_.size(), double(disk_bytes_) / double(1ULL << 20),
                 double(disk_cfg_.max_bytes) / double(1ULL << 30), cfg.dir.string());
}

void SessionStore::enforce_disk_directory_cap_locked(const std::filesystem::path& keep_path) {
    struct FileInfo {
        std::filesystem::path path;
        std::uint64_t bytes = 0;
        std::filesystem::file_time_type mtime{};
    };
    char fp_prefix_buf[32];
    std::snprintf(fp_prefix_buf, sizeof(fp_prefix_buf), "%016llx_",
                  static_cast<unsigned long long>(disk_cfg_.fingerprint));
    const std::string fp_prefix(fp_prefix_buf);
    std::vector<FileInfo> files;
    std::uint64_t total = 0;
    std::error_code iter_ec;
    for (std::filesystem::directory_iterator it(disk_cfg_.dir, iter_ec), end; !iter_ec && it != end;
         it.increment(iter_ec)) {
        const std::filesystem::directory_entry& dirent = *it;
        std::error_code ec;
        if (!dirent.is_regular_file(ec) || ec) continue;
        if (dirent.path().extension() != ".qwkv") continue;
        const std::string fname = dirent.path().filename().string();
        if (fname.rfind(fp_prefix, 0) != 0) continue;
        const std::uint64_t bytes = dirent.file_size(ec);
        if (ec) continue;
        const auto mtime = dirent.last_write_time(ec);
        if (ec) continue;
        files.push_back(FileInfo{dirent.path(), bytes, mtime});
        total += bytes;
    }
    if (iter_ec || total <= disk_cfg_.max_bytes) return;
    std::sort(files.begin(), files.end(), [](const FileInfo& a, const FileInfo& b) {
        if (a.mtime != b.mtime) return a.mtime < b.mtime;
        return a.path < b.path;
    });
    for (const FileInfo& f : files) {
        if (total <= disk_cfg_.max_bytes) return;
        if (f.path == keep_path) continue;
        std::error_code rm_ec;
        std::filesystem::remove(f.path, rm_ec);
        if (rm_ec && rm_ec != std::errc::no_such_file_or_directory) {
            spdlog::warn("disk KV cache failed to evict {}: {}", f.path.filename().string(),
                         rm_ec.message());
            continue;
        }
        total -= f.bytes;
        const auto it = std::find_if(disk_entries_.begin(), disk_entries_.end(),
                                     [&](const DiskEntry& e) { return e.path == f.path; });
        if (it != disk_entries_.end()) {
            disk_bytes_ -= it->file_bytes;
            disk_entries_.erase(it);
        }
    }
}

std::optional<SessionStore::BranchMatch>
SessionStore::find_best_disk(std::span<const std::int32_t> prompt,
                             std::span<const VisionSpan> prompt_vision) const {
    if (!disk_enabled_ || disk_entries_.empty() || prompt.size() <= 1) return std::nullopt;
    std::optional<BranchMatch> best;
    for (const DiskEntry& e : disk_entries_) {
        const std::size_t lcp =
            common_prefix_with_vision(e.tokens, prompt, e.vision, prompt_vision);
        const std::size_t limit = reuse_limit(lcp, prompt.size(), mtp_layer_);
        if (e.position <= 0 || static_cast<std::size_t>(e.position) > limit) continue;
        if (!best || e.position > best->position) {
            best = BranchMatch{e.id, e.position};
        }
    }
    return best;
}

bool SessionStore::has_disk_prefix(std::span<const std::int32_t> tokens, std::int32_t position,
                                   std::span<const VisionSpan> vision) const {
    if (!disk_enabled_ || position <= 0 ||
        static_cast<std::size_t>(position) >= tokens.size()) {
        return false;
    }
    const auto prefix                           = tokens.subspan(0, static_cast<std::size_t>(position) + 1);
    const std::vector<VisionSpan> prefix_vision = filter_vision_spans(vision, position);
    const std::uint64_t ph                      = fnv1a_prefix(prefix, prefix_vision);
    for (const DiskEntry& e : disk_entries_) {
        if (e.position == position && e.prefix_hash == ph &&
            e.tokens.size() == prefix.size() && e.vision == prefix_vision &&
            std::equal(prefix.begin(), prefix.end(), e.tokens.begin())) {
            return true;
        }
    }
    return false;
}

bool SessionStore::save_disk_raw(std::int32_t position, const io::NgramHistory& history,
                                 std::span<const std::int32_t> tokens,
                                 std::span<const std::uint8_t> payload, std::int32_t rope_delta,
                                 std::span<const VisionSpan> vision) {
    if (!disk_enabled_ || position <= 0 || payload.empty() ||
        static_cast<std::size_t>(position) >= tokens.size()) {
        return false;
    }
    const auto prefix                           = tokens.subspan(0, static_cast<std::size_t>(position) + 1);
    const std::vector<VisionSpan> prefix_vision = filter_vision_spans(vision, position);
    const std::uint64_t ph                      = fnv1a_prefix(prefix, prefix_vision);

    // Deduplicate identical (position, prefix, vision): refresh LRU clock and return.
    for (DiskEntry& e : disk_entries_) {
        if (e.position == position && e.prefix_hash == ph &&
            e.tokens.size() == prefix.size() && e.vision == prefix_vision &&
            std::equal(prefix.begin(), prefix.end(), e.tokens.begin())) {
            e.last_use = ++clock_;
            return true;
        }
    }

    const std::uint64_t token_bytes =
        static_cast<std::uint64_t>(prefix.size()) * sizeof(std::int32_t);
    const std::uint64_t vision_bytes =
        static_cast<std::uint64_t>(prefix_vision.size()) * sizeof(VisionSpan);
    const std::uint64_t total_bytes =
        sizeof(DiskHeader) + token_bytes + vision_bytes + payload.size();
    if (total_bytes > disk_cfg_.max_bytes) return false;
    DiskCacheLock dir_lock(disk_cfg_.dir);

    DiskHeader hdr{};
    std::memcpy(hdr.magic, kDiskMagic, sizeof(kDiskMagic));
    hdr.version        = kDiskVersion;
    hdr.flags          = make_disk_flags(disk_cfg_);
    hdr.fingerprint    = disk_cfg_.fingerprint;
    hdr.prefix_hash    = ph;
    hdr.snapshot_bytes = payload.size();
    hdr.position       = position;
    hdr.token_count    = static_cast<std::uint32_t>(prefix.size());
    hdr.loop_passes    = disk_cfg_.loop_passes;
    hdr.kv_format      = disk_cfg_.kv_format;
    hdr.hist_prev1     = history.prev1;
    hdr.hist_prev2     = history.prev2;
    hdr.rope_delta     = rope_delta;
    hdr.vision_count   = static_cast<std::uint32_t>(prefix_vision.size());
    hdr.payload_hash   = fnv1a_payload(payload);
    hdr.header_crc     = compute_header_crc(hdr, prefix, prefix_vision);
    if (find_existing_disk_duplicate(disk_cfg_, position, prefix, prefix_vision, ph,
                                     hdr.payload_hash, payload.size())) {
        return true;
    }

    // A unique nonce in the name keeps a (fingerprint, prefix_hash, position) collision from
    // overwriting another entry's live file.
    const auto path_taken = [&](const std::filesystem::path& p) {
        for (const DiskEntry& e : disk_entries_) {
            if (e.path == p) return true;
        }
        std::error_code exists_ec;
        return std::filesystem::exists(p, exists_ec);
    };
    std::uint64_t entry_nonce = next_write_nonce();
    std::filesystem::path final_path;
    bool free_path = false;
    for (int attempt = 0; attempt < 8 && !free_path; ++attempt) {
        final_path = disk_cfg_.dir /
                     disk_filename(disk_cfg_.fingerprint, ph, position, entry_nonce);
        free_path = !path_taken(final_path);
        if (!free_path) entry_nonce = next_write_nonce();
    }
    if (!free_path) {
        spdlog::warn("disk KV cache could not allocate a unique file name at position {}",
                     position);
        return false;
    }
    const std::filesystem::path tmp_path =
        disk_cfg_.dir / (final_path.filename().string() + tmp_suffix(entry_nonce));

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            spdlog::warn("disk KV cache failed to open {}", tmp_path.string());
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(prefix.data()),
                  static_cast<std::streamsize>(token_bytes));
        if (vision_bytes > 0) {
            ofs.write(reinterpret_cast<const char*>(prefix_vision.data()),
                      static_cast<std::streamsize>(vision_bytes));
        }
        ofs.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            spdlog::warn("disk KV cache write failed for {}", final_path.filename().string());
            return false;
        }
    }
    {
        std::error_code rename_ec;
        std::filesystem::rename(tmp_path, final_path, rename_ec);
        if (rename_ec) {
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            spdlog::warn("disk KV cache rename failed for {}: {}",
                         final_path.filename().string(), rename_ec.message());
            return false;
        }
    }

    DiskEntry de;
    de.id             = next_disk_id_++;
    const std::uint64_t new_id = de.id;
    de.path           = final_path;
    de.position       = position;
    de.rope_delta     = rope_delta;
    de.history        = history;
    de.prefix_hash    = ph;
    de.snapshot_bytes = payload.size();
    de.file_bytes     = total_bytes;
    de.last_use       = ++clock_;
    de.tokens.assign(prefix.begin(), prefix.end());
    de.vision         = prefix_vision;
    disk_bytes_ += de.file_bytes;
    disk_entries_.push_back(std::move(de));

    // Enforce max_bytes after the new snapshot is committed: only entries whose file removal
    // succeeded give back their accounted bytes.
    if (disk_bytes_ > disk_cfg_.max_bytes) {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> lru;  // last_use, id
        lru.reserve(disk_entries_.size());
        for (const DiskEntry& e : disk_entries_) {
            if (e.id != new_id) lru.emplace_back(e.last_use, e.id);
        }
        std::sort(lru.begin(), lru.end());
        for (const auto& item : lru) {
            if (disk_bytes_ <= disk_cfg_.max_bytes) break;
            const std::uint64_t id = item.second;
            auto it = std::find_if(disk_entries_.begin(), disk_entries_.end(),
                                   [id](const DiskEntry& e) { return e.id == id; });
            if (it == disk_entries_.end()) continue;
            std::error_code rm_ec;
            std::filesystem::remove(it->path, rm_ec);
            if (rm_ec) {
                spdlog::warn("disk KV cache failed to evict {}: {}",
                             it->path.filename().string(), rm_ec.message());
                continue;
            }
            disk_bytes_ -= it->file_bytes;
            disk_entries_.erase(it);
        }
    }
    enforce_disk_directory_cap_locked(final_path);
    spdlog::info("saved disk KV snapshot at {} tokens ({:.1f} MiB, {} cached)", position,
                 double(total_bytes) / double(1ULL << 20), disk_entries_.size());
    return true;
}

bool SessionStore::load_disk_raw(std::uint64_t disk_id, std::int32_t& out_position,
                                 io::NgramHistory& out_history,
                                 std::vector<std::uint8_t>& out_payload,
                                 std::int32_t* out_rope_delta,
                                 std::vector<VisionSpan>* out_vision) {
    if (!disk_enabled_) return false;
    auto it = std::find_if(disk_entries_.begin(), disk_entries_.end(),
                           [disk_id](const DiskEntry& e) { return e.id == disk_id; });
    if (it == disk_entries_.end()) return false;

    std::ifstream ifs(it->path, std::ios::binary);
    const auto discard = [&](bool remove_file) {
        if (remove_file) {
            // Windows keeps the file busy while a stream handle is open.
            if (ifs.is_open()) ifs.close();
            std::error_code rm_ec;
            std::filesystem::remove(it->path, rm_ec);
            if (rm_ec && rm_ec != std::errc::no_such_file_or_directory) {
                spdlog::warn("disk KV cache failed to remove corrupt {}: {}",
                             it->path.filename().string(), rm_ec.message());
            }
        }
        disk_bytes_ -= it->file_bytes;
        disk_entries_.erase(it);
        return false;
    };

    if (!ifs) return discard(false);
    DiskHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) ||
        std::memcmp(hdr.magic, kDiskMagic, sizeof(kDiskMagic)) != 0 ||
        hdr.version != kDiskVersion || hdr.fingerprint != disk_cfg_.fingerprint ||
        hdr.flags != make_disk_flags(disk_cfg_) || hdr.kv_format != disk_cfg_.kv_format ||
        hdr.loop_passes != disk_cfg_.loop_passes || hdr.position != it->position ||
        hdr.prefix_hash != it->prefix_hash || hdr.snapshot_bytes != it->snapshot_bytes ||
        hdr.token_count != it->tokens.size() || hdr.vision_count != it->vision.size() ||
        compute_header_crc(hdr, it->tokens, it->vision) != hdr.header_crc) {
        return discard(true);
    }
    const std::uint64_t token_bytes =
        static_cast<std::uint64_t>(hdr.token_count) * sizeof(std::int32_t);
    const std::uint64_t vision_bytes =
        static_cast<std::uint64_t>(hdr.vision_count) * sizeof(VisionSpan);
    ifs.seekg(static_cast<std::streamoff>(token_bytes + vision_bytes), std::ios::cur);
    if (!ifs) return discard(true);
    out_payload.resize(it->snapshot_bytes);
    if (!ifs.read(reinterpret_cast<char*>(out_payload.data()),
                  static_cast<std::streamsize>(it->snapshot_bytes)) ||
        fnv1a_payload(out_payload) != hdr.payload_hash) {
        out_payload.clear();
        return discard(true);
    }
    it->last_use = ++clock_;
    out_position = it->position;
    out_history  = it->history;
    if (out_rope_delta != nullptr) *out_rope_delta = it->rope_delta;
    if (out_vision != nullptr) *out_vision = it->vision;
    return true;
}

bool SessionStore::save_disk_branch(const model::ModelRuntime& rt,
                                    std::span<const std::int32_t> seq,
                                    std::span<const VisionSpan> seq_vision) {
    sync_async();
    if (!disk_enabled_) return false;
    const std::int32_t pos = rt.position();
    if (pos < kMinBranchPosition || static_cast<std::size_t>(pos) >= seq.size()) return false;
    if (has_disk_prefix(seq, pos, seq_vision)) return true;
    const std::size_t need = rt.full_snapshot_bytes(pos);
    if (need == 0 || need + sizeof(DiskHeader) > disk_cfg_.max_bytes) return false;
    try {
        std::vector<std::uint8_t> payload(need);
        rt.snapshot_full_to(payload.data(), pos);
        return save_disk_raw(pos, rt.ngram_history(), seq, payload, rt.rope_delta(), seq_vision);
    } catch (const std::exception& error) {
        spdlog::warn("disk KV cache snapshot failed: {}", error.what());
        return false;
    }
}

std::int32_t SessionStore::restore_disk(model::ModelRuntime& rt, std::uint64_t disk_id,
                                        std::vector<VisionSpan>* out_vision, SessionStore* live) {
    sync_async();
    std::int32_t pos        = 0;
    std::int32_t rope_delta = 0;
    io::NgramHistory hist{};
    std::vector<std::uint8_t> payload;
    if (!load_disk_raw(disk_id, pos, hist, payload, &rope_delta, out_vision)) return 0;
    if (payload.size() != rt.full_snapshot_bytes(pos)) {
        spdlog::warn("disk KV cache size mismatch at pos {} (got {}, expected {})", pos,
                     payload.size(), rt.full_snapshot_bytes(pos));
        return 0;
    }
    rt.restore_full_from(payload.data(), pos, hist);
    rt.set_rope_delta(rope_delta);
    SessionStore& dst = live != nullptr ? *live : *this;
    dst.clear();
    dst.take(rt);
    spdlog::info("restored disk KV snapshot at {} tokens ({:.1f} MiB)", pos,
                 double(payload.size()) / double(1ULL << 20));
    return pos;
}

} // namespace qwengine::engine

// qwengine::Engine: public API over ModelRuntime + StepRunner + KvBlockPool + text::Frontend.
//
// Threading: one engine thread owns the runtime and runs continuous batching over up to
// `options.max_batch` (1..8) active sequence slots sharing a paged QSA KV + Radix prefix cache
// pool. submit() enqueues into a FIFO (max_pending_requests waiting); GenerationHandle::wait()
// pumps per-request events (start, progress, timing, deltas) to the caller's OutputSink on the
// caller thread. Single-request execution (B = 1) uses the dedicated CUDA-graphed fast path with
// zero overhead; concurrent requests (B = 2..8) decode together in uniform-stride CUDA graphs.
#include "qwengine/engine.h"

#include "core/model_dims.h"
#include "engine/kv_pool.h"
#include "engine/session.h"
#include "engine/speculation.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/prompt_lookup.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <filesystem>
#include <future>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace qwengine {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

std::uint64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

constexpr int kMaxLookupDrafts                 = engine::SpeculationController::kMaxLookupDrafts;
constexpr int kMaxPositionStats                = kMaxLookupDrafts;
constexpr int kDecodeBurstBetweenPrefillChunks = 8;
constexpr std::int32_t kPrefillCkptInterval    = 16384;
constexpr std::int32_t kThinkOpenTokenId       = 248068;  // Qwen4 <think>

struct Event {
    enum class Kind : std::uint8_t { Start, Progress, Timing, Delta } kind = Kind::Delta;
    GenerationStart start;
    PromptProgress progress;
    GenerationTimingObservation timing;
    OutputDelta delta;
};

engine::SpeculationMode to_mode(SpeculativeBackend backend) {
    switch (backend) {
    case SpeculativeBackend::None:
        return engine::SpeculationMode::None;
    case SpeculativeBackend::Mtp:
        return engine::SpeculationMode::Mtp;
    case SpeculativeBackend::DFlash:
        return engine::SpeculationMode::DFlash;
    case SpeculativeBackend::Lookup:
        return engine::SpeculationMode::Lookup;
    case SpeculativeBackend::Auto:
        return engine::SpeculationMode::Auto;
    }
    return engine::SpeculationMode::Auto;
}

std::filesystem::path resolve_tokenizer_dir(const std::filesystem::path& model_dir) {
    if (std::filesystem::exists(model_dir / "tokenizer-compat" / "tokenizer.json")) {
        return model_dir / "tokenizer-compat";
    }
    if (std::filesystem::exists(model_dir / "tokenizer" / "tokenizer.json")) {
        return model_dir / "tokenizer";
    }
    return model_dir;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Request state shared by the engine thread and the handle.

struct RequestState {
    text::PreparedText prompt;
    PromptSummary summary;
    PromptPreparationStats preparation;
    RequestOptions options;
    ResolvedSamplingParameters sampling;
    OutputConsumerMode mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point submitted;
    Clock::time_point deadline = Clock::time_point::max();
    std::atomic<bool> cancelled{false};

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Event> events;
    bool done = false;
    GenerationResult result;
    std::exception_ptr error;

    [[nodiscard]] bool streaming() const noexcept { return mode == OutputConsumerMode::Streaming; }

    void push(Event event) {
        {
            std::lock_guard lock(mu);
            events.push_back(std::move(event));
        }
        cv.notify_all();
    }

    void finish(GenerationResult value) {
        {
            std::lock_guard lock(mu);
            result = std::move(value);
            done   = true;
        }
        cv.notify_all();
    }

    void fail(std::exception_ptr exception) {
        {
            std::lock_guard lock(mu);
            error = std::move(exception);
            done  = true;
        }
        cv.notify_all();
    }
};

// ---------------------------------------------------------------------------------------------
// PreparedPrompt

class PreparedPrompt::Impl {
public:
    text::PreparedText text;
    PromptSummary summary;
};

PreparedPrompt::PreparedPrompt() noexcept = default;
PreparedPrompt::~PreparedPrompt()         = default;
PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty{};
    return impl_ ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty{};
    return impl_ ? impl_->text.stats : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

// ---------------------------------------------------------------------------------------------
// Engine::Impl

class Engine::Impl {
public:
    explicit Impl(EngineOptions engine_options);
    ~Impl();

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    void enqueue(const std::shared_ptr<RequestState>& request);

    EngineOptions options;
    text::Frontend frontend;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<RequestState>> queue;
    bool stopping  = false;
    bool active    = false;
    bool available = false;
    std::vector<std::shared_ptr<RequestState>> active_requests;
    RuntimeStats stats;
    LoadSummary load;
    MemorySummary memory;
    std::mt19937_64 seed_rng{std::random_device{}()};

private:
    struct ActiveSlot {
        enum class Phase : std::uint8_t { Prefilling, Decoding };

        std::int32_t slot = -1;
        std::shared_ptr<RequestState> rq;
        Phase phase = Phase::Prefilling;
        Clock::time_point t_begin{};
        Clock::time_point t_prefill{};
        Clock::time_point t_first{};
        Clock::time_point t_decode{};
        GenerationResult result;
        std::int32_t prompt_len     = 0;
        std::uint32_t effective     = 0;
        FinishReason limit_reason   = FinishReason::OutputLimit;
        std::unique_ptr<text::OutputSession> session;
        text::OutputDecision decision;
        std::vector<TokenId> generated;
        std::vector<std::int32_t> seq;
        std::vector<std::int32_t> pages;
        std::int32_t reused       = 0;
        std::int32_t prefill_done = 0;

        TokenId anchor = 0;
        std::array<std::int32_t, model::kStepMaxTokens> mtp_drafts{};
        int mtp_available = 0;
        text::PromptLookup lookup;
        int timed_width      = 0;
        double timed_seconds = 0.0;
    };

    void run(std::promise<void>* ready);
    void start_runtime();
    void publish_stats();
    void sync_active_list();

    [[nodiscard]] int count_active_slots() const noexcept;
    [[nodiscard]] ActiveSlot* find_prefilling_slot() noexcept;
    [[nodiscard]] int find_free_slot() const noexcept;

    bool try_admit_one();
    void step_prefill(ActiveSlot& as);
    void step_decode_active();
    void finish_slot(ActiveSlot& as, FinishReason override_reason = FinishReason::None,
                     bool record_ckpt = true);
    void fail_slot(ActiveSlot& as, std::exception_ptr ex);
    void release_slot(int32_t slot);

    bool ensure_pages(ActiveSlot& as, std::int32_t target_tokens);
    void record_slot_checkpoint(ActiveSlot& as, std::int32_t pos);
    void push_progress(ActiveSlot& as, std::int32_t position);
    void publish_output(ActiveSlot& as, text::PublishedOutput output);
    void push_timing(ActiveSlot& as);
    text::OutputDecision feed_tokens(ActiveSlot& as, std::span<const TokenId> tokens);
    void record_timed(ActiveSlot& as);

    std::thread worker_;

    // Engine-thread state.
    std::unique_ptr<model::ModelRuntime> rt_;
    std::unique_ptr<model::StepRunner> runner_;
    std::unique_ptr<engine::SpeculationController> controller_;
    std::unique_ptr<engine::KvBlockPool> kv_pool_;
    std::vector<std::unique_ptr<ActiveSlot>> slots_;
    RuntimeStats local_;
};

Engine::Impl::Impl(EngineOptions engine_options)
    : options(std::move(engine_options)),
      frontend([&] {
          if (options.model_dir.empty()) {
              throw std::invalid_argument("EngineOptions.model_dir is empty");
          }
          if (options.max_context == 0) throw std::invalid_argument("max_context must be positive");
          if (options.max_context >
              std::uint32_t(std::numeric_limits<std::int32_t>::max() -
                            (kernels::kQsaKvPageTokens - 1))) {
              throw std::invalid_argument("max_context exceeds the page-aligned position range");
          }
          try {
              return text::Frontend::load(
                  resolve_tokenizer_dir(options.model_dir),
                  text::FrontendOptions{options.chat_template_path, options.max_context});
          } catch (const std::exception& error) {
              throw StartupError(std::string("cannot load the model tokenizer: ") + error.what());
          }
      }()) {
    std::promise<void> ready;
    auto started = ready.get_future();
    worker_      = std::thread([this, &ready] { run(&ready); });
    try {
        started.get();
    } catch (...) {
        worker_.join();
        throw;
    }
}

Engine::Impl::~Impl() {
    {
        std::lock_guard lock(mu);
        stopping = true;
        for (auto& rq : active_requests) {
            if (rq) rq->cancelled.store(true);
        }
    }
    cv.notify_all();
    if (worker_.joinable()) worker_.join();
}

void Engine::Impl::enqueue(const std::shared_ptr<RequestState>& request) {
    {
        std::lock_guard lock(mu);
        if (!available || stopping) {
            throw RequestError(RequestErrorKind::Unavailable, "engine is not available");
        }
        if (queue.size() >= options.max_pending_requests) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        queue.push_back(request);
    }
    cv.notify_all();
}

void Engine::Impl::start_runtime() {
    const auto t0 = Clock::now();
    if (cudaSetDevice(options.device) != cudaSuccess) {
        throw StartupError("cannot select CUDA device " + std::to_string(options.device));
    }
    std::size_t free_before = 0, total = 0;
    cudaMemGetInfo(&free_before, &total);

    std::filesystem::path dflash_dir = options.dflash_dir;
    if (dflash_dir.empty() && options.speculative.backend == SpeculativeBackend::DFlash) {
        if (std::filesystem::exists(options.model_dir / "dflash2" / "config.json")) {
            dflash_dir = options.model_dir / "dflash2";
        } else {
            throw StartupError("--spec dflash requires --dflash-dir PATH");
        }
    }
    const bool dflash = !dflash_dir.empty() &&
                        (options.speculative.backend == SpeculativeBackend::Auto ||
                         options.speculative.backend == SpeculativeBackend::DFlash);
    const bool mtp = !dflash && (options.speculative.backend == SpeculativeBackend::Auto ||
                                 options.speculative.backend == SpeculativeBackend::Mtp);
    const std::int32_t max_batch =
        static_cast<std::int32_t>(std::clamp<std::uint32_t>(options.max_batch, 1u, 32u));

    model::RuntimeOptions ro;
    ro.model_dir             = options.model_dir;
    ro.dflash_dir            = dflash ? dflash_dir : std::filesystem::path{};
    ro.dflash_use_draft_head = options.dflash_use_draft_head;
    ro.loop_dir              = options.loop_dir;
    ro.loop_depth            = options.loop_depth;
    ro.loop_cd_omega         = options.loop_cd_omega;
    ro.loop_cd_ref_first     = options.loop_cd_ref_first;
    ro.max_context           = static_cast<std::int32_t>(options.max_context);
    ro.prefill_chunk         = static_cast<std::int32_t>(options.prefill_chunk);
    ro.max_batch             = max_batch;
    ro.kv_pool_tokens        = static_cast<std::int32_t>(options.kv_pool_tokens);
    switch (options.kv_cache) {
    case KvCacheStorage::K8V8:
        ro.kv = kernels::QsaKvFormat::K8V8;
        break;
    case KvCacheStorage::K8V4:
        ro.kv = kernels::QsaKvFormat::K8V4;
        break;
    case KvCacheStorage::K4V4:
        ro.kv = kernels::QsaKvFormat::K4V4;
        break;
    case KvCacheStorage::BF16:
        ro.kv = kernels::QsaKvFormat::BF16;
        break;
    }
    ro.dense_bf16   = options.dense_bf16;
    ro.mtp          = mtp;
    ro.read_threads = options.read_threads;

    rt_     = std::make_unique<model::ModelRuntime>(ro);
    runner_ = std::make_unique<model::StepRunner>(*rt_, options.use_cuda_graph, mtp,
                                                  /*logit_diagnostics=*/false, dflash);
    runner_->warmup_graphs();
    const int source_cap = dflash ? engine::SpeculationController::kMaxDflashDrafts
                                  : engine::SpeculationController::kMaxMtpDrafts;
    const int max_mtp = options.speculative.max_mtp_drafts == 0
                            ? source_cap
                            : static_cast<int>(std::min<std::uint32_t>(
                                  options.speculative.max_mtp_drafts,
                                  static_cast<std::uint32_t>(source_cap)));
    const int max_look = options.speculative.max_lookup_drafts == 0
                             ? engine::SpeculationController::kMaxLookupDrafts
                             : static_cast<int>(std::min<std::uint32_t>(
                                   options.speculative.max_lookup_drafts,
                                   engine::SpeculationController::kMaxLookupDrafts));
    controller_ = std::make_unique<engine::SpeculationController>(
        to_mode(options.speculative.backend), max_mtp, max_look);

    kv_pool_ = std::make_unique<engine::KvBlockPool>(
        rt_->state().total_pages(), options.snapshots, rt_->snapshot_bytes());
    slots_.resize(static_cast<std::size_t>(max_batch));

    const auto& ws = rt_->weights().stats();
    std::lock_guard lock(mu);
    load.architecture         = "qwen4_moe";
    load.model_name           = "Qwen4-35B-A3B";
    load.model_dir            = options.model_dir;
    load.load_seconds         = seconds_between(t0, Clock::now());
    load.bytes_read           = ws.bytes_read;
    load.host_to_device_bytes = ws.h2d_bytes;

    memory.device               = options.device;
    memory.max_context          = options.max_context;
    memory.kv_cache             = options.kv_cache;
    memory.device_total_bytes   = total;
    memory.device_free_at_start = free_before;
    memory.dense_weight_bytes =
        rt_->weights().dense_vram_bytes() + rt_->dflash_weights().vram_bytes() +
        rt_->loop_weights().vram_bytes() + rt_->ple_vram_bytes();
    memory.expert_weight_bytes  = rt_->weights().experts_vram_bytes();
    memory.state_bytes          = rt_->state().bytes();
    memory.workspace_bytes      = rt_->workspace_buffer().bytes();
    memory.host_embed_bytes     = rt_->weights().host_bytes();
    memory.ple_table_bytes      = rt_->ple_store().table_bytes();
    memory.host_pinned_bytes    = rt_->host_pinned_bytes();
    memory.snapshot_slots       = options.snapshots;
    available                   = true;
}

int Engine::Impl::count_active_slots() const noexcept {
    int count = 0;
    for (const auto& s : slots_) {
        if (s) ++count;
    }
    return count;
}

Engine::Impl::ActiveSlot* Engine::Impl::find_prefilling_slot() noexcept {
    for (auto& s : slots_) {
        if (s && s->phase == ActiveSlot::Phase::Prefilling) return s.get();
    }
    return nullptr;
}

int Engine::Impl::find_free_slot() const noexcept {
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (!slots_[i]) return static_cast<int>(i);
    }
    return -1;
}

void Engine::Impl::sync_active_list() {
    std::vector<std::shared_ptr<RequestState>> list;
    for (const auto& s : slots_) {
        if (s && s->rq) list.push_back(s->rq);
    }
    std::lock_guard lock(mu);
    active          = !list.empty();
    active_requests = std::move(list);
}

void Engine::Impl::publish_stats() {
    local_.ple_lookups = rt_->ple_store().lookups();
    local_.accepted_tokens_per_round_mtp =
        local_.mtp_rounds ? static_cast<double>(local_.mtp_accepted_tokens) /
                                static_cast<double>(local_.mtp_rounds)
                          : 0.0;
    local_.accepted_tokens_per_round_lookup =
        local_.lookup_rounds ? static_cast<double>(local_.lookup_accepted_tokens) /
                                   static_cast<double>(local_.lookup_rounds)
                             : 0.0;
    const auto pstats = kv_pool_ ? kv_pool_->stats() : engine::KvPoolStats{};
    std::lock_guard lock(mu);
    const std::uint32_t waiting = stats.waiting_requests;
    const bool is_active        = stats.active_request;
    stats                       = local_;
    stats.waiting_requests      = waiting;
    stats.active_request        = is_active;
    memory.snapshot_occupied    = static_cast<std::uint32_t>(pstats.checkpoints);
    memory.host_pinned_bytes    = rt_->host_pinned_bytes() + pstats.pinned_bytes;
}

void Engine::Impl::push_progress(ActiveSlot& as, std::int32_t position) {
    if (!as.rq->streaming() || !as.rq->observation.prompt_progress) return;
    Event e;
    e.kind     = Event::Kind::Progress;
    e.progress = PromptProgress{static_cast<std::uint32_t>(as.prompt_len),
                                static_cast<std::uint32_t>(as.reused),
                                static_cast<std::uint32_t>(position),
                                ns_between(as.t_begin, Clock::now())};
    as.rq->push(std::move(e));
}

void Engine::Impl::publish_output(ActiveSlot& as, text::PublishedOutput output) {
    for (OutputDelta& delta : output) {
        if (delta.text.empty()) continue;
        (delta.channel == OutputChannel::Reasoning ? as.result.reasoning : as.result.content) +=
            delta.text;
        if (as.rq->streaming()) {
            Event e;
            e.kind  = Event::Kind::Delta;
            e.delta = std::move(delta);
            as.rq->push(std::move(e));
        }
    }
}

void Engine::Impl::push_timing(ActiveSlot& as) {
    if (!as.rq->streaming() || !as.rq->observation.live_timings) return;
    Event e;
    e.kind   = Event::Kind::Timing;
    e.timing = GenerationTimingObservation{static_cast<std::uint32_t>(as.generated.size()),
                                           ns_between(as.t_begin, as.t_first),
                                           ns_between(as.t_first, Clock::now())};
    as.rq->push(std::move(e));
}

text::OutputDecision Engine::Impl::feed_tokens(ActiveSlot& as, std::span<const TokenId> tokens) {
    const auto remaining = static_cast<std::uint32_t>(as.effective - as.generated.size());
    text::OutputDecision decision =
        as.session->preview_model(tokens, remaining, as.limit_reason);
    publish_output(as, as.session->commit_preview());
    as.generated.insert(as.generated.end(), tokens.begin(),
                        tokens.begin() + static_cast<std::ptrdiff_t>(decision.accepted_tokens));
    push_timing(as);
    return decision;
}

void Engine::Impl::record_timed(ActiveSlot& as) {
    if (as.timed_width > 0) {
        controller_->record_step(as.timed_width, as.timed_seconds, 0.0);
    }
    as.timed_width = 0;
}

bool Engine::Impl::ensure_pages(ActiveSlot& as, std::int32_t target_tokens) {
    const std::int32_t need =
        std::min(rt_->state().max_pages_per_seq(),
                 (target_tokens + engine::KvBlockPool::kPageTokens - 1) /
                     engine::KvBlockPool::kPageTokens);
    if (need <= static_cast<std::int32_t>(as.pages.size())) return true;
    const std::int32_t delta = need - static_cast<std::int32_t>(as.pages.size());
    auto fresh               = kv_pool_->alloc_pages(delta);
    if (fresh.empty()) return false;
    as.pages.insert(as.pages.end(), fresh.begin(), fresh.end());
    rt_->state().upload_page_table(as.slot, as.pages.data(),
                                   static_cast<std::int32_t>(as.pages.size()), rt_->stream());
    return true;
}

void Engine::Impl::record_slot_checkpoint(ActiveSlot& as, std::int32_t pos) {
    if (!kv_pool_ || pos <= 0 || pos > static_cast<std::int32_t>(as.seq.size())) return;
    if (!as.rq->prompt.allow_prefix_reuse || !as.rq->options.execution.allow_prefix_reuse) return;
    const std::vector<std::int32_t> before = as.pages;
    kv_pool_->record_checkpoint(
        std::span<const std::int32_t>(as.seq.data(), static_cast<std::size_t>(pos)),
        {}, as.pages, pos, 0, rt_->ngram_history(as.slot),
        [&](void* host_dst) { rt_->snapshot_slot_to(as.slot, host_dst); });
    if (as.pages != before) {
        rt_->state().upload_page_table(as.slot, as.pages.data(),
                                       static_cast<std::int32_t>(as.pages.size()), rt_->stream());
    }
}

void Engine::Impl::release_slot(int32_t slot) {
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size()) || !slots_[std::size_t(slot)]) {
        return;
    }
    auto& as = *slots_[std::size_t(slot)];
    if (!as.pages.empty()) {
        kv_pool_->release_pages(as.pages);
        as.pages.clear();
    }
    slots_[std::size_t(slot)].reset();
    sync_active_list();
}

void Engine::Impl::finish_slot(ActiveSlot& as, FinishReason override_reason, bool record_ckpt) {
    record_timed(as);
    const std::int32_t slot = as.slot;
    if (as.phase == ActiveSlot::Phase::Decoding) {
        const auto t_end                         = Clock::now();
        as.result.timings.decode_seconds         = seconds_between(as.t_decode, t_end);
        as.result.timings.generation_wall_seconds = seconds_between(as.t_first, t_end);
        local_.decode_seconds += as.result.timings.decode_seconds;
        if (record_ckpt && override_reason != FinishReason::Cancelled) {
            try {
                record_slot_checkpoint(as, rt_->position(slot));
            } catch (...) {
            }
        }
    }
    as.result.generated_token_ids = std::move(as.generated);
    as.result.finish_reason =
        override_reason != FinishReason::None ? override_reason : as.decision.finish_reason;
    if (as.session) {
        as.result.matched_stop_string = as.session->matched_stop_string();
        as.result.tool_calls          = as.session->take_tool_calls();
        as.result.tool_call_parse     = as.session->tool_call_parse_diagnostics();
        as.result.reasoning_tokens    = as.session->reasoning_tokens();
        as.result.thinking            = as.session->thinking_stats();
    }
    as.result.timings.total_seconds =
        as.rq->preparation.seconds + seconds_between(as.rq->submitted, Clock::now());
    as.rq->finish(std::move(as.result));
    release_slot(slot);
    publish_stats();
}

void Engine::Impl::fail_slot(ActiveSlot& as, std::exception_ptr ex) {
    const std::int32_t slot = as.slot;
    as.rq->fail(std::move(ex));
    release_slot(slot);
    publish_stats();
}

bool Engine::Impl::try_admit_one() {
    if (find_prefilling_slot() != nullptr) return false;
    const int free_slot = find_free_slot();
    if (free_slot < 0) return false;

    std::shared_ptr<RequestState> rq;
    {
        std::lock_guard lock(mu);
        if (queue.empty()) return false;
        rq = std::move(queue.front());
        queue.pop_front();
    }

    const auto t_begin = Clock::now();
    GenerationResult base_result;
    base_result.prompt                     = rq->summary;
    base_result.thinking.configured_budget = rq->options.execution.thinking.budget;
    base_result.speculative.backend        = options.speculative.backend;
    base_result.timings.prepare_seconds    = rq->preparation.seconds;

    if (rq->cancelled.load()) {
        base_result.finish_reason = FinishReason::Cancelled;
        rq->finish(std::move(base_result));
        return true;
    }
    if (t_begin > rq->deadline) {
        rq->fail(std::make_exception_ptr(RequestError(
            RequestErrorKind::QueueTimeout, "inference request expired while waiting in the queue")));
        return true;
    }

    const std::vector<std::int32_t>& prompt = rq->prompt.token_ids;
    const auto n                            = static_cast<std::int32_t>(prompt.size());
    const std::int32_t capacity             = rt_->options().max_context;
    if (n == 0) {
        rq->fail(std::make_exception_ptr(
            RequestError(RequestErrorKind::InvalidRequest, "prompt is empty")));
        return true;
    }
    if (n >= capacity) {
        rq->fail(std::make_exception_ptr(RequestError(
            RequestErrorKind::ContextLengthExceeded,
            "prompt of " + std::to_string(n) + " tokens leaves no room in context " +
                std::to_string(capacity))));
        return true;
    }

    const std::uint32_t requested   = rq->options.execution.requested_output_tokens;
    const auto room                 = static_cast<std::uint32_t>(capacity - n);
    const std::uint32_t effective   = std::min(requested, room);
    const FinishReason limit_reason =
        requested <= room ? FinishReason::OutputLimit : FinishReason::ContextCapacity;

    std::unique_ptr<text::OutputSession> session;
    try {
        session = std::make_unique<text::OutputSession>(frontend.make_output_session(
            rq->prompt, rq->options.stop, rq->options.output, rq->options.execution.thinking));
        session->validate_generation_capacity(effective);
    } catch (const std::invalid_argument& error) {
        rq->fail(std::make_exception_ptr(
            RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient, error.what())));
        return true;
    } catch (...) {
        rq->fail(std::current_exception());
        return true;
    }

    // Match Radix prefix cache & check KV page availability.
    engine::PrefixMatch match;
    if (rq->prompt.allow_prefix_reuse && rq->options.execution.allow_prefix_reuse) {
        match = kv_pool_->match_prefix(prompt, {});
    }
    const std::int32_t prompt_pages =
        (n + engine::KvBlockPool::kPageTokens - 1) / engine::KvBlockPool::kPageTokens;
    const std::int32_t init_pages =
        std::min(rt_->state().max_pages_per_seq(), prompt_pages + 1);
    const std::int32_t need_new =
        std::max<std::int32_t>(0, init_pages - static_cast<std::int32_t>(match.full_pages.size()));

    if (kv_pool_->available_pages() < need_new) {
        kv_pool_->release_pages(match.full_pages);
        if (count_active_slots() > 0) {
            // Re-queue at front and wait for active requests to release pages.
            std::lock_guard lock(mu);
            queue.push_front(std::move(rq));
            return false;
        }
        rq->fail(std::make_exception_ptr(RequestError(
            RequestErrorKind::Unavailable, "KV block pool has insufficient pages for prompt")));
        return true;
    }

    auto fresh = kv_pool_->alloc_pages(need_new);
    if (static_cast<std::int32_t>(fresh.size()) < need_new) {
        kv_pool_->release_pages(match.full_pages);
        if (count_active_slots() > 0) {
            std::lock_guard lock(mu);
            queue.push_front(std::move(rq));
            return false;
        }
        rq->fail(std::make_exception_ptr(RequestError(
            RequestErrorKind::Unavailable, "KV block pool allocation failed")));
        return true;
    }

    auto as           = std::make_unique<ActiveSlot>();
    as->slot          = free_slot;
    as->rq            = std::move(rq);
    as->phase         = ActiveSlot::Phase::Prefilling;
    as->t_begin       = t_begin;
    as->t_prefill     = Clock::now();
    as->result        = std::move(base_result);
    as->prompt_len    = n;
    as->effective     = effective;
    as->limit_reason  = limit_reason;
    as->session       = std::move(session);
    as->seq.assign(prompt.begin(), prompt.end());
    as->reused        = match.reused_tokens;
    as->prefill_done  = match.reused_tokens;
    as->pages         = std::move(match.full_pages);
    as->pages.insert(as->pages.end(), fresh.begin(), fresh.end());

    try {
        if (match.tail_src_page >= 0) {
            const std::int32_t dst_tail_page =
                as->pages[static_cast<std::size_t>(as->reused / engine::KvBlockPool::kPageTokens)];
            rt_->state().copy_physical_page(match.tail_src_page, dst_tail_page, rt_->stream());
        }
        rt_->state().upload_page_table(as->slot, as->pages.data(),
                                       static_cast<std::int32_t>(as->pages.size()), rt_->stream());
        if (as->reused > 0) {
            rt_->restore_slot_from(as->slot, match.checkpoint_data, as->reused, match.history);
            ++local_.snapshot_restores;
            rt_->note_dflash_tokens(
                std::span<const std::int32_t>(prompt).subspan(0, static_cast<std::size_t>(as->reused)));
            spdlog::info("slot {} reused {} tokens", as->slot, as->reused);
        } else {
            rt_->reset_slot(as->slot);
        }

        kernels::SamplingConfig sampling;
        sampling.temperature       = as->rq->sampling.temperature;
        sampling.top_k             = as->rq->sampling.top_k;
        sampling.top_p             = as->rq->sampling.top_p;
        sampling.min_p             = as->rq->sampling.min_p;
        sampling.presence_penalty  = as->rq->sampling.presence_penalty;
        sampling.frequency_penalty = as->rq->sampling.frequency_penalty;
        sampling.seed              = as->rq->sampling.seed;
        runner_->set_sampling(sampling, as->slot);
    } catch (...) {
        kv_pool_->release_pages(as->pages);
        as->rq->fail(std::current_exception());
        return true;
    }

    as->result.reused_prompt_tokens = static_cast<std::uint32_t>(as->reused);
    as->result.speculative.accepted_per_position.assign(kMaxPositionStats, 0);
    ++local_.requests;
    local_.reused_prompt_tokens += static_cast<std::uint64_t>(as->reused);

    if (as->rq->streaming()) {
        Event start;
        start.kind  = Event::Kind::Start;
        start.start = GenerationStart{as->rq->summary, static_cast<std::uint32_t>(as->reused)};
        as->rq->push(std::move(start));
    }
    push_progress(*as, as->reused);

    slots_[static_cast<std::size_t>(free_slot)] = std::move(as);
    sync_active_list();
    return true;
}

void Engine::Impl::step_prefill(ActiveSlot& as) {
    try {
        if (as.rq->cancelled.load()) {
            as.result.timings.prefill_seconds = seconds_between(as.t_prefill, Clock::now());
            finish_slot(as, FinishReason::Cancelled, /*record_ckpt=*/false);
            return;
        }
        const std::vector<std::int32_t>& prompt = as.rq->prompt.token_ids;
        const std::int32_t n                    = as.prompt_len;

        const std::int32_t remaining = n - as.prefill_done;
        std::int32_t T               = std::min(rt_->options().prefill_chunk, remaining);
        if (as.prefill_done + T < n) {
            T = std::min(T, kPrefillCkptInterval - (as.prefill_done % kPrefillCkptInterval));
        }
        const bool last = (as.prefill_done + T == n);

        // On the final chunk of prompts >= 256 tokens, if Qwen4's chat template appended a <think>
        // suffix in the last 16 tokens, split right before <think> so the checkpoint sits at
        // <|im_start|>assistant\n — matching Turn 2+ even when historical <think> blocks are
        // stripped. Short prompts (< 256 tokens) skip the double-prefill split to keep burst TTFT
        // low (finish_slot still checkpoints the completed turn for multi-turn reuse).
        std::int32_t split_ckpt_pos = -1;
        if (last && n >= 256 && as.rq->prompt.allow_prefix_reuse &&
            as.rq->options.execution.allow_prefix_reuse) {
            const std::int32_t scan_lo = std::max(as.prefill_done + 1, n - 16);
            for (std::int32_t idx = n - 1; idx >= scan_lo; --idx) {
                if (prompt[static_cast<std::size_t>(idx)] == kThinkOpenTokenId) {
                    split_ckpt_pos = idx;
                    break;
                }
            }
        }

        if (split_ckpt_pos > as.prefill_done) {
            const std::int32_t T1 = split_ckpt_pos - as.prefill_done;
            const std::int32_t T2 = n - split_ckpt_pos;
            rt_->prefill_slot_chunk(
                as.slot,
                std::span<const std::int32_t>(prompt).subspan(
                    static_cast<std::size_t>(as.prefill_done), static_cast<std::size_t>(T1)),
                prompt[static_cast<std::size_t>(split_ckpt_pos)], nullptr);
            as.prefill_done += T1;
            local_.computed_prefill_tokens += static_cast<std::uint64_t>(T1);
            record_slot_checkpoint(as, as.prefill_done);

            rt_->prefill_slot_chunk(
                as.slot,
                std::span<const std::int32_t>(prompt).subspan(
                    static_cast<std::size_t>(as.prefill_done), static_cast<std::size_t>(T2)),
                std::nullopt, nullptr);
            as.prefill_done += T2;
            local_.computed_prefill_tokens += static_cast<std::uint64_t>(T2);
            push_progress(as, as.prefill_done);
        } else {
            const std::optional<std::int32_t> next_tok =
                last ? std::nullopt
                     : std::optional<std::int32_t>(
                           prompt[static_cast<std::size_t>(as.prefill_done + T)]);

            rt_->prefill_slot_chunk(
                as.slot,
                std::span<const std::int32_t>(prompt).subspan(
                    static_cast<std::size_t>(as.prefill_done), static_cast<std::size_t>(T)),
                next_tok, nullptr);

            as.prefill_done += T;
            local_.computed_prefill_tokens += static_cast<std::uint64_t>(T);
            push_progress(as, as.prefill_done);

            if (!last && (as.prefill_done % kPrefillCkptInterval == 0)) {
                record_slot_checkpoint(as, as.prefill_done);
            }
            if (as.rq->cancelled.load() && !last) {
                as.result.timings.prefill_seconds = seconds_between(as.t_prefill, Clock::now());
                finish_slot(as, FinishReason::Cancelled, /*record_ckpt=*/false);
                return;
            }
            if (!last) return;
            if (n >= 128) record_slot_checkpoint(as, n);
        }

        // Prompt finished -> sample first token, transition to Decoding!
        model::StepResult step                = runner_->first_token(n, as.slot);
        as.t_first                            = Clock::now();
        as.t_decode                           = as.t_first;
        as.result.timings.prefill_seconds     = seconds_between(as.t_prefill, as.t_first);
        as.result.timings.prompt_wall_seconds = seconds_between(as.t_begin, as.t_first);
        as.result.timings.first_token_seconds =
            as.rq->preparation.seconds + seconds_between(as.rq->submitted, as.t_first);
        local_.prefill_seconds += as.result.timings.prefill_seconds;

        as.anchor = step.licensed[0];
        as.seq.push_back(as.anchor);
        std::copy(std::begin(step.mtp_drafts), std::end(step.mtp_drafts), as.mtp_drafts.begin());
        as.mtp_available = step.mtp_count;
        as.decision      = feed_tokens(as, std::span<const TokenId>(&as.anchor, 1));
        as.phase         = ActiveSlot::Phase::Decoding;
        if (as.decision.finished()) {
            finish_slot(as);
        }
    } catch (...) {
        fail_slot(as, std::current_exception());
    }
}

void Engine::Impl::step_decode_active() {
    const std::int32_t capacity = rt_->options().max_context;
    const bool lookup_enabled   = options.speculative.backend == SpeculativeBackend::Auto ||
                                  options.speculative.backend == SpeculativeBackend::Lookup;

    // 1. Handle cancellations, thinking-budget control tokens, and exhausted slots first.
    std::vector<ActiveSlot*> ready;
    ready.reserve(slots_.size());
    for (auto& up : slots_) {
        if (!up || up->phase != ActiveSlot::Phase::Decoding) continue;
        ActiveSlot& as = *up;
        try {
            if (as.decision.continuation == text::ContinuationAction::ApplyTargetControl) {
                record_timed(as);
                const auto control_span = as.session->pending_control_tokens();
                const std::vector<TokenId> control(control_span.begin(), control_span.end());
                std::vector<TokenId> forced{as.anchor};
                forced.insert(forced.end(), control.begin(), control.end() - 1);
                for (const TokenId token : forced) {
                    const std::int32_t pos = rt_->position(as.slot);
                    if (pos + 1 > capacity || !ensure_pages(as, pos + 1)) break;
                    const model::StepResult r = runner_->step(token, {}, false, as.slot);
                    ++local_.decode_steps;
                    controller_->record_step(1, r.seconds, 0.0);
                }
                as.seq.insert(as.seq.end(), control.begin(), control.end());
                const auto remaining = static_cast<std::uint32_t>(as.effective - as.generated.size());
                as.decision          = as.session->preview_control(control, remaining);
                publish_output(as, as.session->commit_preview());
                as.generated.insert(as.generated.end(), control.begin(), control.end());
                push_timing(as);
                as.anchor        = control.back();
                as.mtp_available = 0;
                if (as.decision.finished()) {
                    finish_slot(as);
                }
                continue;
            }
            if (as.rq->cancelled.load()) {
                as.decision = as.session->preview_terminal(FinishReason::Cancelled);
                publish_output(as, as.session->commit_preview());
                finish_slot(as, FinishReason::Cancelled, /*record_ckpt=*/false);
                continue;
            }
            const std::int32_t pos = rt_->position(as.slot);
            const auto remaining   = static_cast<std::uint32_t>(as.effective - as.generated.size());
            const std::uint32_t model_remaining = as.session->model_token_budget_remaining(remaining);
            if (model_remaining == 0 || pos + 1 > capacity) {
                as.decision = as.session->preview_terminal(FinishReason::ContextCapacity);
                publish_output(as, as.session->commit_preview());
                finish_slot(as);
                continue;
            }
            ready.push_back(&as);
        } catch (...) {
            fail_slot(as, std::current_exception());
        }
    }
    if (ready.empty()) return;

    // 2. Single-stream fast path (B == 1): zero overhead, full adaptive speculation controller.
    if (ready.size() == 1) {
        ActiveSlot& as = *ready[0];
        try {
            const std::int32_t pos = rt_->position(as.slot);
            const auto remaining   = static_cast<std::uint32_t>(as.effective - as.generated.size());
            const std::uint32_t model_remaining = as.session->model_token_budget_remaining(remaining);
            const int kmax = std::max(
                0, std::min({kMaxLookupDrafts, static_cast<int>(model_remaining) - 1,
                             capacity - pos - 1}));

            std::array<TokenId, kMaxLookupDrafts> look{};
            int look_n   = 0;
            float look_p = 0.0F;
            if (lookup_enabled && kmax > 0) {
                look_n = static_cast<int>(as.lookup.propose(
                    as.seq, std::span<TokenId>(look.data(), static_cast<std::size_t>(kmax))));
                if (look_n > 0) look_p = std::exp(as.lookup.log_probability());
            }
            const engine::SpecDecision choice =
                controller_->decide(std::min(as.mtp_available, kmax), look_n, look_p);
            record_timed(as);
            const int width = 1 + choice.k;
            if (!ensure_pages(as, pos + width)) {
                as.decision = as.session->preview_terminal(FinishReason::ContextCapacity);
                publish_output(as, as.session->commit_preview());
                finish_slot(as);
                return;
            }
            std::span<const std::int32_t> drafts;
            if (choice.source == engine::SpecSource::Mtp) {
                drafts = std::span<const std::int32_t>(as.mtp_drafts.data(),
                                                       static_cast<std::size_t>(choice.k));
            } else if (choice.source == engine::SpecSource::Lookup) {
                drafts = std::span<const std::int32_t>(look.data(), static_cast<std::size_t>(choice.k));
            }

            const model::StepResult r = runner_->step(
                as.anchor, drafts, choice.source == engine::SpecSource::Mtp, as.slot);
            ++local_.decode_steps;
            local_.committed_decode_tokens += static_cast<std::uint64_t>(r.count);
            as.timed_width   = width;
            as.timed_seconds = r.seconds;
            if (look_n > 0) as.lookup.observe(r.tokens());
            ++as.result.speculative.rounds;
            switch (choice.source) {
            case engine::SpecSource::Mtp:
                controller_->record_mtp_outcome(choice.k, r.accepted);
                ++as.result.speculative.mtp_rounds;
                as.result.speculative.mtp_drafted += static_cast<std::uint64_t>(choice.k);
                as.result.speculative.mtp_accepted += static_cast<std::uint64_t>(r.accepted);
                ++local_.mtp_rounds;
                local_.mtp_drafted_tokens += static_cast<std::uint64_t>(choice.k);
                local_.mtp_accepted_tokens += static_cast<std::uint64_t>(r.accepted);
                break;
            case engine::SpecSource::Lookup:
                controller_->record_lookup_outcome(0, choice.k, r.accepted);
                ++as.result.speculative.lookup_rounds;
                as.result.speculative.lookup_drafted += static_cast<std::uint64_t>(choice.k);
                as.result.speculative.lookup_accepted += static_cast<std::uint64_t>(r.accepted);
                ++local_.lookup_rounds;
                local_.lookup_drafted_tokens += static_cast<std::uint64_t>(choice.k);
                local_.lookup_accepted_tokens += static_cast<std::uint64_t>(r.accepted);
                break;
            case engine::SpecSource::None:
                controller_->record_plain_round();
                ++as.result.speculative.plain_steps;
                break;
            }
            as.result.speculative.drafted_tokens += static_cast<std::uint64_t>(choice.k);
            as.result.speculative.accepted_tokens += static_cast<std::uint64_t>(r.accepted);
            for (int i = 0; i < std::min(r.accepted, kMaxPositionStats); ++i) {
                ++as.result.speculative.accepted_per_position[static_cast<std::size_t>(i)];
            }

            const auto licensed = r.tokens();
            as.seq.insert(as.seq.end(), licensed.begin(), licensed.end());
            as.anchor = licensed.back();
            std::copy(std::begin(r.mtp_drafts), std::end(r.mtp_drafts), as.mtp_drafts.begin());
            as.mtp_available = r.mtp_count;
            as.decision      = feed_tokens(as, licensed);
            if (as.decision.finished()) {
                finish_slot(as);
            } else if (local_.decode_steps % 32 == 0) {
                publish_stats();
            }
        } catch (...) {
            fail_slot(as, std::current_exception());
        }
        return;
    }

    // 3. Continuous-batching path (B >= 2): group by adaptive DFlash2 stride W(B) or W = 1.
    const std::int32_t target_w =
        runner_->dflash() ? model::batch_verify_width(static_cast<std::int32_t>(ready.size())) : 1;
    std::vector<ActiveSlot*> w_spec_group;
    std::vector<ActiveSlot*> w1_group;
    for (ActiveSlot* as : ready) {
        const std::int32_t pos = rt_->position(as->slot);
        const auto remaining   = static_cast<std::uint32_t>(as->effective - as->generated.size());
        const std::uint32_t model_remaining = as->session->model_token_budget_remaining(remaining);
        const bool can_spec = target_w > 1 && runner_->dflash() && as->mtp_available > 0 &&
                              model_remaining >= 2 && (capacity - pos) >= (target_w + 1);
        if (can_spec) {
            w_spec_group.push_back(as);
        } else {
            w1_group.push_back(as);
        }
    }

    auto run_group = [&](std::vector<ActiveSlot*>& group, std::int32_t width) {
        if (group.empty()) return;
        std::vector<ActiveSlot*> runnable;
        std::vector<model::BatchStepInput> inputs;
        std::vector<int> k_used;
        runnable.reserve(group.size());
        inputs.reserve(group.size());
        k_used.reserve(group.size());

        bool can_draft = runner_->dflash();
        for (ActiveSlot* as : group) {
            const std::int32_t pos = rt_->position(as->slot);
            if (!ensure_pages(*as, pos + width)) {
                as->decision = as->session->preview_terminal(FinishReason::ContextCapacity);
                publish_output(*as, as->session->commit_preview());
                finish_slot(*as);
                continue;
            }
            const auto remaining = static_cast<std::uint32_t>(as->effective - as->generated.size());
            const std::uint32_t model_remaining =
                as->session->model_token_budget_remaining(remaining);
            int k = 0;
            std::span<const std::int32_t> drafts;
            if (width > 1) {
                k = std::max(0, std::min({as->mtp_available, static_cast<int>(model_remaining) - 1,
                                          capacity - pos - 1, width - 1}));
                drafts = std::span<const std::int32_t>(as->mtp_drafts.data(),
                                                       static_cast<std::size_t>(k));
            }
            if (capacity - pos - width < 1) can_draft = false;
            runnable.push_back(as);
            k_used.push_back(k);
            inputs.push_back(model::BatchStepInput{
                .slot       = as->slot,
                .anchor     = as->anchor,
                .drafts     = drafts,
                .mtp_drafts = (width > 1 && k > 0),
            });
        }
        if (runnable.empty()) return;

        std::vector<model::StepResult> results;
        try {
            results = runner_->step_batch(inputs, width, can_draft);
        } catch (...) {
            auto ex = std::current_exception();
            for (ActiveSlot* as : runnable) fail_slot(*as, ex);
            return;
        }

        ++local_.decode_steps;
        for (std::size_t i = 0; i < runnable.size(); ++i) {
            ActiveSlot& as            = *runnable[i];
            const model::StepResult& r = results[i];
            const int k               = k_used[i];
            local_.committed_decode_tokens += static_cast<std::uint64_t>(r.count);
            ++as.result.speculative.rounds;
            if (width > 1 && k > 0) {
                ++as.result.speculative.mtp_rounds;
                as.result.speculative.mtp_drafted += static_cast<std::uint64_t>(k);
                as.result.speculative.mtp_accepted += static_cast<std::uint64_t>(r.accepted);
                ++local_.mtp_rounds;
                local_.mtp_drafted_tokens += static_cast<std::uint64_t>(k);
                local_.mtp_accepted_tokens += static_cast<std::uint64_t>(r.accepted);
            } else {
                ++as.result.speculative.plain_steps;
            }
            as.result.speculative.drafted_tokens += static_cast<std::uint64_t>(k);
            as.result.speculative.accepted_tokens += static_cast<std::uint64_t>(r.accepted);
            for (int j = 0; j < std::min(r.accepted, kMaxPositionStats); ++j) {
                ++as.result.speculative.accepted_per_position[static_cast<std::size_t>(j)];
            }

            try {
                const auto licensed = r.tokens();
                as.seq.insert(as.seq.end(), licensed.begin(), licensed.end());
                as.anchor = licensed.back();
                std::copy(std::begin(r.mtp_drafts), std::end(r.mtp_drafts), as.mtp_drafts.begin());
                as.mtp_available = r.mtp_count;
                as.decision      = feed_tokens(as, licensed);
                if (as.decision.finished()) {
                    finish_slot(as);
                }
            } catch (...) {
                fail_slot(as, std::current_exception());
            }
        }
        if (local_.decode_steps % 32 == 0) publish_stats();
    };

    run_group(w_spec_group, target_w);
    run_group(w1_group, 1);
}

void Engine::Impl::run(std::promise<void>* ready) {
    try {
        start_runtime();
    } catch (...) {
        runner_.reset();
        rt_.reset();
        ready->set_exception(std::current_exception());
        return;
    }
    ready->set_value();

    for (;;) {
        // Sleep only when there are neither active slots nor queued requests.
        if (count_active_slots() == 0) {
            std::unique_lock lock(mu);
            cv.wait(lock, [this] { return stopping || !queue.empty(); });
            if (stopping) break;
        }
        if (stopping) break;

        // 1. Admit a queued request if a slot is free and no other request is prefilling.
        while (try_admit_one()) {
            if (find_prefilling_slot() != nullptr) break;
        }

        // 2. If a slot is prefilling, advance it by one chunk (up to prefill_chunk tokens).
        if (ActiveSlot* pf = find_prefilling_slot()) {
            step_prefill(*pf);
            // If other slots are actively decoding, interleave a short burst of batched decode
            // steps so active streams keep low ITL during long multi-chunk prefills.
            if (find_prefilling_slot() != nullptr) {
                for (int b = 0; b < kDecodeBurstBetweenPrefillChunks; ++b) {
                    if (stopping) break;
                    step_decode_active();
                }
            }
            continue;
        }

        // 3. Otherwise, advance all decoding slots together in one continuous-batching step!
        step_decode_active();
    }

    // Tear down any remaining active slots and queued requests cleanly.
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i]) {
            fail_slot(*slots_[i], std::make_exception_ptr(RequestError(
                                      RequestErrorKind::Unavailable, "engine is shutting down")));
        }
    }
    std::deque<std::shared_ptr<RequestState>> abandoned;
    {
        std::lock_guard lock(mu);
        available = false;
        abandoned.swap(queue);
    }
    for (auto& request : abandoned) {
        request->fail(std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, "engine is shutting down")));
    }
    kv_pool_.reset();
    runner_.reset();
    rt_.reset();
}

// ---------------------------------------------------------------------------------------------
// GenerationHandle

class GenerationHandle::Impl {
public:
    Impl(std::shared_ptr<const void> engine_impl, std::shared_ptr<RequestState> request_state)
        : engine(std::move(engine_impl)), state(std::move(request_state)) {}

    ~Impl() {
        if (!consumed) state->cancelled.store(true);
    }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    std::shared_ptr<const void> engine;
    std::shared_ptr<RequestState> state;
    bool consumed = false;
};

GenerationHandle::GenerationHandle() noexcept = default;
GenerationHandle::~GenerationHandle()         = default;
GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr && !impl_->consumed; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty{};
    return impl_ ? impl_->state->sampling : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (!impl_ || impl_->consumed) throw std::logic_error("generation handle is empty or consumed");
    RequestState& st = *impl_->state;
    if (st.streaming() != (sink != nullptr)) {
        throw std::invalid_argument("GenerationHandle wait sink does not match its consumer mode");
    }
    impl_->consumed = true;
    try {
        std::unique_lock lock(st.mu);
        for (;;) {
            while (!st.events.empty()) {
                Event event = std::move(st.events.front());
                st.events.pop_front();
                lock.unlock();
                switch (event.kind) {
                case Event::Kind::Start:
                    sink->start(event.start);
                    break;
                case Event::Kind::Progress:
                    sink->progress(event.progress);
                    break;
                case Event::Kind::Timing:
                    sink->timing(event.timing);
                    break;
                case Event::Kind::Delta:
                    sink->publish(std::move(event.delta));
                    break;
                }
                lock.lock();
            }
            if (st.done) break;
            st.cv.wait_for(lock, std::chrono::milliseconds(20));
            if (!st.done && st.events.empty()) {
                lock.unlock();
                if (cancellation.requested()) st.cancelled.store(true);
                lock.lock();
            }
        }
        if (st.error) std::rethrow_exception(st.error);
        return std::move(st.result);
    } catch (...) {
        st.cancelled.store(true);
        throw;
    }
}

// ---------------------------------------------------------------------------------------------
// Engine

Engine::Engine(EngineOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}
Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare(std::move(input), control);
    impl->summary = PromptSummary{impl->text.starts_in_reasoning,
                                  static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare_tokens(std::move(token_ids), allow_prefix_reuse);
    impl->summary = PromptSummary{false, static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    return impl_->frontend.tokenize_text(text);
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    return impl_->frontend.count_tokens(std::move(input), control);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    return impl_->frontend.sampling_defaults();
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (!prompt) throw std::invalid_argument("prepared prompt is empty");
    auto state         = std::make_shared<RequestState>();
    state->submitted   = Clock::now();
    state->prompt      = std::move(prompt.impl_->text);
    state->summary     = prompt.impl_->summary;
    state->preparation = state->prompt.stats;
    state->mode        = consumer_mode;
    state->observation = observation;
    state->deadline =
        pending_deadline != std::chrono::steady_clock::time_point{}
            ? pending_deadline
            : state->submitted + std::chrono::milliseconds(impl_->options.pending_timeout_ms);
    std::uint64_t seed = 0;
    if (impl_->options.seed) {
        seed = *impl_->options.seed;
    } else {
        std::lock_guard lock(impl_->mu);
        seed = impl_->seed_rng();
    }
    state->sampling = impl_->frontend.resolve_sampling(options.execution.sampling,
                                                       state->summary.starts_in_reasoning, seed);
    state->options  = std::move(options);
    prompt.impl_.reset();

    if (state->options.execution.requested_output_tokens == 0) {
        GenerationResult result;
        result.prompt                     = state->summary;
        result.finish_reason              = FinishReason::OutputLimit;
        result.thinking.configured_budget = state->options.execution.thinking.budget;
        result.timings.prepare_seconds    = state->preparation.seconds;
        result.timings.total_seconds      = state->preparation.seconds;
        if (state->streaming()) {
            Event start;
            start.kind  = Event::Kind::Start;
            start.start = GenerationStart{state->summary, 0};
            state->push(std::move(start));
        }
        state->finish(std::move(result));
    } else {
        impl_->enqueue(state);
    }
    return GenerationHandle(std::make_unique<GenerationHandle::Impl>(impl_, std::move(state)));
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    GenerationHandle handle =
        submit(std::move(prompt), std::move(options),
               sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate);
    return handle.wait(sink, cancellation);
}

const EngineOptions& Engine::options() const { return impl_->options; }

LoadSummary Engine::load_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->load;
}

MemorySummary Engine::memory_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->memory;
}

RuntimeStats Engine::runtime_stats() const {
    std::lock_guard lock(impl_->mu);
    RuntimeStats stats     = impl_->stats;
    stats.waiting_requests = static_cast<std::uint32_t>(impl_->queue.size());
    stats.active_request   = impl_->active;
    return stats;
}

bool Engine::is_available() const {
    std::lock_guard lock(impl_->mu);
    return impl_->available;
}

void Engine::reset_memory_peaks() noexcept {}

}  // namespace qwengine

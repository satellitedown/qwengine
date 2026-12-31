// Host unit tests for the public option parsers: shared serve/cli_common helpers, serve options,
// qwengine CLI options, and benchmark options.
#include "options.h"
#include "qwengine/types.h"
#include "qwengine_bench_support.h"
#include "serve/cli_common.h"
#include "serve/serve_options.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace qwengine;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

struct Argv {
    std::vector<std::string> storage;
    std::vector<char*> pointers;

    explicit Argv(std::initializer_list<const char*> args) : storage(args.begin(), args.end()) {
        finish();
    }
    explicit Argv(const std::vector<std::string>& args) : storage(args) { finish(); }
    int argc() const { return static_cast<int>(pointers.size()); }
    char** argv() { return pointers.data(); }

private:
    void finish() {
        pointers.reserve(storage.size());
        for (std::string& arg : storage) { pointers.push_back(arg.data()); }
    }
};

template <class Fn>
bool throws_invalid_argument(Fn&& fn, const char* needle = nullptr) {
    try {
        fn();
    } catch (const std::invalid_argument& exception) {
        return needle == nullptr ||
               std::string_view(exception.what()).find(needle) != std::string_view::npos;
    } catch (...) {
    }
    return false;
}

void test_numeric_and_enum_parsers() {
    require(serve::parse_nonnegative_int("0", "x") == 0, "parse_nonnegative_int 0");
    require(serve::parse_nonnegative_int("42", "x") == 42, "parse_nonnegative_int 42");
    require(serve::parse_nonnegative_int("2147483647", "x") ==
                std::numeric_limits<int>::max(),
            "parse_nonnegative_int INT_MAX");
    for (const char* bad : {"", "-1", "12x", "abc", "1.5", "2147483648", "999999999999999999999"}) {
        require(throws_invalid_argument(
                    [&] { (void)serve::parse_nonnegative_int(bad, "x"); }),
                "parse_nonnegative_int rejects invalid input");
    }

    require(serve::parse_float_in("0.0", "x", 0.0F, 1.0F) == 0.0F, "parse_float_in lower bound");
    require(serve::parse_float_in("1", "x", 0.0F, 1.0F) == 1.0F, "parse_float_in upper bound");
    require(serve::parse_float_in("0.05", "x", 0.05F, 1.0F) == 0.05F,
            "parse_float_in fractional lower bound");
    require(serve::parse_float_in("-2", "x", -2.0F, 2.0F) == -2.0F,
            "parse_float_in negative lower bound");
    for (const char* bad : {"", "abc", "0.5x", "-0.1", "1.1", "nan", "inf"}) {
        require(throws_invalid_argument([&] { (void)serve::parse_float_in(bad, "x", 0.0F, 1.0F); }),
                "parse_float_in rejects invalid input");
    }

    require(serve::parse_u64("0", "x") == 0, "parse_u64 zero");
    require(serve::parse_u64("18446744073709551615", "x") ==
                std::numeric_limits<std::uint64_t>::max(),
            "parse_u64 UINT64_MAX");
    for (const char* bad : {"", "-1", "12x", "abc", "1.5", "18446744073709551616"}) {
        require(throws_invalid_argument([&] { (void)serve::parse_u64(bad, "x"); }),
                "parse_u64 rejects invalid input");
    }
    require(throws_invalid_argument([&] { (void)serve::parse_u64(nullptr, "x"); }),
            "parse_u64 rejects nullptr");

    require(serve::parse_log_level("trace") == serve::LogLevel::Trace, "log level trace");
    require(serve::parse_log_level("debug") == serve::LogLevel::Debug, "log level debug");
    require(serve::parse_log_level("info") == serve::LogLevel::Info, "log level info");
    require(serve::parse_log_level("warning") == serve::LogLevel::Warning, "log level warning");
    require(serve::parse_log_level("warn") == serve::LogLevel::Warning, "log level warn alias");
    require(serve::parse_log_level("error") == serve::LogLevel::Error, "log level error");
    require(serve::parse_log_level("critical") == serve::LogLevel::Critical, "log level critical");
    require(serve::parse_log_level("off") == serve::LogLevel::Off, "log level off");
    require(throws_invalid_argument([] { (void)serve::parse_log_level("verbose"); }),
            "invalid log level rejected");
    require(throws_invalid_argument([] { (void)serve::parse_log_level("INFO"); }),
            "log level parsing is case-sensitive");

    require(serve::parse_kv_storage("k8v8") == KvCacheStorage::K8V8, "kv k8v8");
    require(serve::parse_kv_storage("k8v4") == KvCacheStorage::K8V4, "kv k8v4");
    require(serve::parse_kv_storage("k4v4") == KvCacheStorage::K4V4, "kv k4v4");
    require(serve::parse_kv_storage("bf16") == KvCacheStorage::BF16, "kv bf16");
    require(throws_invalid_argument([] { (void)serve::parse_kv_storage("k4v8"); }),
            "invalid kv storage rejected");

    require(serve::parse_spec_backend("auto") == SpeculativeBackend::Auto, "spec auto");
    require(serve::parse_spec_backend("mtp") == SpeculativeBackend::Mtp, "spec mtp");
    require(serve::parse_spec_backend("dflash") == SpeculativeBackend::DFlash, "spec dflash");
    require(serve::parse_spec_backend("lookup") == SpeculativeBackend::Lookup, "spec lookup");
    require(serve::parse_spec_backend("none") == SpeculativeBackend::None, "spec none");
    require(throws_invalid_argument([] { (void)serve::parse_spec_backend("mtp "); }),
            "invalid spec backend rejected");

    require(!serve::parse_dense_bf16("fp8"), "dense fp8");
    require(serve::parse_dense_bf16("bf16"), "dense bf16");
    require(throws_invalid_argument([] { (void)serve::parse_dense_bf16("fp16"); }),
            "invalid dense mode rejected");
}

void test_engine_and_sampling_flags() {
    {
        EngineOptions options;
        require(EngineOptions{}.enable_vision, "--no-vision defaults off");
        const char* dummy = "unused";
        const serve::RequireValue value = [&](const char*) { return dummy; };
        require(serve::parse_engine_flag("--no-vision", value, options),
                "--no-vision recognized");
        require(!options.enable_vision, "--no-vision disables vision");
        require(serve::parse_engine_flag("--no-cuda-graph", value, options),
                "--no-cuda-graph recognized");
        require(!options.use_cuda_graph, "--no-cuda-graph disables graphs");
        require(!serve::parse_engine_flag("--not-a-flag", value, options),
                "unknown engine flag returns false");
    }
    {
        EngineOptions options;
        const char* model = "/tmp/pack";
        const char* chunk = "512";
        const char* ctx   = "auto";
        std::vector<const char*> values{model, chunk, ctx};
        std::size_t next = 0;
        const serve::RequireValue value = [&](const char*) { return values.at(next++); };
        require(serve::parse_engine_flag("--pack", value, options), "--pack recognized");
        require(serve::parse_engine_flag("--prefill-chunk", value, options),
                "--prefill-chunk recognized");
        require(serve::parse_engine_flag("--ctx", value, options), "--ctx auto recognized");
        require(options.model_dir == "/tmp/pack" && options.prefill_chunk == 512,
                "engine flag values assigned");
        require(options.max_context == 0, "--ctx auto sets max_context 0");
    }
    {
        EngineOptions options;
        const char* kv    = "k8v4";
        const char* spec  = "lookup";
        const char* dense  = "bf16";
        const char* branches = "8";
        const char* ref    = "prev";
        const char* loop   = "2";
        const char* loop2  = "3";
        const char* omega  = "0.5";
        std::vector<const char*> values{kv, spec, dense, branches, loop, ref, loop2, omega};
        std::size_t next = 0;
        const serve::RequireValue value = [&](const char*) { return values.at(next++); };
        require(serve::parse_engine_flag("--kv", value, options), "--kv recognized");
        require(serve::parse_engine_flag("--spec", value, options), "--spec recognized");
        require(serve::parse_engine_flag("--dense", value, options), "--dense recognized");
        require(serve::parse_engine_flag("--branches", value, options), "--branches recognized");
        require(serve::parse_engine_flag("--loop-depth", value, options),
                "--loop-depth recognized");
        require(serve::parse_engine_flag("--loop-cd-ref", value, options),
                "--loop-cd-ref recognized");
        require(serve::parse_engine_flag("--loop-depth", value, options),
                "second --loop-depth recognized");
        require(serve::parse_engine_flag("--loop-cd-omega", value, options),
                "--loop-cd-omega recognized");
        require(options.kv_cache == KvCacheStorage::K8V4 &&
                    options.speculative.backend == SpeculativeBackend::Lookup &&
                    options.dense_bf16 && options.max_branches.has_value() &&
                    *options.max_branches == 8 && options.loop_cd_ref_first.has_value() &&
                    !*options.loop_cd_ref_first && options.loop_cd_omega.has_value() &&
                    *options.loop_cd_omega == 0.5F,
                "engine enum/optional flags assigned");
        require(options.loop_depth == 3, "loop-depth values assigned in order");
    }

    {
        SamplingOverrides overrides;
        std::vector<const char*> values{"0.5", "0.9", "20", "0.05",
                                        "-2",  "2",   "42"};
        std::size_t next = 0;
        const serve::RequireValue value = [&](const char*) { return values.at(next++); };
        require(serve::parse_sampling_flag("--temperature", value, overrides),
                "--temperature recognized");
        require(serve::parse_sampling_flag("--top-p", value, overrides), "--top-p recognized");
        require(serve::parse_sampling_flag("--top-k", value, overrides), "--top-k recognized");
        require(serve::parse_sampling_flag("--min-p", value, overrides), "--min-p recognized");
        require(serve::parse_sampling_flag("--presence-penalty", value, overrides),
                "--presence-penalty recognized");
        require(serve::parse_sampling_flag("--frequency-penalty", value, overrides),
                "--frequency-penalty recognized");
        require(serve::parse_sampling_flag("--seed", value, overrides), "--seed recognized");
        require(overrides.temperature == 0.5F && overrides.top_p == 0.9F &&
                    overrides.top_k == 20 && overrides.min_p == 0.05F &&
                    overrides.presence_penalty == -2.0F &&
                    overrides.frequency_penalty == 2.0F && overrides.seed == 42,
                "sampling override values assigned");
        require(next == values.size(), "every sampling value consumed");
        const serve::RequireValue unused = [](const char*) { return "0"; };
        require(!serve::parse_sampling_flag("--not-a-flag", unused, overrides),
                "unknown sampling flag returns false");
    }
    {
        const struct {
            const char* flag;
            const char* value;
            const char* needle;
        } invalid[] = {
            {"--temperature", "2.5", "invalid temperature"},
            {"--temperature", "0.5x", "invalid temperature"},
            {"--top-p", "-0.1", "invalid top-p"},
            {"--top-k", "21", "top-k must be in [0,20]"},
            {"--top-k", "-1", "invalid top-k"},
            {"--min-p", "1.1", "invalid min-p"},
            {"--presence-penalty", "2.1", "invalid presence-penalty"},
            {"--frequency-penalty", "-2.1", "invalid frequency-penalty"},
            {"--seed", "-1", "invalid seed"},
        };
        for (const auto& entry : invalid) {
            SamplingOverrides overrides;
            const char* text = entry.value;
            const serve::RequireValue value = [&](const char*) { return text; };
            require(throws_invalid_argument(
                        [&] { serve::parse_sampling_flag(entry.flag, value, overrides); },
                        entry.needle),
                    "sampling range/trailing-char rejection");
        }
    }
}

void test_validate_engine_options() {
    EngineOptions valid;
    valid.model_dir = "/tmp/fake";
    serve::validate_engine_options(valid);

    require(throws_invalid_argument(
                [&] {
                    EngineOptions options = valid;
                    options.model_dir.clear();
                    serve::validate_engine_options(options);
                },
                "--model-dir is required"),
            "missing model-dir rejected");
    require(throws_invalid_argument(
                [&] {
                    EngineOptions options = valid;
                    options.prefill_chunk = 12;
                    serve::validate_engine_options(options);
                },
                "multiple of 8"),
            "prefill chunk not multiple of 8 rejected");
    require(throws_invalid_argument(
                [&] {
                    EngineOptions options = valid;
                    options.prefill_chunk = 0;
                    serve::validate_engine_options(options);
                },
                "multiple of 8"),
            "zero prefill chunk rejected");
    require(throws_invalid_argument(
                [&] {
                    EngineOptions options = valid;
                    options.read_threads = 0;
                    serve::validate_engine_options(options);
                },
                "read-threads"),
            "zero read threads rejected");
    require(throws_invalid_argument(
                [&] {
                    EngineOptions options = valid;
                    options.read_threads = 65;
                    serve::validate_engine_options(options);
                },
                "read-threads"),
            "too many read threads rejected");
    require(throws_invalid_argument(
                [&] {
                    EngineOptions options = valid;
                    options.snapshots = 0;
                    serve::validate_engine_options(options);
                },
                "snapshots"),
            "zero snapshots rejected");
    require(throws_invalid_argument(
                [&] {
                    EngineOptions options = valid;
                    options.max_branches = 257;
                    serve::validate_engine_options(options);
                },
                "branches"),
            "too many branches rejected");
    require(throws_invalid_argument(
                [&] {
                    EngineOptions options = valid;
                    options.sequence_slots = 17;
                    serve::validate_engine_options(options);
                },
                "slots"),
            "too many slots rejected");
    require(throws_invalid_argument(
                [&] {
                    EngineOptions options = valid;
                    options.max_active = 2;
                    serve::validate_engine_options(options);
                },
                "cannot exceed --slots"),
            "max-active above slots rejected");
    require(throws_invalid_argument(
                [&] {
                    EngineOptions options = valid;
                    options.interactive_slots = 1;
                    serve::validate_engine_options(options);
                },
                "requires --max-active > 1"),
            "interactive slots with max-active 1 rejected");
    require(throws_invalid_argument(
                [&] {
                    EngineOptions options = valid;
                    options.sequence_slots = 2;
                    options.max_active = 2;
                    options.interactive_slots = 2;
                    serve::validate_engine_options(options);
                },
                "less than --max-active"),
            "interactive slots covering all active slots rejected");
    require(throws_invalid_argument(
                [&] {
                    EngineOptions options = valid;
                    options.sequence_slots = 2;
                    options.max_active = 2;
                    options.max_batch = 3;
                    serve::validate_engine_options(options);
                },
                "cannot exceed --max-active"),
            "max-batch above max-active rejected");
    require(throws_invalid_argument(
                [&] {
                    EngineOptions options = valid;
                    options.max_batch = 9;
                    serve::validate_engine_options(options);
                },
                "max-batch"),
            "max-batch above 8 rejected");
    {
        EngineOptions options = valid;
        options.sequence_slots = 4;
        options.max_active     = 2;
        options.interactive_slots = 1;
        options.max_batch      = 2;
        serve::validate_engine_options(options);
    }
}

void test_serve_options() {
    {
        Argv args{"qwengine-serve", "--model-dir", "/tmp/fake"};
        const serve::ServeOptions options = serve::parse_serve_options(args.argc(), args.argv());
        require(!options.help_requested, "serve help not requested");
        require(options.host == "127.0.0.1" && options.port == 8002, "serve default host/port");
        require(options.api_key.empty(), "serve default no API key");
        require(options.model_id == std::string(serve::kDefaultModelId), "serve default model id");
        require(options.max_request_bytes == serve::kDefaultMaxRequestBytes,
                "serve default request limit");
        require(options.default_max_tokens == serve::kDefaultMaxTokens,
                "serve default max tokens");
        require(options.log_stats_interval_ms == 5000, "serve default stats interval");
        require(!options.enable_thinking.has_value() && !options.preserve_thinking.has_value() &&
                    !options.default_thinking_budget.has_value(),
                "serve default thinking flags unset");
        require(!options.enable_cors && !options.allow_strict_tools && !options.greedy,
                "serve default boolean flags off");
        require(options.log_level == serve::LogLevel::Info, "serve default log level");
        require(options.engine.enable_vision && options.engine.use_cuda_graph,
                "serve default engine flags");
        require(options.startup_argv.size() == 3 && options.startup_argv[0] == "qwengine-serve",
                "startup argv records program and flags");
    }
    {
        Argv args{"qwengine-serve",
                  "--model-dir",
                  "/tmp/fake",
                  "--host",
                  "0.0.0.0",
                  "--port",
                  "8080",
                  "--api-key",
                  "secret",
                  "--model-id",
                  "custom",
                  "--max-pending",
                  "3",
                  "--pending-timeout-ms",
                  "500",
                  "--max-request-mib",
                  "2",
                  "--default-max-tokens",
                  "128",
                  "--default-thinking-budget",
                  "32",
                  "--no-thinking",
                  "--no-preserve-thinking",
                  "--log-stats-interval-ms",
                  "0",
                  "--cors",
                  "--allow-strict-tools",
                  "--greedy",
                  "--log-level",
                  "debug",
                  "--no-vision",
                  "--no-cuda-graph",
                  "--slots",
                  "4",
                  "--max-active",
                  "2",
                  "--interactive-slots",
                  "1",
                  "--max-batch",
                  "2",
                  "--branches",
                  "8",
                  "--kv",
                  "k8v4",
                  "--spec",
                  "lookup",
                  "--dense",
                  "bf16",
                  "--prefill-chunk",
                  "512",
                  "--temperature",
                  "0.25",
                  "--top-p",
                  "0.9",
                  "--top-k",
                  "20",
                  "--min-p",
                  "0.05",
                  "--presence-penalty",
                  "-1.5",
                  "--frequency-penalty",
                  "0.5",
                  "--seed",
                  "42"};
        const serve::ServeOptions options = serve::parse_serve_options(args.argc(), args.argv());
        require(options.host == "0.0.0.0" && options.port == 8080, "serve host/port parsed");
        require(options.api_key == "secret", "serve api key parsed");
        require(options.model_id == "custom", "serve model id parsed");
        require(options.engine.max_pending_requests == 3, "max-pending parsed");
        require(options.engine.pending_timeout_ms == 500, "pending-timeout-ms parsed");
        require(options.max_request_bytes == (2ull << 20), "max-request-mib parsed");
        require(options.default_max_tokens == 128, "default-max-tokens parsed");
        require(options.default_thinking_budget.has_value() &&
                    *options.default_thinking_budget == 32,
                "default thinking budget parsed");
        require(options.enable_thinking.has_value() && !*options.enable_thinking,
                "--no-thinking sets enable_thinking false");
        require(options.preserve_thinking.has_value() && !*options.preserve_thinking,
                "--no-preserve-thinking sets preserve_thinking false");
        require(options.log_stats_interval_ms == 0, "log-stats-interval-ms parsed");
        require(options.enable_cors && options.allow_strict_tools && options.greedy,
                "serve boolean flags parsed");
        require(options.log_level == serve::LogLevel::Debug, "serve log level parsed");
        require(!options.engine.enable_vision && !options.engine.use_cuda_graph,
                "serve engine flags parsed");
        require(options.engine.sequence_slots == 4 && options.engine.max_active == 2 &&
                    options.engine.interactive_slots == 1 && options.engine.max_batch == 2 &&
                    options.engine.max_branches.has_value() &&
                    *options.engine.max_branches == 8,
                "serve slot/batch/branch flags parsed");
        require(options.engine.kv_cache == KvCacheStorage::K8V4 &&
                    options.engine.speculative.backend == SpeculativeBackend::Lookup &&
                    options.engine.dense_bf16 && options.engine.prefill_chunk == 512,
                "serve engine enum flags parsed");
        require(options.greedy && options.sampling_overrides.temperature == 0.25F,
                "--greedy leaves sampling parser value until engine resolution");
        require(options.sampling_overrides.top_p == 0.9F &&
                    options.sampling_overrides.top_k == 20 &&
                    options.sampling_overrides.min_p == 0.05F &&
                    options.sampling_overrides.presence_penalty == -1.5F &&
                    options.sampling_overrides.frequency_penalty == 0.5F &&
                    options.sampling_overrides.seed == 42,
                "serve sampling overrides parsed");
        require(options.startup_argv.size() == args.storage.size(),
                "startup argv records every cell");
        std::size_t api_key_index = options.startup_argv.size();
        for (std::size_t i = 0; i < options.startup_argv.size(); ++i) {
            if (options.startup_argv[i] == "--api-key") api_key_index = i;
        }
        require(api_key_index + 1 < options.startup_argv.size() &&
                    options.startup_argv[api_key_index + 1] == "<redacted>",
                "startup argv redacts --api-key value");
        bool leaked = false;
        for (const std::string& item : options.startup_argv) {
            leaked = leaked || item == "secret";
        }
        require(!leaked, "startup argv does not contain the API key value");
    }
    {
        Argv args{"qwengine-serve", "--help"};
        const serve::ServeOptions options = serve::parse_serve_options(args.argc(), args.argv());
        require(options.help_requested, "serve --help recognized without model-dir");
        Argv short_args{"qwengine-serve", "-h"};
        require(serve::parse_serve_options(short_args.argc(), short_args.argv()).help_requested,
                "serve -h recognized");
    }
    {
        const char* missing_value_flags[] = {
            "--host", "--port", "--api-key", "--model-id", "--max-pending",
            "--pending-timeout-ms", "--max-request-mib", "--default-max-tokens",
            "--default-thinking-budget", "--log-stats-interval-ms", "--log-level",
            "--model-dir", "--pack", "--ctx", "--prefill-chunk", "--spec", "--kv", "--dense",
            "--read-threads", "--snapshots", "--device", "--temperature", "--top-p", "--top-k",
            "--min-p", "--presence-penalty", "--frequency-penalty", "--seed"};
        for (const char* flag : missing_value_flags) {
            Argv args{"qwengine-serve", flag};
            require(throws_invalid_argument(
                        [&] { (void)serve::parse_serve_options(args.argc(), args.argv()); },
                        "needs a value"),
                    "serve missing flag value rejected");
        }
    }
    {
        const struct {
            const char* flag;
            const char* value;
            const char* needle;
        } invalid[] = {
            {"--port", "0", "must be in [1,65535]"},
            {"--port", "65536", "must be in [1,65535]"},
            {"--port", "-1", "invalid port"},
            {"--port", "abc", "invalid port"},
            {"--port", "12x", "invalid port"},
            {"--model-id", "", "must not be empty"},
            {"--max-pending", "0", "must be positive"},
            {"--pending-timeout-ms", "0", "must be positive"},
            {"--max-request-mib", "0", "[1,4096]"},
            {"--max-request-mib", "4097", "[1,4096]"},
            {"--max-request-mib", "1x", "invalid max-request-mib"},
            {"--default-max-tokens", "0", "must be positive"},
            {"--default-thinking-budget", "0", "out of range"},
            {"--default-thinking-budget", "4294967296", "out of range"},
            {"--log-stats-interval-ms", "-1", "invalid log-stats-interval-ms"},
            {"--log-level", "verbose", "invalid log level"},
            {"--spec", "bogus", "invalid --spec"},
            {"--kv", "k4v8", "invalid --kv"},
            {"--dense", "fp16", "invalid --dense"},
            {"--ctx", "0", "must be positive or 'auto'"},
            {"--ctx", "12x", "invalid ctx"},
            {"--temperature", "2.5", "invalid temperature"},
            {"--top-k", "21", "[0,20]"},
            {"--seed", "-1", "invalid seed"},
            {"--read-threads", "65", "read-threads"},
            {"--prefill-chunk", "7", "multiple of 8"},
        };
        for (const auto& entry : invalid) {
            Argv args{"qwengine-serve", "--model-dir", "/tmp/fake", entry.flag, entry.value};
            require(throws_invalid_argument(
                        [&] { (void)serve::parse_serve_options(args.argc(), args.argv()); },
                        entry.needle),
                    "serve invalid option rejected");
        }
        Argv unknown{"qwengine-serve", "--model-dir", "/tmp/fake", "--bogus"};
        require(throws_invalid_argument(
                    [&] { (void)serve::parse_serve_options(unknown.argc(), unknown.argv()); },
                    "unknown argument"),
                "serve unknown flag rejected");
    }
}

void test_cli_options() {
    {
        Argv args{"qwengine", "--help"};
        require(cli::parse_options(args.argc(), args.argv()).help_requested,
                "cli --help recognized without model-dir");
    }
    {
        Argv args{"qwengine", "--model-dir", "/tmp/fake", "--prompt", "hi"};
        const cli::Options options = cli::parse_options(args.argc(), args.argv());
        require(options.prompt == "hi" && options.messages_path.empty(), "cli prompt parsed");
        require(options.max_new == 512, "cli default max-new");
        require(!options.raw_output && !options.print_token_ids && !options.stats,
                "cli default output flags off");
        require(!options.enable_thinking.has_value() && !options.thinking_budget.has_value() &&
                    !options.reasoning_effort.has_value(),
                "cli default thinking options unset");
        require(options.stop_token_ids.empty() && options.stop_strings.empty(),
                "cli default stops empty");
        require(!options.greedy && options.log_level == serve::LogLevel::Info,
                "cli default flags");
        require(options.engine.enable_vision && options.engine.use_cuda_graph,
                "cli default engine flags");
    }
    {
        Argv args{"qwengine",
                  "--model-dir",
                  "/tmp/fake",
                  "--prompt",
                  "hello",
                  "--max-new",
                  "16",
                  "--raw-output",
                  "--print-token-ids",
                  "--stats",
                  "--thinking-budget",
                  "64",
                  "--reasoning-effort",
                  "high",
                  "--stop",
                  "END",
                  "--reasoning-stop",
                  "THINK",
                  "--stop-token-id",
                  "0",
                  "--stop-token-id",
                  "42",
                  "--greedy",
                  "--log-level",
                  "warn",
                  "--no-vision",
                  "--no-cuda-graph",
                  "--temperature",
                  "0.7",
                  "--top-p",
                  "0.9",
                  "--top-k",
                  "5",
                  "--min-p",
                  "0.0",
                  "--presence-penalty",
                  "1.0",
                  "--frequency-penalty",
                  "0.5",
                  "--seed",
                  "7"};
        const cli::Options options = cli::parse_options(args.argc(), args.argv());
        require(options.prompt == "hello" && options.max_new == 16, "cli request options parsed");
        require(options.raw_output && options.print_token_ids && options.stats,
                "cli output flags parsed");
        require(!options.enable_thinking.has_value() &&
                    options.thinking_budget.has_value() && *options.thinking_budget == 64,
                "cli thinking budget parsed");
        require(options.reasoning_effort == ReasoningEffort::High,
                "cli reasoning effort parsed");
        require(options.stop_strings.size() == 2 &&
                    options.stop_strings[0].text == "END" &&
                    options.stop_strings[0].channel == OutputChannel::Content &&
                    options.stop_strings[1].text == "THINK" &&
                    options.stop_strings[1].channel == OutputChannel::Reasoning,
                "cli stop strings parsed");
        require(options.stop_token_ids == std::vector<TokenId>{0, 42},
                "cli stop token ids parsed");
        require(options.greedy && options.log_level == serve::LogLevel::Warning,
                "cli greedy and log level parsed");
        require(!options.engine.enable_vision && !options.engine.use_cuda_graph,
                "cli engine flags parsed");
        require(options.sampling.temperature == 0.0F && options.sampling.top_p == 0.9F &&
                    options.sampling.top_k == 5 && options.sampling.min_p == 0.0F &&
                    options.sampling.presence_penalty == 1.0F &&
                    options.sampling.frequency_penalty == 0.5F && options.sampling.seed == 7,
                "cli sampling overrides parsed and --greedy forces temperature 0");
    }
    {
        Argv args{"qwengine", "--model-dir", "/tmp/fake", "--messages", "/tmp/m.json"};
        const cli::Options options = cli::parse_options(args.argc(), args.argv());
        require(options.messages_path == "/tmp/m.json" && options.prompt.empty(),
                "cli messages path parsed");
    }
    {
        Argv args{"qwengine", "--model-dir", "/tmp/fake", "--prompt", "x", "--no-thinking"};
        const cli::Options options = cli::parse_options(args.argc(), args.argv());
        require(options.enable_thinking.has_value() && !*options.enable_thinking,
                "cli --no-thinking sets enable_thinking false");
        require(options.engine.enable_vision, "cli --no-vision not passed keeps vision on");
    }
    {
        Argv args{"qwengine", "--model-dir", "/tmp/fake", "--prompt", "x",
                  "--reasoning-effort", "none"};
        const cli::Options options = cli::parse_options(args.argc(), args.argv());
        require(options.reasoning_effort == ReasoningEffort::None &&
                    options.enable_thinking.has_value() && !*options.enable_thinking,
                "cli --reasoning-effort none disables thinking");
    }
    {
        Argv args{"qwengine", "--model-dir", "/tmp/fake", "--prompt", "x", "--no-thinking",
                  "--reasoning-effort", "off"};
        require(cli::parse_options(args.argc(), args.argv()).enable_thinking ==
                    std::optional<bool>{false},
                "cli --no-thinking with --reasoning-effort off allowed");
    }
    {
        const struct {
            std::initializer_list<const char*> tail;
            const char* needle;
        } invalid[] = {
            {{"--model-dir", "/tmp/fake"}, "exactly one"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--messages", "/tmp/m"}, "exactly one"},
            {{"--prompt", "x"}, "--model-dir is required"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--max-new", "0"},
             "invalid max-new"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--max-new", "-1"},
             "invalid max-new"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--max-new", "12x"},
             "invalid max-new"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--reasoning-effort", "bogus"},
             "invalid --reasoning-effort"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--no-thinking",
              "--reasoning-effort", "high"},
             "cannot be combined with --no-thinking"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--no-thinking",
              "--thinking-budget", "16"},
             "cannot be combined with --no-thinking"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--thinking-budget", "0"},
             "invalid thinking-budget"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--stop", ""},
             "must not be empty"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--reasoning-stop", ""},
             "must not be empty"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--stop-token-id", "-1"},
             "invalid stop-token-id"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--stop-token-id", "2147483648"},
             "exceeds the token domain"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--stop-token-id", "4294967296"},
             "invalid stop-token-id"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--log-level", "verbose"},
             "invalid log level"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--prefill-chunk", "7"},
             "multiple of 8"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--bogus", "1"},
             "unknown argument"},
            {{"--model-dir"}, "needs a value"},
            {{"--model-dir", "/tmp/fake", "--prompt"}, "needs a value"},
            {{"--model-dir", "/tmp/fake", "--messages"}, "needs a value"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--max-new"}, "needs a value"},
            {{"--model-dir", "/tmp/fake", "--prompt", "x", "--stop-token-id"}, "needs a value"},
        };
        for (const auto& entry : invalid) {
            std::vector<std::string> tail;
            tail.emplace_back("qwengine");
            tail.insert(tail.end(), entry.tail.begin(), entry.tail.end());
            Argv args(tail);
            require(throws_invalid_argument(
                        [&] { (void)cli::parse_options(args.argc(), args.argv()); },
                        entry.needle),
                    "cli invalid option rejected");
        }
    }
}

void test_bench_options() {
    {
        Argv args{"qwengine-bench", "--help"};
        require(bench::parse_args(args.argc(), args.argv()).help_requested,
                "bench --help recognized without model-dir");
    }
    {
        Argv args{"qwengine-bench"};
        require(throws_invalid_argument(
                    [&] { (void)bench::parse_args(args.argc(), args.argv()); },
                    "--model-dir is required"),
                "bench requires model-dir");
    }
    {
        Argv args{"qwengine-bench", "--model-dir", "/tmp/fake"};
        const bench::BenchOptions options = bench::parse_args(args.argc(), args.argv());
        require(!options.help_requested && !options.sample && !options.coding_chat,
                "bench default flags");
        require(options.n_prompt == std::vector<int>{1024}, "bench default prompt list");
        require(options.n_gen == bench::kDefaultNGen &&
                    options.repetitions == bench::kDefaultRepetitions &&
                    options.warmup == bench::kDefaultWarmup,
                "bench default counts");
        require(options.output == bench::OutputFormat::Table, "bench default table output");
        require(options.corpus_path.empty() && options.corpus_root == bench::kDefaultCorpusRoot,
                "bench default corpus");
        require(!options.ctx_explicit && options.engine.max_context == 1297,
                "bench default context from largest test requirement");
        require(!options.temperature.has_value() && !options.top_p.has_value(),
                "bench default sampling unset");
        const auto tests = bench::expand_tests(options);
        require(tests.size() == 1 && tests[0].n_prompt == 1024 && tests[0].n_gen == 256 &&
                    tests[0].label == "pp1024+tg256",
                "bench default test expansion");
        require(tests[0].requested_output_tokens() == 257 && tests[0].required_context() == 1297,
                "bench test token/context requirements");
    }
    {
        Argv args{"qwengine-bench", "--model-dir", "/tmp/fake", "-p2048,4096", "-n0", "-r2",
                  "-ojson"};
        const bench::BenchOptions options = bench::parse_args(args.argc(), args.argv());
        require(options.n_prompt == std::vector<int>{2048, 4096},
                "bench attached -p comma list parsed");
        require(options.n_gen == 0 && options.repetitions == 2, "bench attached -n/-r parsed");
        require(options.output == bench::OutputFormat::Json, "bench attached -o json parsed");
        require(options.engine.max_context == 4113,
                "bench attached options context from largest test");
        require(bench::expand_tests(options).size() == 2, "bench two tests expanded");
    }
    {
        Argv args{"qwengine-bench", "--model-dir", "/tmp/fake", "--ctx", "8192"};
        const bench::BenchOptions options = bench::parse_args(args.argc(), args.argv());
        require(options.ctx_explicit && options.engine.max_context == 8192,
                "bench explicit --ctx parsed");
    }
    {
        Argv args{"qwengine-bench", "--model-dir", "/tmp/fake", "--ctx", "auto"};
        const bench::BenchOptions options = bench::parse_args(args.argc(), args.argv());
        require(options.ctx_explicit && options.engine.max_context == 0,
                "bench --ctx auto parsed");
    }
    {
        Argv args{"qwengine-bench", "--model-dir", "/tmp/fake", "--ctx", "1000"};
        require(throws_invalid_argument(
                    [&] { (void)bench::parse_args(args.argc(), args.argv()); }, "below"),
                "bench --ctx below test requirement rejected");
    }
    {
        Argv args{"qwengine-bench", "--model-dir", "/tmp/fake", "--coding-chat", "--n-gen",
                  "128"};
        const bench::BenchOptions options = bench::parse_args(args.argc(), args.argv());
        require(options.coding_chat && options.n_prompt.empty() && options.n_gen == 128,
                "bench --coding-chat parsed");
        require(options.engine.max_context == 8192, "bench coding-chat minimum context");
        require(bench::expand_tests(options).empty(), "bench coding-chat has no synthetic tests");
    }
    {
        Argv args{"qwengine-bench", "--model-dir", "/tmp/fake", "--coding-chat", "--ctx",
                  "16384"};
        const bench::BenchOptions options = bench::parse_args(args.argc(), args.argv());
        require(options.ctx_explicit && options.engine.max_context == 16384,
                "bench coding-chat honours explicit --ctx");
    }
    {
        Argv args{"qwengine-bench", "--model-dir", "/tmp/fake", "--sample", "--temperature",
                  "0.5", "--top-p", "0.9"};
        const bench::BenchOptions options = bench::parse_args(args.argc(), args.argv());
        require(options.sample && options.temperature.has_value() &&
                    *options.temperature == 0.5F && options.top_p.has_value() &&
                    *options.top_p == 0.9F,
                "bench --sample sampling overrides parsed");
    }
    {
        struct Case {
            std::initializer_list<const char*> tail;
            const char* needle;
        };
        const Case invalid[] = {
            {{"--model-dir", "/tmp/fake", "--n-gen", "abc"}, "invalid n-gen"},
            {{"--model-dir", "/tmp/fake", "--n-gen", "12x"}, "invalid n-gen"},
            {{"--model-dir", "/tmp/fake", "--n-gen", "-1"}, "invalid n-gen"},
            {{"--model-dir", "/tmp/fake", "--repetitions", "0"}, "invalid repetitions"},
            {{"--model-dir", "/tmp/fake", "--repetitions", "-1"}, "invalid repetitions"},
            {{"--model-dir", "/tmp/fake", "--warmup", "-1"}, "invalid warmup"},
            {{"--model-dir", "/tmp/fake", "--n-prompt", "0"}, "invalid n-prompt"},
            {{"--model-dir", "/tmp/fake", "--n-prompt", "1024,abc"}, "invalid n-prompt"},
            {{"--model-dir", "/tmp/fake", "--n-prompt", "1024,"}, "invalid n-prompt"},
            {{"--model-dir", "/tmp/fake", "--n-prompt", "1024,,2048"}, "invalid n-prompt"},
            {{"--model-dir", "/tmp/fake", "-p0"}, "invalid n-prompt"},
            {{"--model-dir", "/tmp/fake", "-p1024x"}, "invalid n-prompt"},
            {{"--model-dir", "/tmp/fake", "--output", "xml"}, "table or json"},
            {{"--model-dir", "/tmp/fake", "--temperature", "0.5"}, "need --sample"},
            {{"--model-dir", "/tmp/fake", "--top-p", "0.9"}, "need --sample"},
            {{"--model-dir", "/tmp/fake", "--temperature", "abc", "--sample"}, ""},
            {{"--model-dir", "/tmp/fake", "--coding-chat", "--n-prompt", "1024"},
             "cannot be combined"},
            {{"--model-dir", "/tmp/fake", "--coding-chat", "--corpus", "/tmp/c"},
             "cannot be combined"},
            {{"--model-dir", "/tmp/fake", "--coding-chat", "--corpus-root", "docs"},
             "cannot be combined"},
            {{"--model-dir", "/tmp/fake", "--bogus"}, "unknown argument"},
            {{"--model-dir"}, "needs a value"},
            {{"--model-dir", "/tmp/fake", "-n"}, "needs a value"},
            {{"--model-dir", "/tmp/fake", "--n-gen"}, "needs a value"},
            {{"--model-dir", "/tmp/fake", "--output"}, "needs a value"},
        };
        for (const auto& entry : invalid) {
            std::vector<std::string> tail;
            tail.emplace_back("qwengine-bench");
            tail.insert(tail.end(), entry.tail.begin(), entry.tail.end());
            Argv args(tail);
            require(throws_invalid_argument(
                        [&] { (void)bench::parse_args(args.argc(), args.argv()); },
                        entry.needle),
                    "bench invalid option rejected");
        }
    }
}

} // namespace

int main()
try {
    std::cout << "[test_cli_options]\n";
    test_numeric_and_enum_parsers();
    test_engine_and_sampling_flags();
    test_validate_engine_options();
    test_serve_options();
    test_cli_options();
    test_bench_options();
    std::cout << "PASS test_cli_options\n";
    return 0;
} catch (const std::exception& exception) {
    std::cerr << "FAIL test_cli_options: " << exception.what() << "\n";
    return 1;
}

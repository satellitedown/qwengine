// Modified for qwengine from cinference:apps/serve/main.cpp @ 383e5db. See NOTICE.
// qwengine changes: spdlog lines instead of the operational log; StartupError → exit code 2.
#include "serve/app_support.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#if !defined(_WIN32)
#include <pthread.h>
#include <signal.h>
#endif

namespace {

std::atomic<qwengine::serve::HttpServer*> g_server{nullptr};

#if defined(_WIN32)
// Windows delivers CRT signal handlers on a dedicated thread, so stopping the server is safe.
void handle_signal(int) {
    qwengine::serve::HttpServer* server = g_server.load();
    if (server != nullptr) { server->stop(); }
}
#else
// Handles SIGINT/SIGTERM synchronously for the whole process lifetime. Before the server is
// ready there is nothing to stop, so a stop signal exits immediately as Ctrl-C did before the
// sigwait thread existed instead of staying pending through model loading and warmup.
class SignalWaiter {
public:
    explicit SignalWaiter(const sigset_t& signals) : signals_(signals), thread_([this] {
        for (;;) {
            int signal_number = 0;
            if (sigwait(&signals_, &signal_number) != 0) continue;
            if (stopping_.load()) break;
            if (auto* active = g_server.load()) {
                active->stop();
            } else {
                std::_Exit(128 + signal_number);
            }
        }
    }) {}

    // Idempotent; must complete while the HttpServer is still alive.
    void shutdown() {
        if (!thread_.joinable()) return;
        stopping_.store(true);
        pthread_kill(thread_.native_handle(), SIGTERM);
        thread_.join();
    }

    ~SignalWaiter() { shutdown(); }

    SignalWaiter(const SignalWaiter&)            = delete;
    SignalWaiter& operator=(const SignalWaiter&) = delete;

private:
    sigset_t signals_;
    std::atomic<bool> stopping_{false};
    std::thread thread_;
};

// Clears g_server and joins the signal waiter before the scope's HttpServer is destroyed.
class SignalHandoff {
public:
    explicit SignalHandoff(SignalWaiter& waiter) : waiter_(waiter) {}
    ~SignalHandoff() {
        g_server.store(nullptr);
        waiter_.shutdown();
    }
    SignalHandoff(const SignalHandoff&)            = delete;
    SignalHandoff& operator=(const SignalHandoff&) = delete;

private:
    SignalWaiter& waiter_;
};
#endif

} // namespace

int main(int argc, char** argv) {
#if !defined(_WIN32)
    // Block SIGINT/SIGTERM in every thread and handle them synchronously in a dedicated sigwait
    // thread: HttpServer::stop() takes locks and is not async-signal-safe.
    sigset_t stop_signals;
    sigemptyset(&stop_signals);
    sigaddset(&stop_signals, SIGINT);
    sigaddset(&stop_signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &stop_signals, nullptr);
    SignalWaiter signal_waiter(stop_signals);
#endif
    qwengine::serve::ServeOptions options;
    try {
        options = qwengine::serve::parse_serve_options(argc, argv);
    } catch (const std::exception& exception) {
        std::cerr << "qwengine-serve: " << exception.what() << '\n';
        std::cerr << qwengine::serve::serve_usage_text(argv[0]);
        return 1;
    }
    if (options.help_requested) {
        std::cout << qwengine::serve::serve_usage_text(argv[0]);
        return 0;
    }
    const auto logger = qwengine::serve::make_logger("qwengine-serve", options.log_level);

    try {
        qwengine::serve::HttpServer server(options, logger);
#if !defined(_WIN32)
        SignalHandoff signal_handoff(signal_waiter);
#endif
        if (!server.bind()) {
            logger->error("cannot bind {}:{}", options.host, options.port);
            return 1;
        }

        qwengine::serve::GenerationService service(options);
        const qwengine::LoadSummary load       = service.load_summary();
        const qwengine::MemorySummary memory   = service.memory_summary();
        constexpr double kGiB = double(1ull << 30);
        logger->info("engine ready: {} ({:.1f} s), VRAM {:.2f} GiB weights + {:.2f} GiB state/ws",
                     load.model_name, load.load_seconds,
                     double(memory.dense_weight_bytes + memory.expert_weight_bytes) / kGiB,
                     double(memory.state_bytes + memory.workspace_bytes) / kGiB);

        using Clock          = std::chrono::steady_clock;
        const auto warmup_t0 = Clock::now();
        service.warmup();
        logger->info("warmup {:.2f} s",
                     std::chrono::duration<double>(Clock::now() - warmup_t0).count());
        server.attach(service);

        g_server.store(&server);
#if defined(_WIN32)
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);
#endif
        if (!options.api_key.empty()) logger->info("bearer API key required");

        bool ok = server.listen();
#if defined(_WIN32)
        g_server.store(nullptr);
#endif
        if (!ok) {
            logger->error("listen failed on {}:{}", options.host, options.port);
            return 1;
        }
        logger->info("server stopped");
        return 0;
    } catch (const qwengine::StartupError& error) {
        g_server.store(nullptr);
        logger->critical("startup failed: {}", error.what());
        return error.exit_code();
    } catch (const std::exception& exception) {
        g_server.store(nullptr);
        logger->critical("{}", exception.what());
        return 1;
    }
}

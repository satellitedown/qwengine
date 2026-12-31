// Host tests for the engine-independent HTTP/SSE helpers: error body formatting, unrendered
// payload-limit errors, request-id/CORS helpers, bearer credential matching, JSON body parsing,
// SSE transport cancellation/heartbeats, and exception rendering.
#include "serve/anthropic_messages.h"
#include "serve/http_transport.h"
#include "serve/openai_common.h"
#include "serve/request_validation.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwengine::serve;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

template <class Fn>
bool throws_invalid_argument(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
    }
    return false;
}

nlohmann::json parse_body(const httplib::Response& response) {
    require(!response.body.empty(), "response body is not empty");
    return nlohmann::json::parse(response.body);
}

bool json_content_type(const httplib::Response& response) {
    return response.get_header_value("Content-Type") == "application/json";
}

ApiError make_error(int status, std::string type, std::string message, std::string param = {},
                    std::string code = {}) {
    ApiError error;
    error.status  = status;
    error.type    = std::move(type);
    error.message = std::move(message);
    error.param   = std::move(param);
    error.code    = std::move(code);
    return error;
}

void test_openai_error_bodies() {
    {
        httplib::Response response;
        write_openai_error(response,
                           make_error(404, "invalid_request_error", "model 'x' not found", "",
                                      "model_not_found"));
        require(response.status == 404, "write_openai_error sets status");
        require(json_content_type(response), "write_openai_error sets JSON content type");
        const auto body = parse_body(response);
        require(body.at("error").at("message") == "model 'x' not found",
                "error message rendered");
        require(body.at("error").at("type") == "invalid_request_error", "error type rendered");
        require(body.at("error").at("code") == "model_not_found", "error code rendered");
        require(body.at("error").at("param").is_null(), "absent param renders as null");
    }
    {
        httplib::Response response;
        write_openai_error(response, make_error(400, "invalid_request_error", "bad", "model",
                                                "bad_request"));
        const auto body = parse_body(response);
        require(response.status == 400, "400 status set");
        require(body.at("error").at("param") == "model", "param rendered when present");
        require(body.at("error").at("code") == "bad_request", "code rendered when present");
    }
}

void test_error_bodies_invalid_utf8() {
    const std::string invalid = std::string("model '") + static_cast<char>(0xFF) + "' not found";
    {
        httplib::Response response;
        write_openai_error(response,
                           make_error(404, "invalid_request_error", invalid, "model",
                                      "model_not_found"));
        const auto body = parse_body(response);
        require(body.at("error").at("message").get<std::string>().find("not found") !=
                    std::string::npos,
                "OpenAI error body renders invalid UTF-8 without throwing");
    }
    {
        const std::string body = make_anthropic_error_body(
            make_error(400, "invalid_request_error", invalid));
        const auto parsed = nlohmann::json::parse(body);
        require(parsed.at("error").at("message").get<std::string>().find("not found") !=
                    std::string::npos,
                "Anthropic error body renders invalid UTF-8 without throwing");
    }
}

void test_anthropic_error_bodies() {
    const auto body_for_status = [](int status) {
        httplib::Response response;
        response.status = status;
        response.set_content(make_anthropic_error_body(
                                 make_error(status, "invalid_request_error", "message")),
                             "application/json");
        return parse_body(response);
    };
    {
        const auto body = body_for_status(413);
        require(body.at("type") == "error", "anthropic body top-level type");
        require(body.at("error").at("type") == "invalid_request_error",
                "anthropic 413 error type");
        require(body.at("error").at("message") == "message", "anthropic error message");
    }
    require(body_for_status(401).at("error").at("type") == "authentication_error",
            "anthropic 401 error type");
    require(body_for_status(404).at("error").at("type") == "not_found_error",
            "anthropic 404 error type");
    require(body_for_status(429).at("error").at("type") == "rate_limit_error",
            "anthropic 429 error type");
    require(body_for_status(503).at("error").at("type") == "overloaded_error",
            "anthropic 503 error type");
    require(body_for_status(500).at("error").at("type") == "api_error",
            "anthropic 500 error type");

    const std::string event = AnthropicStream::error_event(
        make_error(500, "internal_error", "internal server error"));
    require(event.rfind("event: error\ndata: ", 0) == 0, "anthropic error event framing");
    require(event.find("internal server error") != std::string::npos,
            "anthropic error event contains message");
}

void test_request_id_and_cors_helpers() {
    {
        httplib::Request request;
        request.path = "/v1/models";
        httplib::Response response;
        ensure_openai_request_id(request, response);
        require(response.get_header_value_count("x-request-id") == 1,
                "request id added for /v1/ paths");
        require(!response.get_header_value("x-request-id").empty(), "request id is non-empty");
        const std::string assigned = response.get_header_value("x-request-id");
        ensure_openai_request_id(request, response);
        require(response.get_header_value_count("x-request-id") == 1 &&
                    response.get_header_value("x-request-id") == assigned,
                "existing request id preserved");
    }
    {
        httplib::Request request;
        request.path = "/health";
        httplib::Response response;
        ensure_openai_request_id(request, response);
        require(!response.has_header("x-request-id"), "request id not added outside /v1/");
    }
    {
        httplib::Request request;
        request.path = "/v1/chat/completions";
        httplib::Response response;
        response.set_header("x-request-id", "preassigned");
        ensure_openai_request_id(request, response);
        require(response.get_header_value("x-request-id") == "preassigned",
                "preassigned request id kept");
    }
    {
        httplib::Request request;
        request.set_header("Access-Control-Request-Headers",
                           "authorization, content-type, x-custom");
        httplib::Response response;
        response.set_header("Access-Control-Allow-Headers", "Authorization, Content-Type");
        answer_cors_preflight(request, response);
        require(response.status == 204, "CORS preflight answers 204");
        require(response.get_header_value_count("Access-Control-Allow-Headers") == 1,
                "CORS preflight keeps one Allow-Headers header");
        require(response.get_header_value("Access-Control-Allow-Headers") ==
                    "authorization, content-type, x-custom",
                "CORS preflight mirrors requested headers");
    }
    {
        httplib::Request request;
        httplib::Response response;
        response.set_header("Access-Control-Allow-Headers", "Authorization, Content-Type");
        answer_cors_preflight(request, response);
        require(response.status == 204, "CORS preflight without requested headers answers 204");
        require(response.get_header_value("Access-Control-Allow-Headers") ==
                    "Authorization, Content-Type",
                "CORS preflight keeps default headers");
    }
}

void test_unrendered_http_errors() {
    const std::size_t limit = 64ULL << 20;
    {
        httplib::Request request;
        request.method = "POST";
        request.path   = "/v1/chat/completions";
        httplib::Response response;
        response.status = 413;
        const auto handled = handle_unrendered_http_error(limit, request, response);
        require(handled == httplib::Server::HandlerResponse::Handled,
                "empty 413 handled on OpenAI path");
        require(response.status == 413 && json_content_type(response),
                "OpenAI 413 status and content type");
        const auto body = parse_body(response);
        require(body.at("error").at("code") == "request_too_large",
                "OpenAI 413 error code");
        require(body.at("error").at("type") == "invalid_request_error",
                "OpenAI 413 error type");
        require(body.at("error").at("message").get<std::string>().find(std::to_string(limit)) !=
                    std::string::npos,
                "OpenAI 413 message includes configured limit");
        require(response.get_header_value_count("x-request-id") == 1,
                "OpenAI 413 response has request id");
    }
    {
        httplib::Request request;
        request.method = "POST";
        request.path   = "/v1/messages";
        httplib::Response response;
        response.status = 413;
        const auto handled = handle_unrendered_http_error(limit, request, response);
        require(handled == httplib::Server::HandlerResponse::Handled,
                "empty 413 handled on Anthropic path");
        require(response.status == 413 && json_content_type(response),
                "Anthropic 413 status and content type");
        const auto body = parse_body(response);
        require(body.at("type") == "error", "Anthropic 413 error envelope");
        require(body.at("error").at("type") == "invalid_request_error",
                "Anthropic 413 error type");
        require(body.at("error").at("message").get<std::string>().find(std::to_string(limit)) !=
                    std::string::npos,
                "Anthropic 413 message includes configured limit");
        require(response.get_header_value_count("x-request-id") == 1,
                "Anthropic 413 response has request id");
    }
    {
        httplib::Request request;
        request.path = "/v1/messages/count_tokens";
        httplib::Response response;
        response.status = 413;
        require(handle_unrendered_http_error(limit, request, response) ==
                    httplib::Server::HandlerResponse::Handled,
                "Anthropic nested route gets Anthropic 413 format");
        const auto body = parse_body(response);
        require(body.at("type") == "error" && body.contains("error"),
                "nested Anthropic 413 body format");
    }
    {
        httplib::Request request;
        request.path = "/v1/chat/completions";
        httplib::Response response;
        response.status = 413;
        response.set_content("{\"authored\":true}", "application/json");
        const auto handled = handle_unrendered_http_error(limit, request, response);
        require(handled == httplib::Server::HandlerResponse::Unhandled,
                "application-authored 413 left untouched");
        require(response.body == "{\"authored\":true}",
                "application-authored 413 body preserved");
        require(response.get_header_value_count("x-request-id") == 1,
                "request id still added before unhandled return");
    }
    {
        httplib::Request request;
        request.path = "/v1/chat/completions";
        httplib::Response response;
        response.status = 404;
        require(handle_unrendered_http_error(limit, request, response) ==
                    httplib::Server::HandlerResponse::Unhandled,
                "non-413 empty error left untouched");
        require(response.status == 404 && response.body.empty(),
                "non-413 response body remains empty");
    }
    {
        httplib::Request request;
        request.path = "/other";
        httplib::Response response;
        response.status = 413;
        require(handle_unrendered_http_error(limit, request, response) ==
                    httplib::Server::HandlerResponse::Handled,
                "non-/v1/ empty 413 handled");
        require(!response.has_header("x-request-id"), "non-/v1/ 413 gets no request id");
        const auto body = parse_body(response);
        require(body.at("error").at("code") == "request_too_large",
                "non-/v1/ 413 uses OpenAI error format");
    }
    {
        httplib::Request request;
        request.path = "/v1/chat/completions";
        httplib::Response response;
        response.status = 413;
        response.set_header("x-request-id", "fixed");
        require(handle_unrendered_http_error(limit, request, response) ==
                    httplib::Server::HandlerResponse::Handled,
                "413 with existing request id handled");
        require(response.get_header_value_count("x-request-id") == 1 &&
                    response.get_header_value("x-request-id") == "fixed",
                "existing request id preserved on 413");
    }
}

void test_bearer_credentials() {
    require(matches_bearer_credential("Bearer secret", "secret"), "exact bearer credential");
    require(matches_bearer_credential("bearer secret", "secret"),
            "case-insensitive bearer scheme");
    require(matches_bearer_credential("  Bearer \t secret  ", "secret"),
            "surrounding whitespace ignored");
    require(matches_bearer_credential("Bearer\tsecret", "secret"), "tab separator accepted");
    require(!matches_bearer_credential("Bearer wrong", "secret"), "wrong credential rejected");
    require(!matches_bearer_credential("Basic secret", "secret"), "non-bearer scheme rejected");
    require(!matches_bearer_credential("secret", "secret"), "missing scheme rejected");
    require(!matches_bearer_credential("Bearer", "secret"), "missing credential rejected");
    require(!matches_bearer_credential("Bearer ", "secret"), "empty credential rejected");
    require(!matches_bearer_credential("Bearer secret extra", "secret"),
            "trailing credential text rejected");
    require(!matches_bearer_credential("Bear secret", "secret"), "short scheme rejected");
    require(!matches_bearer_credential("Bearer secret", ""), "empty API key rejects all");
    require(!matches_bearer_credential("", "secret"), "empty header rejected");
}

void test_json_body_and_disconnect() {
    {
        httplib::Request request;
        request.body = R"({"a":1,"nested":{"b":"x"}})";
        const RequestJson json = parse_json_body(request);
        require(json.at("a") == 1 && json.at("nested").at("b") == "x",
                "valid request body parsed");
    }
    {
        httplib::Request request;
        request.body = "{";
        bool threw   = false;
        try {
            (void)parse_json_body(request);
        } catch (const ApiException& exception) {
            threw = true;
            require(exception.error().status == 400, "invalid JSON maps to 400");
            require(exception.error().type == "invalid_request_error",
                    "invalid JSON error type");
            require(exception.error().message == "request body is not valid JSON",
                    "invalid JSON error message");
            httplib::Response response;
            write_openai_error(response, exception.error());
            require(response.status == 400 && json_content_type(response),
                    "invalid JSON response is JSON");
            const auto body = parse_body(response);
            require(body.at("error").at("message") == "request body is not valid JSON",
                    "invalid JSON response body rendered");
        }
        require(threw, "malformed JSON body rejected");
    }
    {
        httplib::Request request;
        request.body = "";
        bool threw   = false;
        try {
            (void)parse_json_body(request);
        } catch (const ApiException&) { threw = true; }
        require(threw, "empty request body rejected");
    }
    {
        httplib::Request request;
        request.is_connection_closed = [] { return false; };
        require(!client_disconnected(request), "client_disconnected forwards false");
        request.is_connection_closed = [] { return true; };
        require(client_disconnected(request), "client_disconnected forwards true");
    }
}

void test_sse_response_helpers() {
    httplib::Response response;
    response.status = 202;
    response.set_content("{\"ok\":true}", "application/json");
    set_owned_json_content(response, "{\"ok\":true}", nullptr);
    require(response.status == 202, "set_owned_json_content keeps status");
    require(json_content_type(response), "set_owned_json_content sets JSON content type");
    require(response.body == "{\"ok\":true}", "set_owned_json_content sets body");

    httplib::Response sse;
    prepare_sse_response(sse);
    require(sse.get_header_value("Cache-Control") == "no-cache",
            "SSE response disables caching");
    require(sse.get_header_value("X-Accel-Buffering") == "no",
            "SSE response disables proxy buffering");
}

struct SinkCapture {
    std::string data;
    bool writable   = true;
    bool fail_write = false;
    httplib::DataSink sink;

    SinkCapture() {
        sink.write = [this](const char* bytes, std::size_t length) {
            if (fail_write) return false;
            data.append(bytes, length);
            return true;
        };
        sink.is_writable = [this] { return writable; };
    }
};

std::size_t count_occurrences(const std::string& text, std::string_view needle) {
    std::size_t count = 0;
    std::size_t pos   = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

void test_sse_transport() {
    using Clock = SseTransport::Clock;
    const Clock::time_point start = Clock::now();

    {
        SinkCapture capture;
        std::atomic<bool> cancelled{false};
        require(throws_invalid_argument([&] {
                    SseTransport transport(capture.sink, cancelled,
                                           std::chrono::milliseconds(0), start);
                }),
                "zero heartbeat interval rejected");
        require(throws_invalid_argument([&] {
                    SseTransport transport(capture.sink, cancelled,
                                           std::chrono::milliseconds(-5), start);
                }),
                "negative heartbeat interval rejected");
    }
    {
        SinkCapture capture;
        std::atomic<bool> cancelled{false};
        SseTransport transport(capture.sink, cancelled, std::chrono::milliseconds(100), start);
        transport.write("event: a\ndata: 1\n\n", start);
        require(capture.data == "event: a\ndata: 1\n\n", "SSE write sends bytes");
        capture.data.clear();
        transport.write(std::vector<std::string>{"one", "two"}, start);
        require(capture.data == "onetwo", "SSE write(vector) sends items in order");
    }
    {
        SinkCapture capture;
        std::atomic<bool> cancelled{false};
        SseTransport transport(capture.sink, cancelled, std::chrono::milliseconds(100), start);
        capture.fail_write = true;
        bool disconnected  = false;
        try {
            transport.write("data: x\n\n", start);
        } catch (const ClientDisconnected&) { disconnected = true; }
        require(disconnected, "failed SSE write throws ClientDisconnected");
        require(cancelled.load(std::memory_order_acquire),
                "failed SSE write marks the stream cancelled");
        require(capture.data.empty(), "failed SSE write leaves no captured data");
    }
    {
        SinkCapture capture;
        std::atomic<bool> cancelled{true};
        SseTransport transport(capture.sink, cancelled, std::chrono::milliseconds(100), start);
        bool disconnected = false;
        try {
            transport.write("data: x\n\n", start);
        } catch (const ClientDisconnected&) { disconnected = true; }
        require(disconnected, "cancelled SSE stream rejects writes");
        require(capture.data.empty(), "cancelled SSE stream writes nothing");
        require(transport.poll(start), "poll reports already-cancelled stream");
    }
    {
        SinkCapture capture;
        std::atomic<bool> cancelled{false};
        SseTransport transport(capture.sink, cancelled, std::chrono::milliseconds(100), start);
        require(!transport.poll(start + std::chrono::milliseconds(50)),
                "poll before heartbeat interval is quiet");
        require(capture.data.empty(), "no heartbeat before interval");
        require(!transport.poll(start + std::chrono::milliseconds(100)),
                "heartbeat poll does not report cancellation");
        require(capture.data == ": keep-alive\n\n", "heartbeat comment written at interval");
        require(!transport.poll(start + std::chrono::milliseconds(150)),
                "second poll before next interval is quiet");
        require(count_occurrences(capture.data, ": keep-alive\n\n") == 1,
                "heartbeat interval resets after write");
        require(!transport.poll(start + std::chrono::milliseconds(250)),
                "second heartbeat written after another interval");
        require(count_occurrences(capture.data, ": keep-alive\n\n") == 2,
                "second heartbeat counted");
        capture.writable = false;
        require(transport.poll(start + std::chrono::milliseconds(300)),
                "unwritable sink marks stream cancelled");
        require(cancelled.load(std::memory_order_acquire),
                "unwritable sink marks cancellation flag");
        require(count_occurrences(capture.data, ": keep-alive\n\n") == 2,
                "unwritable sink suppresses further heartbeat writes");
    }
    {
        SinkCapture capture;
        capture.fail_write = true;
        std::atomic<bool> cancelled{false};
        SseTransport transport(capture.sink, cancelled, std::chrono::milliseconds(100), start);
        require(transport.poll(start + std::chrono::milliseconds(200)),
                "failed heartbeat write reports cancellation");
        require(cancelled.load(std::memory_order_acquire),
                "failed heartbeat write marks cancellation flag");
    }
}

void test_render_and_write() {
    const auto start = SseTransport::Clock::now();
    {
        SinkCapture capture;
        std::atomic<bool> cancelled{false};
        SseTransport transport(capture.sink, cancelled, std::chrono::milliseconds(100), start);
        render_and_write(transport, [] { return std::string("data: ok\n\n"); });
        require(capture.data == "data: ok\n\n", "render_and_write writes string payload");
        capture.data.clear();
        render_and_write(transport,
                         [] { return std::vector<std::string>{"a", "b"}; });
        require(capture.data == "ab", "render_and_write writes vector payload");
    }
    {
        SinkCapture capture;
        std::atomic<bool> cancelled{false};
        SseTransport transport(capture.sink, cancelled, std::chrono::milliseconds(100), start);
        bool disconnected = false;
        bool wrapped      = false;
        try {
            render_and_write(transport, []() -> std::string { throw ClientDisconnected(); });
        } catch (const ClientDisconnected&) { disconnected = true; }
        catch (const ResponseRenderFailure&) { wrapped = true; }
        require(disconnected && !wrapped, "ClientDisconnected passes through render_and_write");
    }
    {
        SinkCapture capture;
        std::atomic<bool> cancelled{false};
        SseTransport transport(capture.sink, cancelled, std::chrono::milliseconds(100), start);
        bool matched = false;
        try {
            render_and_write(transport,
                             []() -> std::string { throw ResponseRenderFailure("render bug"); });
        } catch (const ResponseRenderFailure& exception) {
            matched = std::string_view(exception.what()) == "render bug";
        }
        require(matched, "ResponseRenderFailure passes through render_and_write");
    }
    {
        SinkCapture capture;
        std::atomic<bool> cancelled{false};
        SseTransport transport(capture.sink, cancelled, std::chrono::milliseconds(100), start);
        bool wrapped = false;
        std::string what;
        try {
            render_and_write(transport,
                             []() -> std::string { throw std::runtime_error("secret detail"); });
        } catch (const ResponseRenderFailure& exception) {
            wrapped = true;
            what    = exception.what();
        }
        require(wrapped && what == "secret detail",
                "std::exception render failure is wrapped with its message");
        require(capture.data.empty(), "failed render writes no exception text to the sink");
    }
    {
        SinkCapture capture;
        capture.fail_write = true;
        std::atomic<bool> cancelled{false};
        SseTransport transport(capture.sink, cancelled, std::chrono::milliseconds(100), start);
        bool disconnected = false;
        try {
            render_and_write(transport, [] { return std::string("data: ok\n\n"); });
        } catch (const ClientDisconnected&) { disconnected = true; }
        require(disconnected, "render_and_write forwards write-side disconnect");
        require(cancelled.load(std::memory_order_acquire),
                "render_and_write write-side disconnect cancels stream");
    }
}

} // namespace

int main()
try {
    std::cout << "[test_http_server]\n";
    test_openai_error_bodies();
    test_error_bodies_invalid_utf8();
    test_anthropic_error_bodies();
    test_request_id_and_cors_helpers();
    test_unrendered_http_errors();
    test_bearer_credentials();
    test_json_body_and_disconnect();
    test_sse_response_helpers();
    test_sse_transport();
    test_render_and_write();
    std::cout << "PASS test_http_server\n";
    return 0;
} catch (const std::exception& exception) {
    std::cerr << "FAIL test_http_server: " << exception.what() << "\n";
    return 1;
}

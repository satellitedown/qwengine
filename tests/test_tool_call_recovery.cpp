// Host unit tests for Qwen tool-call parser recovery on omitted </tool_call> tags,
// fail-closed boundaries on trailing text/truncation, and OutputSession EOS vs length handling.
#include "qwengine/types.h"
#include "serve/anthropic_messages.h"
#include "serve/openai_chat.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/tool_call_parser.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace qwengine;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

std::filesystem::path fixture_root() {
#ifdef QWENGINE_TEST_FIXTURES_DIR
    {
        const std::filesystem::path configured = QWENGINE_TEST_FIXTURES_DIR;
        std::error_code ec;
        if (std::filesystem::is_directory(configured, ec)) return configured;
    }
#endif
    if (const char* env = std::getenv("QWENGINE_TEST_FIXTURES_DIR");
        env != nullptr && env[0] != '\0') {
        const std::filesystem::path configured(env);
        std::error_code ec;
        if (std::filesystem::is_directory(configured, ec)) return configured;
    }
    std::error_code ec;
    const std::filesystem::path beside_source =
        std::filesystem::path(__FILE__).parent_path() / "fixtures";
    if (std::filesystem::is_directory(beside_source, ec)) return beside_source;
    std::filesystem::path dir = std::filesystem::current_path(ec);
    while (!ec && !dir.empty()) {
        if (std::filesystem::is_directory(dir / "tests" / "fixtures", ec)) {
            return dir / "tests" / "fixtures";
        }
        const std::filesystem::path parent = dir.parent_path();
        if (parent == dir) break;
        dir = parent;
    }
    require(false, "test fixtures directory not found (set QWENGINE_TEST_FIXTURES_DIR)");
    return {};
}

std::filesystem::path fixture_path(const std::filesystem::path& relative) {
    return fixture_root() / relative;
}

void test_tool_call_parser_unclosed_recovery() {
    const std::vector<std::string> tools{
        R"({"type":"function","function":{"name":"grep","parameters":{"type":"object","properties":{"pattern":{"type":"string"},"include":{"type":"string"}},"required":["pattern"]}}})",
        R"({"type":"function","function":{"name":"plan_steps","parameters":{"type":"object","properties":{"steps":{"type":"array"},"requirements":{"type":"array"}},"required":["steps"]}}})",
        R"({"type":"function","function":{"name":"ask_user","parameters":{"type":"object","properties":{"question":{"type":"string"}},"required":["question"]}}})"};
    auto contract = text::build_tool_call_output_contract(tools, true);
    require(contract != nullptr, "tool contract built");

    const auto make_block = [](const std::string& pattern) {
        return "<tool_call>\n<function=grep>\n<parameter=pattern>\n" + pattern +
               "\n</parameter>\n<parameter=include>\n*.py\n</parameter>\n</function>\n</tool_call>";
    };

    const auto run_stream = [&](const std::string& text, std::size_t chunk_size,
                                bool allow_unclosed_eof = true) {
        text::ToolCallOutputDecoder decoder(contract, 64);
        std::string streamed;
        for (std::size_t off = 0; off < text.size(); off += chunk_size) {
            streamed += decoder.feed(std::string_view(text).substr(off, chunk_size));
        }
        auto terminal = decoder.finish(allow_unclosed_eof);
        streamed += terminal.content;
        return std::pair<std::string, text::ToolCallOutputDecoder::Terminal>{
            std::move(streamed), std::move(terminal)};
    };

    // 1. Missing closing </tool_call> at EOF after a complete </function> (single string param).
    {
        const std::string text =
            "<tool_call>\n<function=ask_user>\n<parameter=question>\n"
            "Should I type two spaces?\n</parameter>\n</function>";
        const auto out = text::parse_qwen_tool_call_output(text, 64, *contract);
        require(out.is_tool_call_response && out.tool_calls.size() == 1,
                "missing </tool_call> at EOF parses ask_user call");
        require(out.content.empty() && out.tool_calls[0].name == "ask_user",
                "missing </tool_call> at EOF name and empty content");
        require(nlohmann::json::parse(out.tool_calls[0].arguments_json).at("question") ==
                    "Should I type two spaces?",
                "missing </tool_call> at EOF argument preserved");
        for (std::size_t chunk : {std::size_t{1}, std::size_t{3}, std::size_t{7}, text.size()}) {
            auto [streamed, term] = run_stream(text, chunk);
            require(streamed.empty() && term.tool_calls.size() == 1 &&
                        term.tool_calls[0].name == "ask_user",
                    "streaming missing </tool_call> at EOF emits structured call without raw XML");
        }
    }

    // 2. Missing closing </tool_call> at EOF with multi-parameter JSON array normalization and
    //    OpenAI SSE/JSON wire-format verification.
    {
        const std::string text =
            "<tool_call>\n<function=plan_steps>\n<parameter=steps>\n"
            R"([{"id": "type_and_verify", "description": "Run check and print marker.", "mode": "verify"}])"
            "\n</parameter>\n<parameter=requirements>\n"
            R"(["Confirm marker printed on its own line."])"
            "\n</parameter>\n</function>";
        const auto out = text::parse_qwen_tool_call_output(text, 64, *contract);
        require(out.is_tool_call_response && out.tool_calls.size() == 1,
                "missing </tool_call> at EOF parses plan_steps");
        require(out.diagnostics.schema_mismatch_arguments == 0 &&
                    out.diagnostics.fallback_reason == ToolCallParseFallbackReason::None,
                "missing </tool_call> at EOF clean diagnostics");
        const auto args = nlohmann::json::parse(out.tool_calls[0].arguments_json);
        require(args.at("steps").is_array() && args.at("steps").size() == 1 &&
                    args.at("steps")[0].at("id") == "type_and_verify",
                "plan_steps steps array parsed");
        require(args.at("requirements").is_array() && args.at("requirements").size() == 1,
                "plan_steps requirements array parsed");
        for (std::size_t chunk : {std::size_t{1}, std::size_t{5}, std::size_t{17}, text.size()}) {
            auto [streamed, term] = run_stream(text, chunk);
            require(streamed.empty() && term.tool_calls.size() == 1 &&
                        term.tool_calls[0].arguments_json == out.tool_calls[0].arguments_json,
                    "streaming plan_steps matches non-streaming across chunk splits");
        }

        serve::GenerationOutcome outcome;
        outcome.text          = out.content;
        outcome.tool_calls    = out.tool_calls;
        outcome.finish_reason = FinishReason::StopToken;
        const auto id = serve::make_openai_chat_response_identity("qwen4");

        const auto nonstream =
            nlohmann::json::parse(serve::make_chat_completion_response(id, outcome));
        require(nonstream.at("choices")[0].at("finish_reason") == "tool_calls",
                "non-streaming finish_reason=tool_calls");
        require(nonstream.at("choices")[0].at("message").at("content").is_null(),
                "non-streaming content is null when only tool_calls present");
        require(nonstream.at("choices")[0].at("message").at("tool_calls").size() == 1 &&
                    nonstream.at("choices")[0].at("message").at("tool_calls")[0]
                            .at("function")
                            .at("name") == "plan_steps",
                "non-streaming structured plan_steps tool_call");

        serve::OpenAIChatStream stream(id, /*include_usage=*/true, /*timings=*/false,
                                       /*progress=*/false);
        std::vector<std::string> sse_events;
        sse_events.push_back(stream.start());
        for (const auto& ev : stream.finish(outcome)) { sse_events.push_back(ev); }
        bool saw_tool_delta = false;
        bool saw_tool_fin   = false;
        for (const auto& ev : sse_events) {
            if (ev.rfind("data: {", 0) != 0) continue;
            const auto j = nlohmann::json::parse(ev.substr(6));
            if (j.at("choices").empty()) continue;
            const auto& ch = j.at("choices")[0];
            const auto& d  = ch.at("delta");
            if (d.contains("content") && d.at("content").is_string()) {
                require(d.at("content").get<std::string>().empty(),
                        "streaming SSE emits no raw XML content delta");
            }
            if (d.contains("tool_calls")) {
                saw_tool_delta = d.at("tool_calls").size() == 1 &&
                                 d.at("tool_calls")[0].at("function").at("name") == "plan_steps";
            }
            if (ch.at("finish_reason") == "tool_calls") { saw_tool_fin = true; }
        }
        require(saw_tool_delta && saw_tool_fin,
                "streaming SSE emits structured tool_calls delta and finish_reason=tool_calls");
    }

    // 3. Prefix prose before a call with missing </tool_call> stays in content in both modes.
    {
        const std::string text =
            "Planning now.\n\n<tool_call>\n<function=ask_user>\n<parameter=question>\n"
            "Which window?\n</parameter>\n</function>";
        const auto out = text::parse_qwen_tool_call_output(text, 64, *contract);
        require(out.is_tool_call_response && out.content == "Planning now." &&
                    out.tool_calls.size() == 1,
                "prefix prose preserved when </tool_call> omitted");
        for (std::size_t chunk : {std::size_t{1}, std::size_t{4}, text.size()}) {
            auto [streamed, term] = run_stream(text, chunk);
            require(streamed == "Planning now." && term.tool_calls.size() == 1,
                    "streaming prefix prose preserved when </tool_call> omitted");
        }
    }

    // 4. Parallel calls where intermediate blocks omit </tool_call> before the next <tool_call>,
    //    with or without a final </tool_call>.
    {
        const std::string text =
            "<tool_call>\n<function=ask_user>\n<parameter=question>\nQ1\n</parameter>\n</function> "
            "<tool_call>\n<function=ask_user>\n<parameter=question>\nQ2\n</parameter>\n</function> "
            "</tool_call>";
        const auto out = text::parse_qwen_tool_call_output(text, 64, *contract);
        require(out.is_tool_call_response && out.tool_calls.size() == 2,
                "parallel calls with omitted intermediate </tool_call>");
        require(nlohmann::json::parse(out.tool_calls[0].arguments_json).at("question") == "Q1" &&
                    nlohmann::json::parse(out.tool_calls[1].arguments_json).at("question") == "Q2",
                "parallel omitted intermediate </tool_call> order preserved");

        const std::string both_unclosed =
            "<tool_call>\n<function=ask_user>\n<parameter=question>\nQ1\n</parameter>\n</function>\n"
            "<tool_call>\n<function=plan_steps>\n<parameter=steps>\n"
            R"([{"id":"s1"}])"
            "\n</parameter>\n</function>";
        const auto out2 = text::parse_qwen_tool_call_output(both_unclosed, 64, *contract);
        require(out2.is_tool_call_response && out2.tool_calls.size() == 2 &&
                    out2.tool_calls[0].name == "ask_user" &&
                    out2.tool_calls[1].name == "plan_steps",
                "parallel calls with both </tool_call> omitted");
    }

    // 5. Missing </tool_call> followed by stray <think></think> before the next <tool_call>.
    {
        const std::string text =
            "<tool_call>\n<function=ask_user>\n<parameter=question>\nQ1\n</parameter>\n</function> "
            "<think></think><tool_call>\n<function=plan_steps>\n<parameter=steps>\n"
            R"([{"id":"s1"}])"
            "\n</parameter>\n</function>\n</tool_call>";
        const auto out = text::parse_qwen_tool_call_output(text, 64, *contract);
        require(out.is_tool_call_response && out.tool_calls.size() == 2 &&
                    out.tool_calls[0].name == "ask_user" &&
                    out.tool_calls[1].name == "plan_steps",
                "missing </tool_call> across stray <think></think> inter-block tag");
    }

    // 6. Doubled <tool_call><tool_call> opening tag before <function=...>.
    {
        const std::string text =
            "Running.\n<tool_call>\n<tool_call>\n<function=ask_user>\n<parameter=question>\n"
            "Q1\n</parameter>\n</function>\n</tool_call>";
        const auto out = text::parse_qwen_tool_call_output(text, 64, *contract);
        require(out.is_tool_call_response && out.content == "Running." &&
                    out.tool_calls.size() == 1 && out.tool_calls[0].name == "ask_user",
                "doubled <tool_call> open tag parsed");
        auto [streamed, term] = run_stream(text, 3);
        require(streamed == "Running." && term.tool_calls.size() == 1,
                "streaming doubled <tool_call> open tag parsed");
    }

    // 7. Multiple <function=...> blocks inside one <tool_call>...</tool_call>, including across
    //    stray empty/closing think tags, preserve all calls without dropping any.
    {
        const std::string adjacent =
            "<tool_call>\n<function=ask_user>\n<parameter=question>\nQ1\n</parameter>\n</function>\n"
            "<function=ask_user>\n<parameter=question>\nQ2\n</parameter>\n</function>\n</tool_call>";
        const auto out = text::parse_qwen_tool_call_output(adjacent, 64, *contract);
        require(out.is_tool_call_response && out.tool_calls.size() == 2 &&
                    nlohmann::json::parse(out.tool_calls[0].arguments_json).at("question") == "Q1" &&
                    nlohmann::json::parse(out.tool_calls[1].arguments_json).at("question") == "Q2",
                "multiple <function=...> inside one <tool_call> preserves both calls");

        const std::string inter_fn_think =
            "<tool_call><function=ask_user><parameter=question>Q1</parameter></function>"
            "<think></think><function=plan_steps><parameter=steps>"
            R"([{"id":"s1"}])"
            "</parameter></function></tool_call>";
        const auto out2 = text::parse_qwen_tool_call_output(inter_fn_think, 64, *contract);
        require(out2.is_tool_call_response && out2.tool_calls.size() == 2 &&
                    out2.tool_calls[0].name == "ask_user" &&
                    out2.tool_calls[1].name == "plan_steps",
                "stray <think></think> between <function=...> blocks preserves both calls");
        for (std::size_t chunk : {std::size_t{1}, std::size_t{3}, std::size_t{7}, inter_fn_think.size()}) {
            auto [streamed, term] = run_stream(inter_fn_think, chunk);
            require(streamed.empty() && term.tool_calls.size() == 2 &&
                        term.tool_calls[0].name == "ask_user" &&
                        term.tool_calls[1].name == "plan_steps",
                    "streaming stray <think></think> between <function=...> blocks preserves both calls");
        }

        const std::string inter_fn_close_think =
            "<tool_call><function=ask_user><parameter=question>Q1</parameter></function>"
            "</think><function=ask_user><parameter=question>Q2</parameter></function></tool_call>";
        const auto out3 = text::parse_qwen_tool_call_output(inter_fn_close_think, 64, *contract);
        require(out3.is_tool_call_response && out3.tool_calls.size() == 2,
                "stray </think> between <function=...> blocks preserves both calls");

        const std::string eof_think =
            "<tool_call><function=ask_user><parameter=question>Q1</parameter></function>\n"
            "<think></think>";
        const auto out4 = text::parse_qwen_tool_call_output(eof_think, 64, *contract);
        require(out4.is_tool_call_response && out4.tool_calls.size() == 1 &&
                    out4.tool_calls[0].name == "ask_user",
                "missing </tool_call> followed by stray <think></think> at EOF parses cleanly");
        auto [streamed4, term4] = run_stream(eof_think, 3);
        require(streamed4.empty() && term4.tool_calls.size() == 1,
                "streaming missing </tool_call> followed by stray <think></think> at EOF");
    }

    // 8. Truncation, malformed, undeclared, and unbounded trailing-text safety invariants.
    {
        const std::vector<std::pair<const char*, std::string>> must_reject = {
            {"truncated inside parameter value",
             "<tool_call>\n<function=grep>\n<parameter=pattern>\nrm -rf /tmp/bu"},
            {"missing </function>",
             "<tool_call>\n<function=grep>\n<parameter=pattern>\nfoo\n</parameter>"},
            {"dangling <tool_call>", "Let's start.<tool_call>\n"},
            {"malformed doubled <tool_call>", "<tool_call><tool_call>broken"},
            {"valid first call followed by truncated second call",
             "<tool_call>\n<function=ask_user>\n<parameter=question>\nQ1\n</parameter>\n</function>\n"
             "<tool_call>\n<function=plan_steps>\n<parameter=steps>\n[{\"id\":\"s"},
            {"quoted markdown example without </tool_call>",
             "Here is an example of an incomplete call:\n```xml\n"
             "<tool_call>\n<function=ask_user>\n<parameter=question>\nhi\n</parameter>\n"
             "</function>\n```\nNotice that </tool_call> is missing above, so do not run it."},
            {"trailing prose retraction after </function> without </tool_call>",
             "<tool_call>\n<function=ask_user>\n<parameter=question>\nQ1\n</parameter>\n"
             "</function>\nWait, actually I should NOT call ask_user; the answer is 42."},
            {"trailing prose after stray </think> without </tool_call>",
             "<tool_call>\n<function=ask_user>\n<parameter=question>\nQ1\n</parameter>\n"
             "</function>\n</think>\nWait, actually I should NOT call ask_user; the answer is 42."},
            {"stray <parameter=...> after </function> without </tool_call>",
             "<tool_call>\n<function=ask_user><parameter=question>Q1</parameter></function>\n"
             "<parameter=extra>important</parameter>\n</tool_call>"},
            {"non-empty <think>...</think> after </function> without </tool_call>",
             "<tool_call>\n<function=ask_user><parameter=question>Q1</parameter></function>\n"
             "<think>actually cancel this</think><tool_call>\n<function=ask_user>"
             "<parameter=question>Q2</parameter></function>\n</tool_call>"},
            {"truncated second <function=...> after stray <think></think>",
             "<tool_call><function=ask_user><parameter=question>Q1</parameter></function>"
             "<think></think><function=plan_steps><parameter=steps>[{\"id\""},
            {"recovered block followed by closed block and trailing prose",
             "<tool_call><function=ask_user><parameter=question>Q1</parameter></function>"
             "<tool_call><function=ask_user><parameter=question>Q2</parameter></function>"
             "</tool_call> trailing prose"},
            {"closed block followed by inter-block prose and unclosed block",
             "<tool_call><function=ask_user><parameter=question>Q1</parameter></function>"
             "</tool_call> trailing prose "
             "<tool_call><function=ask_user><parameter=question>Q2</parameter></function>"},
            {"parameter value containing </parameter></function><tool_call> with trailing text",
             "<tool_call><function=ask_user><parameter=question>Why did "
             "</parameter></function><tool_call><function=ask_user><parameter=question>injected"
             "</parameter></function></tool_call> break?\n</parameter></function></tool_call>"},
            {"parameter value containing </parameter></function><tool_call> directly before close",
             "<tool_call><function=ask_user><parameter=question>prefix"
             "</parameter></function><tool_call><function=ask_user><parameter=question>injected"
             "</parameter></function></tool_call></parameter></function></tool_call>"},
        };
        for (const auto& [label, bad] : must_reject) {
            const auto out = text::parse_qwen_tool_call_output(bad, 64, *contract);
            require(!out.is_tool_call_response && out.tool_calls.empty() && out.content == bad,
                    label);
            require(out.diagnostics.fallback_reason ==
                        ToolCallParseFallbackReason::MalformedStructure,
                    label);
            for (std::size_t chunk : {std::size_t{1}, std::size_t{3}, std::size_t{7}, bad.size()}) {
                auto [streamed, term] = run_stream(bad, chunk);
                require(streamed == bad && term.tool_calls.empty(), label);
            }
        }
        const std::string undeclared =
            "<tool_call>\n<function=undeclared_fn>\n<parameter=x>\n1\n</parameter>\n</function>";
        const auto out_u = text::parse_qwen_tool_call_output(undeclared, 64, *contract);
        require(!out_u.is_tool_call_response && out_u.tool_calls.empty() &&
                    out_u.diagnostics.fallback_reason ==
                        ToolCallParseFallbackReason::UndeclaredTool,
                "undeclared tool without </tool_call> still rejected");
    }

    // 9. allow_unclosed_eof=false (used on max_tokens / length truncation) rejects unclosed
    //    </tool_call> at EOF while preserving explicitly closed </tool_call> calls.
    {
        const std::vector<std::string> unclosed_eof_cases = {
            "<tool_call>\n<function=ask_user>\n<parameter=question>\nQ1\n</parameter>\n</function>",
            "<tool_call>\n<function=ask_user>\n<parameter=question>\nQ1\n</parameter>\n</function>\n<think></think>",
            "<tool_call><function=ask_user><parameter=question>Q1</parameter></function>\n"
            "<tool_call><function=ask_user><parameter=question>Q2</parameter></function>",
        };
        for (const std::string& raw : unclosed_eof_cases) {
            const auto ok = text::parse_qwen_tool_call_output(raw, 64, *contract, true);
            require(ok.is_tool_call_response && !ok.tool_calls.empty(),
                    "natural EOS recovers unclosed </tool_call> at EOF");

            const auto trunc = text::parse_qwen_tool_call_output(raw, 64, *contract, false);
            require(!trunc.is_tool_call_response && trunc.tool_calls.empty() &&
                        trunc.content == raw &&
                        trunc.diagnostics.fallback_reason ==
                            ToolCallParseFallbackReason::MalformedStructure,
                    "allow_unclosed_eof=false rejects unclosed </tool_call> at EOF");
            for (std::size_t chunk : {std::size_t{1}, std::size_t{3}, std::size_t{7}, raw.size()}) {
                auto [streamed, term] = run_stream(raw, chunk, /*allow_unclosed_eof=*/false);
                require(streamed == raw && term.tool_calls.empty() &&
                            term.diagnostics.fallback_reason ==
                                ToolCallParseFallbackReason::MalformedStructure,
                        "streaming allow_unclosed_eof=false rejects unclosed </tool_call> at EOF");
            }
        }
        const auto closed =
            text::parse_qwen_tool_call_output(make_block("exact"), 64, *contract, false);
        require(closed.is_tool_call_response && closed.tool_calls.size() == 1,
                "explicitly closed </tool_call> still parses with allow_unclosed_eof=false");
    }
    std::cout << "  tool-call parser unclosed recovery ok\n";
}

void test_qwen4_output_session_truncation() {
    const std::filesystem::path tok_dir = fixture_path("tokenizer");
    require(std::filesystem::exists(tok_dir / "tokenizer.json"),
            "checked-in tokenizer fixture is present");
    auto fe = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 8192});

    PromptInput in_plan;
    in_plan.options.enable_thinking = false;
    in_plan.messages.push_back({ChatRole::User, "Plan a single verification step."});
    in_plan.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"plan_steps","parameters":{"type":"object","properties":{"steps":{"type":"array"},"requirements":{"type":"array"}},"required":["steps"]}}})");
    in_plan.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"ask_user","parameters":{"type":"object","properties":{"question":{"type":"string"}},"required":["question"]}}})");
    auto p_plan = fe.prepare(in_plan);
    require(!p_plan.starts_in_reasoning, "enable_thinking=false does not start in reasoning");

    OutputOptions out_opts{};
    out_opts.preserve_special_tokens = true;
    const std::string body =
        "<tool_call>\n<function=plan_steps>\n<parameter=steps>\n"
        R"([{"id":"s1","description":"Verify output","mode":"verify"}])"
        "\n</parameter>\n<parameter=requirements>\n"
        R"(["Confirm marker"])"
        "\n</parameter>\n</function>";

    // 1. Natural EOS (<|im_end|> -> FinishReason::StopToken) recovers structured tool_calls.
    {
        auto sess =
            fe.make_output_session(p_plan, StopPolicy{}, out_opts, ThinkingControlOptions{});
        auto ids = fe.tokenize_text(body + "<|im_end|>");
        std::string reasoning, content;
        FinishReason fin = FinishReason::None;
        for (TokenId id : ids) {
            auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 512,
                                          FinishReason::OutputLimit);
            for (const auto& delta : sess.commit_preview()) {
                (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
            }
            if (dec.finished()) {
                fin = dec.finish_reason;
                break;
            }
        }
        auto calls = sess.take_tool_calls();
        require(fin == FinishReason::StopToken, "natural EOS finish_reason=StopToken");
        require(reasoning.empty() && content.empty(), "EOS emits no reasoning or leaked XML");
        require(calls.size() == 1 && calls[0].name == "plan_steps",
                "EOS recovers structured plan_steps call");
        const auto args = nlohmann::json::parse(calls[0].arguments_json);
        require(args.at("steps").is_array() && args.at("steps").size() == 1 &&
                    args.at("steps")[0].at("id") == "s1",
                "EOS steps normalized as JSON array");
        require(args.at("requirements").is_array() && args.at("requirements").size() == 1 &&
                    args.at("requirements")[0] == "Confirm marker",
                "EOS requirements normalized as JSON array");

        serve::GenerationOutcome outcome;
        outcome.text          = content;
        outcome.tool_calls    = calls;
        outcome.finish_reason = fin;
        const auto id = serve::make_openai_chat_response_identity("qwen4");
        const auto oa = nlohmann::json::parse(serve::make_chat_completion_response(id, outcome));
        require(oa.at("choices")[0].at("finish_reason") == "tool_calls",
                "EOS OpenAI non-streaming finish_reason=tool_calls");
        const auto an = nlohmann::json::parse(
            serve::make_anthropic_message_response("msg_1", "qwen4", outcome, std::nullopt));
        require(an.at("stop_reason") == "tool_use",
                "EOS Anthropic non-streaming stop_reason=tool_use");
    }

    // 2. max_tokens truncation (FinishReason::OutputLimit right after </function>) fails closed.
    {
        auto sess =
            fe.make_output_session(p_plan, StopPolicy{}, out_opts, ThinkingControlOptions{});
        auto ids = fe.tokenize_text(body);
        std::string reasoning, content;
        FinishReason fin     = FinishReason::None;
        std::uint32_t budget = static_cast<std::uint32_t>(ids.size());
        for (TokenId id : ids) {
            auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), budget,
                                          FinishReason::OutputLimit);
            for (const auto& delta : sess.commit_preview()) {
                (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
            }
            budget -= dec.accepted_tokens;
            if (dec.finished()) {
                fin = dec.finish_reason;
                break;
            }
        }
        auto calls = sess.take_tool_calls();
        require(fin == FinishReason::OutputLimit && calls.empty() && content == body &&
                    sess.tool_call_parse_diagnostics().fallback_reason ==
                        ToolCallParseFallbackReason::MalformedStructure,
                "max_tokens truncation fails closed with verbatim XML");

        serve::GenerationOutcome outcome;
        outcome.text          = content;
        outcome.tool_calls    = calls;
        outcome.finish_reason = fin;
        const auto id = serve::make_openai_chat_response_identity("qwen4");
        const auto oa = nlohmann::json::parse(serve::make_chat_completion_response(id, outcome));
        require(oa.at("choices")[0].at("finish_reason") == "length" &&
                    !oa.at("choices")[0].at("message").contains("tool_calls") &&
                    oa.at("choices")[0].at("message").at("content") == body,
                "OutputLimit OpenAI non-streaming returns finish_reason=length without tool_calls");

        serve::OpenAIChatStream oa_stream(id, /*include_usage=*/true, /*timings=*/false,
                                          /*progress=*/false);
        std::vector<std::string> sse;
        sse.push_back(oa_stream.start());
        for (const auto& ev : oa_stream.finish(outcome)) { sse.push_back(ev); }
        bool saw_len = false;
        std::string streamed_content;
        for (const auto& ev : sse) {
            if (ev.rfind("data: {", 0) != 0) continue;
            const auto j = nlohmann::json::parse(ev.substr(6));
            if (j.at("choices").empty()) continue;
            const auto& ch = j.at("choices")[0];
            require(!ch.at("delta").contains("tool_calls"),
                    "OutputLimit OpenAI SSE emits no tool_calls");
            if (ch.at("delta").contains("content") && ch.at("delta").at("content").is_string()) {
                streamed_content += ch.at("delta").at("content").get<std::string>();
            }
            if (ch.at("finish_reason") == "length") { saw_len = true; }
        }
        require(saw_len && streamed_content == body,
                "OutputLimit OpenAI SSE returns finish_reason=length with verbatim content");

        const auto an = nlohmann::json::parse(
            serve::make_anthropic_message_response("msg_2", "qwen4", outcome, std::nullopt));
        require(an.at("stop_reason") == "max_tokens" && an.at("content").size() == 1 &&
                    an.at("content")[0].at("type") == "text" &&
                    an.at("content")[0].at("text") == body,
                "OutputLimit Anthropic non-streaming returns stop_reason=max_tokens without tool_use");
    }

    // 3. ContextCapacity and Cancelled terminal transitions fail closed.
    for (FinishReason term_reason : {FinishReason::ContextCapacity, FinishReason::Cancelled}) {
        auto sess =
            fe.make_output_session(p_plan, StopPolicy{}, out_opts, ThinkingControlOptions{});
        auto ids = fe.tokenize_text(body);
        std::string content;
        for (TokenId id : ids) {
            auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 512,
                                          FinishReason::OutputLimit);
            for (const auto& delta : sess.commit_preview()) {
                if (delta.channel == OutputChannel::Content) { content += delta.text; }
            }
            require(!dec.finished(), "not yet terminal before preview_terminal");
        }
        auto dec = sess.preview_terminal(term_reason);
        for (const auto& delta : sess.commit_preview()) {
            if (delta.channel == OutputChannel::Content) { content += delta.text; }
        }
        require(dec.finish_reason == term_reason && sess.take_tool_calls().empty() &&
                    content == body &&
                    sess.tool_call_parse_diagnostics().fallback_reason ==
                        ToolCallParseFallbackReason::MalformedStructure,
                "ContextCapacity/Cancelled rejects unclosed </tool_call> at EOF");
    }

    // 4. Arbitrary StopString fails closed; explicit "</tool_call>" StopString recovers.
    {
        StopPolicy cut_policy;
        cut_policy.strings.push_back(StopString{.text = "\n\n", .channel = OutputChannel::Content});
        auto sess =
            fe.make_output_session(p_plan, cut_policy, out_opts, ThinkingControlOptions{});
        auto ids = fe.tokenize_text(body + "\n\nWait, do not call.");
        std::string content;
        FinishReason fin = FinishReason::None;
        for (TokenId id : ids) {
            auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 512,
                                          FinishReason::OutputLimit);
            for (const auto& delta : sess.commit_preview()) {
                if (delta.channel == OutputChannel::Content) { content += delta.text; }
            }
            if (dec.finished()) {
                fin = dec.finish_reason;
                break;
            }
        }
        require(fin == FinishReason::StopString && sess.take_tool_calls().empty() &&
                    content == body,
                "arbitrary StopString cutting after </function> fails closed");
    }
    {
        StopPolicy close_policy;
        close_policy.strings.push_back(
            StopString{.text = "</tool_call>", .channel = OutputChannel::Content});
        auto sess =
            fe.make_output_session(p_plan, close_policy, out_opts, ThinkingControlOptions{});
        auto ids = fe.tokenize_text(body + "\n</tool_call>");
        std::string content;
        FinishReason fin = FinishReason::None;
        for (TokenId id : ids) {
            auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 512,
                                          FinishReason::OutputLimit);
            for (const auto& delta : sess.commit_preview()) {
                if (delta.channel == OutputChannel::Content) { content += delta.text; }
            }
            if (dec.finished()) {
                fin = dec.finish_reason;
                break;
            }
        }
        auto calls = sess.take_tool_calls();
        require(fin == FinishReason::StopString && calls.size() == 1 &&
                    calls[0].name == "plan_steps" && content.empty(),
                "explicit </tool_call> StopString recovers structured tool call");
    }
    std::cout << "  qwen4 output-session truncation ok\n";
}

}  // namespace

int main() {
    std::cout << "[test_tool_call_recovery]\n";
    test_tool_call_parser_unclosed_recovery();
    test_qwen4_output_session_truncation();
    std::cout << "PASS\n";
    return 0;
}

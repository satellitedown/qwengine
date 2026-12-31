#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/linear/linear.h"
#include "kernels/loop/loop_ops.h"
#include "model/dflash_weights.h"
#include "model/loop_weights.h"
#include "model/state.h"
#include "model/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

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
    std::fprintf(stderr,
                 "FAIL: test fixtures directory not found (set QWENGINE_TEST_FIXTURES_DIR)\n");
    std::exit(1);
}

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

float bf16_round(float v) { return __bfloat162float(__float2bfloat16(v)); }

void cpu_rms_norm_1p(const std::vector<float>& x, const std::vector<float>& w1p, int T,
                     std::vector<float>& out) {
    out.resize(x.size());
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < dims::kStreams; ++h) {
            const std::size_t off = std::size_t(t) * dims::kStreamHidden + std::size_t(h) * dims::kHidden;
            double s2 = 0.0;
            for (int d = 0; d < dims::kHidden; ++d) {
                double v = x[off + d];
                s2 += v * v;
            }
            const float inv = 1.0f / std::sqrt(float(s2 / dims::kHidden) + dims::kRmsEps);
            for (int d = 0; d < dims::kHidden; ++d) {
                out[off + d] = x[off + d] * inv * w1p[std::size_t(h) * dims::kHidden + d];
            }
        }
    }
}

void cpu_rms_match_stream(std::vector<float>& src, const std::vector<float>& ref, int T) {
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < dims::kStreams; ++h) {
            const std::size_t off = std::size_t(t) * dims::kStreamHidden + std::size_t(h) * dims::kHidden;
            double ss = 0.0, sr = 0.0;
            for (int d = 0; d < dims::kHidden; ++d) {
                ss += double(src[off + d]) * double(src[off + d]);
                sr += double(ref[off + d]) * double(ref[off + d]);
            }
            const float scale = std::sqrt(float(sr / dims::kHidden) + dims::kRmsEps) /
                                std::sqrt(float(ss / dims::kHidden) + dims::kRmsEps);
            for (int d = 0; d < dims::kHidden; ++d) src[off + d] *= scale;
        }
    }
}

void test_workspace_entry(cudaStream_t s) {
    const int T = 5;
    constexpr int S = dims::kStreamHidden;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> gdist(-0.05f, 0.05f);

    std::vector<float> h_anchor(T * S), h_sprev(T * S), h_ns1p(S), h_na1p(S), h_gs(S), h_gm(S);
    std::vector<__nv_bfloat16> h_delta(T * S);
    for (float& v : h_anchor) v = dist(rng);
    for (float& v : h_sprev) v = dist(rng);
    for (float& v : h_ns1p) v = 1.0f + gdist(rng);
    for (float& v : h_na1p) v = 1.0f + gdist(rng);
    for (float& v : h_gs) v = gdist(rng);
    for (float& v : h_gm) v = gdist(rng);
    for (auto& v : h_delta) v = __float2bfloat16(gdist(rng));

    DeviceBuffer d_a(h_anchor.size() * 4), d_s(h_sprev.size() * 4), d_ns1p(S * 4), d_na1p(S * 4),
        d_gs(S * 4), d_gm(S * 4), d_cat(std::size_t(T) * 2 * S * 2), d_delta(T * S * 2),
        d_out(T * S * 4);
    CUDA_CHECK(cudaMemcpy(d_a.p, h_anchor.data(), d_a.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s.p, h_sprev.data(), d_s.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ns1p.p, h_ns1p.data(), d_ns1p.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_na1p.p, h_na1p.data(), d_na1p.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gs.p, h_gs.data(), d_gs.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gm.p, h_gm.data(), d_gm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_delta.p, h_delta.data(), d_delta.bytes, cudaMemcpyHostToDevice));

    for (bool mul_ref : {false, true}) {
        for (bool delta_rm : {false, true}) {
            loop_workspace_entry_prep(static_cast<const float*>(d_a.p),
                                      static_cast<const float*>(d_s.p),
                                      static_cast<const float*>(d_ns1p.p),
                                      static_cast<const float*>(d_na1p.p),
                                      static_cast<const float*>(d_gs.p), mul_ref, T,
                                      static_cast<__nv_bfloat16*>(d_cat.p),
                                      static_cast<float*>(d_out.p), s);
            loop_workspace_entry_finish(static_cast<const float*>(d_a.p),
                                        static_cast<const float*>(d_out.p),
                                        static_cast<const __nv_bfloat16*>(d_delta.p),
                                        static_cast<const float*>(d_gm.p), delta_rm, T,
                                        static_cast<float*>(d_out.p), s);
            CUDA_CHECK(cudaStreamSynchronize(s));

            std::vector<__nv_bfloat16> got_cat(std::size_t(T) * 2 * S);
            std::vector<float> got_out(T * S);
            CUDA_CHECK(cudaMemcpy(got_cat.data(), d_cat.p, d_cat.bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_out.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));

            // CPU reference
            std::vector<float> ns, na;
            cpu_rms_norm_1p(h_sprev, h_ns1p, T, ns);
            cpu_rms_norm_1p(h_anchor, h_na1p, T, na);
            std::vector<float> s_hat = ns;
            if (mul_ref) {
                for (int t = 0; t < T; ++t) {
                    for (int h = 0; h < dims::kStreams; ++h) {
                        const std::size_t off = std::size_t(t) * S + std::size_t(h) * dims::kHidden;
                        double sa = 0.0;
                        for (int d = 0; d < dims::kHidden; ++d) sa += double(h_anchor[off + d]) * h_anchor[off + d];
                        float ra = std::sqrt(float(sa / dims::kHidden) + dims::kRmsEps);
                        for (int d = 0; d < dims::kHidden; ++d) s_hat[off + d] *= ra;
                    }
                }
            } else {
                cpu_rms_match_stream(s_hat, h_anchor, T);
            }
            std::vector<float> d_ref(T * S);
            for (std::size_t i = 0; i < d_ref.size(); ++i) d_ref[i] = __bfloat162float(h_delta[i]);
            if (delta_rm) cpu_rms_match_stream(d_ref, h_anchor, T);

            float max_cat = 0.0f, max_out = 0.0f;
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < S; ++j) {
                    const float c0 = std::abs(__bfloat162float(got_cat[std::size_t(t) * 2 * S + j]) -
                                              bf16_round(ns[std::size_t(t) * S + j]));
                    const float c1 = std::abs(__bfloat162float(got_cat[std::size_t(t) * 2 * S + S + j]) -
                                              bf16_round(na[std::size_t(t) * S + j]));
                    max_cat = std::max(max_cat, std::max(c0, c1));
                    const float ref = h_anchor[std::size_t(t) * S + j] +
                                      h_gs[j] * (s_hat[std::size_t(t) * S + j] - h_anchor[std::size_t(t) * S + j]) +
                                      h_gm[j] * d_ref[std::size_t(t) * S + j];
                    max_out = std::max(max_out, std::abs(got_out[std::size_t(t) * S + j] - ref));
                }
            }
            if (max_cat > 2e-2f || max_out > 2e-5f) {
                std::fprintf(stderr, "FAIL workspace_entry (mul_ref=%d delta_rm=%d): max_cat=%g max_out=%g\n",
                             int(mul_ref), int(delta_rm), max_cat, max_out);
                std::exit(1);
            }
        }
    }
    std::printf("PASS test_workspace_entry\n");
}

void test_mixer_and_cd(cudaStream_t s) {
    const int T = 4;
    constexpr int S = dims::kStreamHidden;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> gdist(-0.02f, 0.02f);

    std::vector<float> h_x(T * S), h_m(T * S), h_nw(S), h_dk(S), h_gm(S);
    std::vector<__nv_bfloat16> h_delta(T * S);
    for (float& v : h_x) v = dist(rng);
    for (float& v : h_m) v = dist(rng);
    for (float& v : h_nw) v = 1.0f + gdist(rng);
    for (float& v : h_dk) v = 1.0f + gdist(rng);
    for (float& v : h_gm) v = gdist(rng);
    for (auto& v : h_delta) v = __float2bfloat16(gdist(rng));

    DeviceBuffer d_x(T * S * 4), d_m(T * S * 4), d_nw(S * 4), d_dk(S * 4), d_gm(S * 4),
        d_u(T * S * 2), d_delta(T * S * 2);
    CUDA_CHECK(cudaMemcpy(d_m.p, h_m.data(), d_m.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw.p, h_nw.data(), d_nw.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dk.p, h_dk.data(), d_dk.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gm.p, h_gm.data(), d_gm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_delta.p, h_delta.data(), d_delta.bytes, cudaMemcpyHostToDevice));

    loop_mixer_norm(static_cast<const float*>(d_m.p), static_cast<const float*>(d_nw.p), T,
                    static_cast<__nv_bfloat16*>(d_u.p), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<float> u_ref;
    cpu_rms_norm_1p(h_m, h_nw, T, u_ref);
    std::vector<__nv_bfloat16> got_u(T * S);
    CUDA_CHECK(cudaMemcpy(got_u.data(), d_u.p, d_u.bytes, cudaMemcpyDeviceToHost));
    float max_u = 0.0f;
    for (std::size_t i = 0; i < got_u.size(); ++i) {
        max_u = std::max(max_u, std::abs(__bfloat162float(got_u[i]) - bf16_round(u_ref[i])));
    }
    if (max_u > 2e-2f) {
        std::fprintf(stderr, "FAIL mixer_norm: max_u=%g\n", max_u);
        std::exit(1);
    }

    for (bool delta_rm : {false, true}) {
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
        loop_mixer_finish(static_cast<float*>(d_x.p), static_cast<const __nv_bfloat16*>(d_delta.p),
                          static_cast<const float*>(d_dk.p), static_cast<const float*>(d_gm.p),
                          delta_rm, T, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<float> got_x(T * S);
        CUDA_CHECK(cudaMemcpy(got_x.data(), d_x.p, d_x.bytes, cudaMemcpyDeviceToHost));

        std::vector<float> d_ref(T * S);
        for (std::size_t i = 0; i < d_ref.size(); ++i) d_ref[i] = __bfloat162float(h_delta[i]);
        if (delta_rm) cpu_rms_match_stream(d_ref, h_x, T);

        float max_e = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < S; ++j) {
                const float ref = h_dk[j] * h_x[std::size_t(t) * S + j] +
                                  h_gm[j] * d_ref[std::size_t(t) * S + j];
                max_e = std::max(max_e, std::abs(got_x[std::size_t(t) * S + j] - ref));
            }
        }
        if (max_e > 2e-5f) {
            std::fprintf(stderr, "FAIL mixer_finish (delta_rm=%d): max_e=%g\n", int(delta_rm), max_e);
            std::exit(1);
        }
    }

    // LoopCD-Hidden per-stream and global.
    const float omega = 0.15f;
    for (bool global_rms : {false, true}) {
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
        loop_cd_hidden(static_cast<float*>(d_x.p), static_cast<const float*>(d_m.p), omega,
                       global_rms, T, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<float> got_cd(T * S);
        CUDA_CHECK(cudaMemcpy(got_cd.data(), d_x.p, d_x.bytes, cudaMemcpyDeviceToHost));

        std::vector<float> ref_cd(T * S);
        for (std::size_t i = 0; i < ref_cd.size(); ++i) {
            ref_cd[i] = h_x[i] + omega * (h_x[i] - h_m[i]);
        }
        if (!global_rms) {
            cpu_rms_match_stream(ref_cd, h_x, T);
        } else {
            for (int t = 0; t < T; ++t) {
                double sm = 0.0, sr = 0.0;
                for (int j = 0; j < S; ++j) {
                    sm += double(h_x[std::size_t(t) * S + j]) * h_x[std::size_t(t) * S + j];
                    sr += double(ref_cd[std::size_t(t) * S + j]) * ref_cd[std::size_t(t) * S + j];
                }
                const float sc = std::sqrt(float(sm / S) + dims::kRmsEps) /
                                 std::sqrt(float(sr / S) + dims::kRmsEps);
                for (int j = 0; j < S; ++j) ref_cd[std::size_t(t) * S + j] *= sc;
            }
        }
        float max_cd = 0.0f;
        for (std::size_t i = 0; i < got_cd.size(); ++i) {
            max_cd = std::max(max_cd, std::abs(got_cd[i] - ref_cd[i]));
        }
        if (max_cd > 2e-5f) {
            std::fprintf(stderr, "FAIL loop_cd (global=%d): max_cd=%g\n", int(global_rms), max_cd);
            std::exit(1);
        }
    }
    std::printf("PASS test_mixer_and_cd\n");
}

void test_state_and_weights(cudaStream_t s) {
    model::StateOptions opt;
    opt.max_context     = 256;
    opt.kv_format       = QsaKvFormat::K8V8;
    opt.has_mtp         = true;
    opt.has_dflash      = false;
    opt.loop_passes     = 3;
    opt.loop_core_start = 12;
    opt.loop_core_end   = 28;
    model::ModelState st(opt);
    st.reset(s);
    if (st.num_loop_passes() != 3) {
        std::fprintf(stderr, "FAIL state num_loop_passes\n");
        std::exit(1);
    }
    // Check QSA cache indices are unique across pass 0, 1, 2 for core QSA layers 15, 19, 23, 27.
    if (st.qsa_cache_index(15, 0) != 3 || st.qsa_cache_index(27, 0) != 6 ||
        st.qsa_cache_index(15, 1) != 11 || st.qsa_cache_index(27, 1) != 14 ||
        st.qsa_cache_index(15, 2) != 15 || st.qsa_cache_index(27, 2) != 18) {
        std::fprintf(stderr, "FAIL state qsa_cache_index mapping\n");
        std::exit(1);
    }
    // Verify GDN recurrent/conv pointers differ per pass.
    if (st.gdn_recurrent(9, 0) == st.gdn_recurrent(9, 1) ||
        st.gdn_recurrent(9, 1) == st.gdn_recurrent(9, 2)) {
        std::fprintf(stderr, "FAIL state gdn_recurrent aliasing across passes\n");
        std::exit(1);
    }
    std::printf("PASS test_state_multi_pass\n");

    // Checked-in synthetic sidecars: tiny ranks (2) keep the fixture small while exercising the
    // same shapes, metadata, mixer-slot map and mlx/sushi gm_eff equivalence as real adapters.
    constexpr int32_t kFixtureRank = 2;
    const std::filesystem::path adapter_dir = fixture_root() / "loop_adapter";
    const std::filesystem::path mlx_dir     = adapter_dir / "mlx" / "default_t3";
    const std::filesystem::path sushi_dir   = adapter_dir / "sushi" / "default_t3";
    if (!std::filesystem::exists(mlx_dir / "loop_adapter_mlx.safetensors") ||
        !std::filesystem::exists(sushi_dir / "loop_adapter_mlx.safetensors")) {
        std::fprintf(stderr, "FAIL loop adapter fixture missing under %s\n",
                     adapter_dir.string().c_str());
        std::exit(1);
    }
    auto w_mlx   = model::LoopWeights::load(mlx_dir, s);
    auto w_sushi = model::LoopWeights::load(sushi_dir, s);
    if (!w_mlx.loaded() || !w_sushi.loaded() || w_mlx.num_passes() != 3 ||
        w_mlx.config().entry_rank != kFixtureRank ||
        w_mlx.config().mixer_rank != kFixtureRank ||
        !w_mlx.mixer_for_layer(15) || !w_mlx.mixer_for_layer(27) ||
        w_mlx.mixer_for_layer(14) != nullptr) {
        std::fprintf(stderr, "FAIL LoopWeights load metadata\n");
        std::exit(1);
    }
    // Check pre-folded gm_eff matches between mlx (gm_tanh) and sushi (folded gm).
    std::vector<float> a(dims::kStreamHidden), b(dims::kStreamHidden);
    CUDA_CHECK(cudaMemcpy(a.data(), w_mlx.entry_pass(1).gm_eff, a.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), w_sushi.entry_pass(1).gm_eff, b.size() * 4, cudaMemcpyDeviceToHost));
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) max_diff = std::max(max_diff, std::abs(a[i] - b[i]));
    if (max_diff > 1e-6f) {
        std::fprintf(stderr, "FAIL mlx vs sushi gm_eff mismatch: %g\n", max_diff);
        std::exit(1);
    }
    std::printf("PASS test_loop_weights_fixture (mlx == sushi max_diff=%g)\n", max_diff);
}

void test_checkpoint_validation(cudaStream_t s) {
    {
        model::ModelWeights weights;
        for (const std::int32_t bad : {-1, static_cast<std::int32_t>(dims::kVocab)}) {
            bool threw = false;
            try {
                weights.build_draft_head({bad}, s);
            } catch (const std::runtime_error&) { threw = true; }
            require(threw, "draft vocab id out of range rejected");
        }
    }

    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ("qwengine_test_dflash_cfg_" + std::to_string(std::random_device{}()));
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    require(!ec, "create dflash config temp dir");
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code e;
            std::filesystem::remove_all(dir, e);
        }
    } cleanup{dir};
    const auto load_bad = [&](std::int32_t mask, const std::string& tids, bool expect_mask) {
        std::ofstream out(dir / "config.json", std::ios::trunc);
        out << R"({"hidden_size":2048,"num_hidden_layers":5,"intermediate_size":6144,)"
            << R"("num_attention_heads":16,"num_key_value_heads":4,"head_dim":128,)"
            << R"("dflash_config":{"mask_token_id":)" << mask << R"(,"target_layer_ids":)"
            << tids << "}}";
        out.close();
        bool threw = false;
        try {
            (void)model::DFlashWeights::load(dir, s);
        } catch (const std::exception& error) {
            threw          = true;
            const std::string message = error.what();
            require(message.find(expect_mask ? "mask_token_id" : "target_layer_id") !=
                        std::string::npos,
                    "dflash config error names the invalid field");
        }
        require(threw, "malformed dflash config rejected");
    };
    load_bad(-1, "[0,8,16,24,32]", true);
    load_bad(static_cast<std::int32_t>(dims::kVocab), "[0,8,16,24,32]", true);
    load_bad(248068, "[0,8,16,24,2147483647]", false);
    std::printf("PASS test_checkpoint_validation\n");
}

}  // namespace

int main() {
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));
    test_workspace_entry(s);
    test_mixer_and_cd(s);
    test_state_and_weights(s);
    test_checkpoint_validation(s);
    CUDA_CHECK(cudaStreamDestroy(s));
    return 0;
}

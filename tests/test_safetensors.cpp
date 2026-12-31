// CPU-only unit tests for core/safetensors: header parsing, tensor lookup and reads, malformed
// headers and bounds, integer overflow, and weight_map path traversal rejection.
#include "core/dtype.h"
#include "core/safetensors.h"
#include "core/tensor.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace qwengine;

namespace {

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

// Per-process temp directory owned by this guard; failures throw and unwind through it.
class TempDirGuard {
public:
    TempDirGuard() {
        std::random_device rd;
        const std::uint64_t rnd = (static_cast<std::uint64_t>(rd()) << 32) ^
                                  static_cast<std::uint64_t>(rd());
        char hex[17];
        std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(rnd));
        dir_ = fs::temp_directory_path() /
               ("qwengine_test_safetensors_" + std::to_string(current_process_id()) + "_" + hex);
        std::error_code ec;
        fs::create_directories(dir_, ec);
        if (ec) {
            const std::string msg = "cannot create temp dir " + dir_.string() + ": " + ec.message();
            fs::remove_all(dir_, ec);
            throw std::runtime_error(msg);
        }
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }
    TempDirGuard(const TempDirGuard&)            = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;

    const fs::path& path() const { return dir_; }

private:
    static unsigned long current_process_id() {
#ifdef _WIN32
        return static_cast<unsigned long>(_getpid());
#else
        return static_cast<unsigned long>(getpid());
#endif
    }

    fs::path dir_;
};

std::string encode_header_length(std::uint64_t length) {
    std::string out(8, '\0');
    for (int i = 0; i < 8; ++i) {
        out[static_cast<std::size_t>(i)] =
            static_cast<char>((length >> (8 * i)) & 0xffu);
    }
    return out;
}

std::string safetensors_bytes(std::string_view header, std::string_view data,
                              std::optional<std::uint64_t> declared_length = std::nullopt) {
    const std::uint64_t length = declared_length.value_or(header.size());
    std::string out            = encode_header_length(length);
    out.append(header);
    out.append(data);
    return out;
}

void write_file(const fs::path& path, std::string_view bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open for writing: " + path.string());
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::runtime_error("cannot write: " + path.string());
}

template <class Fn>
bool throws_runtime_error(Fn&& fn, const char* needle = nullptr) {
    try {
        fn();
    } catch (const std::runtime_error& exception) {
        return needle == nullptr ||
               std::string_view(exception.what()).find(needle) != std::string_view::npos;
    } catch (...) {
    }
    return false;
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

void test_dtype_helpers() {
    require(safetensors_dtype_size("BOOL") == 1, "BOOL element size");
    require(safetensors_dtype_size("U8") == 1, "U8 element size");
    require(safetensors_dtype_size("F8_E4M3") == 1, "F8_E4M3 element size");
    require(safetensors_dtype_size("F8_E8M0") == 1, "F8_E8M0 element size");
    require(safetensors_dtype_size("BF16") == 2, "BF16 element size");
    require(safetensors_dtype_size("F16") == 2, "F16 element size");
    require(safetensors_dtype_size("F32") == 4, "F32 element size");
    require(safetensors_dtype_size("I64") == 8, "I64 element size");
    require(throws_invalid_argument([] { (void)safetensors_dtype_size("NOPE"); }),
            "unknown dtype name rejected");

    require(safetensors_to_dtype("BF16") == DType::BF16, "BF16 maps to DType::BF16");
    require(safetensors_to_dtype("F32") == DType::FP32, "F32 maps to DType::FP32");
    require(safetensors_to_dtype("F16") == DType::FP16, "F16 maps to DType::FP16");
    require(safetensors_to_dtype("I32") == DType::I32, "I32 maps to DType::I32");
    require(safetensors_to_dtype("U8") == DType::U8, "U8 maps to DType::U8");
    require(safetensors_to_dtype("I64") == DType::I64, "I64 maps to DType::I64");
    require(safetensors_to_dtype("I8") == DType::I8, "I8 maps to DType::I8");
    require(safetensors_to_dtype("F8_E4M3") == DType::FP8_E4M3FN,
            "F8_E4M3 maps to DType::FP8_E4M3FN");
    require(!safetensors_to_dtype("F64").has_value(), "F64 has no qwengine DType");
    require(!safetensors_to_dtype("NOPE").has_value(), "unknown dtype has no qwengine DType");
}

void test_tensor_view_helpers() {
    const std::int64_t max = std::numeric_limits<std::int64_t>::max();
    SafetensorsTensor t;
    t.name  = "t";
    t.dtype = "F32";

    t.shape = {};
    require(t.numel() == 1, "scalar numel is 1");
    t.shape = {2, 3, 4};
    require(t.numel() == 24, "rank-3 numel");
    t.shape = {2, 0, 3};
    require(t.numel() == 0, "zero dimension numel is 0");
    t.shape = {-1, 2};
    require(t.numel() == 0, "negative dimension numel is 0");
    t.shape = {max, 2};
    require(t.numel() == 0, "numel overflow returns 0");

    t.shape = {2, 3};
    std::uint32_t storage = 0;
    const Tensor view     = t.view(&storage);
    require(view.data == static_cast<void*>(&storage) && view.dtype == DType::FP32,
            "view data and dtype");
    require(view.ne[0] == 3 && view.ne[1] == 2 && view.ne[2] == 1 && view.ne[3] == 1,
            "view ne reverses stored dimensions");
    require(view.nb[0] == 4 && view.nb[1] == 12 && view.nb[2] == 24 && view.nb[3] == 24,
            "view strides match shape");

    t.dtype = "BF16";
    t.shape = {4};
    const Tensor row = t.view(nullptr);
    require(row.ne[0] == 4 && row.ne[1] == 1 && row.nb[0] == 2 && row.nb[1] == 8 &&
                row.nb[2] == 8 && row.nb[3] == 8,
            "vector view strides");

    t.dtype = "U8";
    t.shape = {1, 1, 1, 1, 1};
    require(throws_invalid_argument([&] { (void)t.view(nullptr); }), "rank > 4 rejected");

    t.shape = {static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()) + 1};
    require(throws_invalid_argument([&] { (void)t.view(nullptr); }),
            "dimension beyond int32 rejected");

    t.dtype = "F64";
    t.shape = {2};
    require(throws_invalid_argument([&] { (void)t.qwengine_dtype(); }),
            "dtype without qwengine DType rejected by qwengine_dtype");

    // Each dimension fits in int32 but the byte/stride product exceeds int64.
    t.dtype = "F32";
    t.shape = {2147483647, 2147483647};
    require(throws_runtime_error([&] { (void)t.view(nullptr); }, "overflow"),
            "stride product overflow rejected");
}

void test_valid_parse_and_reads(const fs::path& dir) {
    const std::string header =
        R"({"__metadata__":{"format":"pt","note":"qwengine"},)"
        R"("a.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
        R"("b.bias":{"dtype":"BF16","shape":[4],"data_offsets":[24,32]}})";
    std::string data(32, '\0');
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<char>(i + 1);
    }
    const fs::path path = dir / "valid.safetensors";
    write_file(path, safetensors_bytes(header, data));

    SafetensorsFile file(path);
    require(file.path() == path, "path preserved");
    require(file.file_size() == 8 + header.size() + data.size(), "file size reported");
    require(file.data_offset() == 8 + header.size(), "data offset reported");
    require(file.metadata().size() == 2 && file.metadata().at("format") == "pt" &&
                file.metadata().at("note") == "qwengine",
            "metadata parsed");
    const std::vector<std::string> names = file.names();
    require(names.size() == 2 && names[0] == "a.weight" && names[1] == "b.bias",
            "names sorted in data-offset order");
    require(file.contains("a.weight") && !file.contains("missing"), "contains");

    const SafetensorsTensor* a = file.find("a.weight");
    require(a != nullptr, "find present tensor");
    require(a->name == "a.weight" && a->dtype == "F32", "tensor name and dtype");
    require(a->shape == std::vector<std::int64_t>{2, 3}, "tensor shape");
    require(a->offset == file.data_offset() && a->bytes == 24, "tensor offset and bytes");
    require(a->numel() == 6 && a->qwengine_dtype() == DType::FP32, "tensor numel and dtype");
    require(&file.at("a.weight") == a, "at returns the indexed tensor");

    const SafetensorsTensor& b = file.at("b.bias");
    require(b.offset == file.data_offset() + 24 && b.bytes == 8, "second tensor offset");
    require(b.numel() == 4 && b.qwengine_dtype() == DType::BF16, "second tensor metadata");

    std::uint32_t storage = 0;
    const Tensor view_a   = a->view(&storage);
    require(view_a.data == static_cast<void*>(&storage) && view_a.dtype == DType::FP32 &&
                view_a.ne[0] == 3 && view_a.ne[1] == 2 && view_a.nb[0] == 4 && view_a.nb[1] == 12,
            "view over parsed tensor");

    const auto read_a = file.read("a.weight");
    const auto read_b = file.read("b.bias");
    require(read_a.size() == 24 && read_b.size() == 8, "read lengths");
    bool match = true;
    for (std::size_t i = 0; i < read_a.size(); ++i) {
        match = match && read_a[i] == static_cast<std::byte>(static_cast<unsigned char>(data[i]));
    }
    for (std::size_t i = 0; i < read_b.size(); ++i) {
        match = match &&
                read_b[i] ==
                    static_cast<std::byte>(static_cast<unsigned char>(data[24 + i]));
    }
    require(match, "read returns the file bytes");

    std::vector<std::byte> destination(24);
    file.read(*a, destination.data());
    require(destination == read_a, "read(tensor, dst) matches read(name)");
    std::fill(destination.begin(), destination.end(), std::byte{0});
    file.read_range(file.data_offset() + 24, 8, destination.data());
    bool range_match = true;
    for (std::size_t i = 0; i < 8; ++i) {
        range_match =
            range_match &&
            destination[i] == static_cast<std::byte>(static_cast<unsigned char>(data[24 + i]));
    }
    require(range_match, "read_range reads the requested slice");

    require(throws_runtime_error([&] { (void)file.read("missing"); }, "no tensor named"),
            "read of missing tensor rejected");
    require(throws_runtime_error(
                [&] { (void)file.read_range(file.file_size() - 4, 8, destination.data()); },
                "exceeds the file"),
            "read_range past EOF rejected");
    require(throws_runtime_error(
                [&] { (void)file.read_range(file.file_size() + 1, 1, destination.data()); },
                "exceeds the file"),
            "read_range offset past EOF rejected");
}

void test_zero_length_tensor(const fs::path& dir) {
    const std::string header =
        R"({"empty":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}})";
    const fs::path path = dir / "empty.safetensors";
    write_file(path, safetensors_bytes(header, ""));

    SafetensorsFile file(path);
    require(file.names() == std::vector<std::string>{"empty"}, "zero-length tensor indexed");
    const SafetensorsTensor& empty = file.at("empty");
    require(empty.bytes == 0 && empty.numel() == 0, "zero-length tensor has zero bytes");
    require(file.read("empty").empty(), "zero-length tensor reads empty");
    require(throws_invalid_argument([&] { (void)empty.view(nullptr); }),
            "zero dimension cannot be viewed as a qwengine Tensor");

    // A zero-length tensor may share a boundary with a non-empty tensor, even when it sorts after
    // the non-empty one (sort is by offset, then name).
    const std::string shared_header =
        R"({"a_full":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"z_empty":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}})";
    const fs::path shared_path = dir / "empty_shared.safetensors";
    write_file(shared_path, safetensors_bytes(shared_header, "0123"));
    SafetensorsFile shared(shared_path);
    require(shared.names() == (std::vector<std::string>{"a_full", "z_empty"}),
            "zero-length tensor sharing a start offset accepted");
}

void test_malformed_headers(const fs::path& dir) {
    const fs::path path = dir / "malformed.safetensors";
    const auto expect_fail = [&](const std::string& header, const std::string& data,
                                 const char* needle, const char* message,
                                 std::optional<std::uint64_t> declared = std::nullopt) {
        write_file(path, safetensors_bytes(header, data, declared));
        require(throws_runtime_error([&] { SafetensorsFile file(path); }, needle), message);
    };

    // File shorter than the 8-byte length prefix.
    write_file(path, "abcd");
    require(throws_runtime_error([&] { SafetensorsFile file(path); }, "shorter than"),
            "truncated length prefix rejected");

    // Declared header length beyond EOF.
    write_file(path, encode_header_length(100));
    require(throws_runtime_error([&] { SafetensorsFile file(path); }, "invalid header length"),
            "header length beyond EOF rejected");

    // Declared header length above the 100 MiB cap.
    write_file(path, encode_header_length((100ull << 20) + 1));
    require(throws_runtime_error([&] { SafetensorsFile file(path); }, "invalid header length"),
            "header length above limit rejected");

    expect_fail("not json", "", "not valid JSON", "invalid JSON header rejected");
    expect_fail("", "", "not valid JSON", "empty header rejected");
    expect_fail("[]", "", "not a JSON object", "non-object header rejected");
    expect_fail(R"({"t":{}}x)", "", "not valid JSON", "trailing JSON garbage rejected");

    expect_fail(R"({"__metadata__":5})", "", "__metadata__ is not an object",
                "non-object metadata rejected");
    expect_fail(R"({"__metadata__":{"k":5}})", "", "is not a string",
                "non-string metadata value rejected");

    // Malformed tensor entries.
    expect_fail(R"({"t":{"shape":[1],"data_offsets":[0,1]}})", "",
                "malformed entry", "missing dtype rejected");
    expect_fail(R"({"t":{"dtype":1,"shape":[1],"data_offsets":[0,1]}})", "",
                "malformed entry", "non-string dtype rejected");
    expect_fail(R"({"t":{"dtype":"U8","shape":1,"data_offsets":[0,1]}})", "",
                "malformed entry", "non-array shape rejected");
    expect_fail(R"({"t":{"dtype":"U8","shape":[1],"data_offsets":[0]}})", "",
                "malformed entry", "one-element data_offsets rejected");
    expect_fail(R"({"t":{"dtype":"U8","shape":[1],"data_offsets":{"b":0,"e":1}}})", "",
                "malformed entry", "object data_offsets rejected");
    expect_fail(R"({"t":{"dtype":"U8","shape":[-1],"data_offsets":[0,1]}})", "",
                "non-integer or negative", "negative dimension rejected");
    expect_fail(R"({"t":{"dtype":"U8","shape":[1.5],"data_offsets":[0,1]}})", "",
                "non-integer or negative", "fractional dimension rejected");
    expect_fail(R"({"t":{"dtype":"U8","shape":[1],"data_offsets":[-1,1]}})", "",
                "invalid data_offsets", "negative data_offset rejected");
    expect_fail(R"({"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1.5]}})", "",
                "invalid data_offsets", "fractional data_offset rejected");

    // Dimension and size overflow.
    expect_fail(
        R"({"t":{"dtype":"F32","shape":[9223372036854775808],"data_offsets":[0,0]}})", "",
        "exceeds int64", "dimension above int64 rejected");
    expect_fail(
        R"({"t":{"dtype":"U8","shape":[4294967296,4294967296],"data_offsets":[0,0]}})", "",
        "tensor size overflows", "tensor size product overflow rejected");

    // dtype/shape byte count does not match data_offsets.
    expect_fail(R"({"t":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}})", "0123",
                "holds 4 bytes", "dtype/shape vs bytes mismatch rejected");
    expect_fail(R"({"t":{"dtype":"BF16","shape":[3],"data_offsets":[0,4]}})", "0123",
                "holds 4 bytes", "BF16 shape mismatch rejected");

    // Out-of-bounds and reversed offsets.
    expect_fail(R"({"t":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}})", "0123",
                "outside the data region", "offset end past data region rejected");
    expect_fail(R"({"t":{"dtype":"U8","shape":[1],"data_offsets":[4,2]}})", "0123",
                "outside the data region", "reversed offsets rejected");
    expect_fail(R"({"t":{"dtype":"U8","shape":[1],"data_offsets":[4,5]}})", "0123",
                "outside the data region", "offset at EOF with non-empty range rejected");

    // Overlapping tensor ranges inside the data region.
    expect_fail(
        R"({"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},)"
        R"("b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}})",
        "0123", "overlap", "overlapping tensor data_offsets rejected");
}

void test_model_single_and_overlay(const fs::path& dir) {
    const fs::path shard = dir / "single.safetensors";
    write_file(shard, safetensors_bytes(
                          R"({"x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}})",
                          std::string("\x11\x22", 2)));
    const fs::path extra = dir / "extra.safetensors";
    write_file(extra, safetensors_bytes(
                          R"({"x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},)"
                          R"("y":{"dtype":"U8","shape":[1],"data_offsets":[2,3]}})",
                          std::string("\x33\x44\x55", 3)));

    SafetensorsModel model(shard);
    require(model.size() == 1 && model.files().size() == 1, "single file model size");
    require(model.names() == std::vector<std::string>{"x"}, "single file model names");
    require(model.contains("x") && !model.contains("y"), "single file model contains");
    const SafetensorsRef ref = model.find("x");
    require(static_cast<bool>(ref) && ref->bytes == 2, "find returns reference");
    require(model.read("x") == std::vector<std::byte>{std::byte{0x11}, std::byte{0x22}},
            "single file model reads bytes");
    require(throws_runtime_error([&] { (void)model.at("missing"); }, "no tensor named"),
            "model at missing tensor rejected");
    require(!model.find("missing"), "model find missing returns empty reference");

    require(model.overlay(extra) == 2, "overlay adds every tensor in the extra file");
    require(model.files().size() == 2, "overlay adds the file");
    require(model.names() == std::vector<std::string>{"x", "y"}, "overlay names");
    require(model.read("x") == std::vector<std::byte>{std::byte{0x33}, std::byte{0x44}},
            "overlay replaces a matching tensor");
    require(model.read("y") == std::vector<std::byte>{std::byte{0x55}}, "overlay adds tensor");

    // Directory fallback to model.safetensors when no index is present.
    const fs::path fallback_dir = dir / "fallback";
    fs::create_directories(fallback_dir);
    write_file(fallback_dir / "model.safetensors", safetensors_bytes(
                                                       R"({"x":{"dtype":"U8","shape":[1],)"
                                                       R"("data_offsets":[0,1]}})",
                                                       std::string("\x7f", 1)));
    SafetensorsModel fallback(fallback_dir);
    require(fallback.size() == 1 && fallback.read("x") == std::vector<std::byte>{std::byte{0x7f}},
            "directory fallback opens model.safetensors");

    const fs::path empty_dir = dir / "empty_dir";
    fs::create_directories(empty_dir);
    require(throws_runtime_error([&] { SafetensorsModel missing(empty_dir); }, "neither"),
            "directory without index or model.safetensors rejected");
}

void test_model_index(const fs::path& dir) {
    const fs::path model_dir = dir / "indexed";
    fs::create_directories(model_dir);
    write_file(model_dir / "shard-00001.safetensors",
               safetensors_bytes(
                   R"({"a.weight":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},)"
                   R"("a.bias":{"dtype":"U8","shape":[1],"data_offsets":[2,3]}})",
                   std::string("\x01\x02\x03", 3)));
    write_file(model_dir / "shard-00002.safetensors",
               safetensors_bytes(
                   R"({"b.weight":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}})",
                   std::string("\x04\x05", 2)));
    const std::string index_json =
        R"({"metadata":{"total_size":5},"weight_map":{)"
        R"("a.weight":"shard-00001.safetensors",)"
        R"("a.bias":"shard-00001.safetensors",)"
        R"("b.weight":"shard-00002.safetensors"}})";
    const fs::path index_path = model_dir / "model.safetensors.index.json";
    write_file(index_path, index_json);

    SafetensorsModel model(model_dir);
    require(model.size() == 3 && model.files().size() == 2, "index model sizes");
    require(model.names() == std::vector<std::string>{"a.bias", "a.weight", "b.weight"},
            "index model names sorted");
    require(model.read("a.weight") ==
                std::vector<std::byte>{std::byte{0x01}, std::byte{0x02}},
            "index model shard 1 reads");
    require(model.read("a.bias") == std::vector<std::byte>{std::byte{0x03}},
            "index model second tensor reads");
    require(model.read("b.weight") ==
                std::vector<std::byte>{std::byte{0x04}, std::byte{0x05}},
            "index model shard 2 reads");
    require(model.files()[0]->path().filename() == "shard-00001.safetensors" &&
                model.files()[1]->path().filename() == "shard-00002.safetensors",
            "index model file order follows weight_map");
    require(throws_runtime_error([&] { (void)model.at("missing"); }, "no tensor named"),
            "index model at missing rejected");

    // Passing the index file path directly also works.
    SafetensorsModel from_index(index_path);
    require(from_index.size() == 3 && from_index.read("b.weight").size() == 2,
            "index file path constructs the same model");
}

void test_model_index_errors(const fs::path& dir) {
    const fs::path base = dir / "index_errors";
    fs::create_directories(base);
    write_file(base / "shard.safetensors",
               safetensors_bytes(
                   R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})", "A"));
    const fs::path index_path = base / "model.safetensors.index.json";

    const auto expect_index_fail = [&](const std::string& index, const char* needle,
                                       const char* message) {
        write_file(index_path, index);
        require(throws_runtime_error([&] { SafetensorsModel model(base); }, needle), message);
    };

    expect_index_fail("not json", "invalid JSON", "malformed index JSON rejected");
    expect_index_fail("[]", "no weight_map", "non-object index rejected");
    expect_index_fail(R"({"metadata":{}})", "no weight_map", "index without weight_map rejected");
    expect_index_fail(R"({"weight_map":[]})", "no weight_map",
                      "non-object weight_map rejected");
    expect_index_fail(R"({"weight_map":{"a":1}})", "is not a file name",
                      "non-string weight_map value rejected");
    expect_index_fail(R"({"weight_map":{"missing":"shard.safetensors"}})", "is not in",
                      "tensor absent from shard rejected");
    expect_index_fail(R"({"weight_map":{"a":"missing.safetensors"}})", "open failed",
                      "missing shard file rejected");

    // Safe name with a subdirectory component.
    fs::create_directories(base / "sub");
    expect_index_fail(R"({"weight_map":{"a":"sub/shard.safetensors"}})", "unsafe file name",
                      "weight_map subdirectory path rejected");
}

void test_model_weight_map_traversal(const fs::path& dir) {
    const fs::path base = dir / "traversal";
    fs::create_directories(base);
    const fs::path index_path = base / "model.safetensors.index.json";
    const auto expect_unsafe  = [&](const std::string& json_name_literal, const char* message) {
        write_file(index_path, R"({"weight_map":{"a":)" + json_name_literal + "}}");
        require(throws_runtime_error([&] { SafetensorsModel model(base); }, "unsafe file name"),
                message);
    };

    expect_unsafe(R"("/etc/passwd")", "absolute weight_map path rejected");
    expect_unsafe("\"..\"", "parent directory weight_map entry rejected");
    expect_unsafe("\".\"", "current directory weight_map entry rejected");
    expect_unsafe(R"("sub/shard.safetensors")", "nested weight_map path rejected");
    expect_unsafe("\"\"", "empty weight_map file name rejected");
    expect_unsafe(R"("a\u0000b")", "weight_map file name containing NUL rejected");
    expect_unsafe(R"("/tmp/evil.safetensors")", "absolute temp path rejected");

    // Same checks applied to a relative path above the index directory.
    expect_unsafe(R"("../outside.safetensors")", "dot-dot prefixed weight_map path rejected");
}

} // namespace

int main()
try {
    TempDirGuard temp_dir;
    const fs::path dir = temp_dir.path();
    std::cout << "[test_safetensors]\n";

    test_dtype_helpers();
    test_tensor_view_helpers();
    test_valid_parse_and_reads(dir);
    test_zero_length_tensor(dir);
    test_malformed_headers(dir);
    test_model_single_and_overlay(dir);
    test_model_index(dir);
    test_model_index_errors(dir);
    test_model_weight_map_traversal(dir);

    std::cout << "PASS test_safetensors\n";
    return 0;
} catch (const std::exception& exception) {
    std::cerr << "FAIL test_safetensors: " << exception.what() << "\n";
    return 1;
}

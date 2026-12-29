// SPDX-License-Identifier: Apache-2.0
#include "card.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/runtime_args_data.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt-logger/tt-logger.hpp>

#include "kernels.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace winblas::card {

namespace metal = tt::tt_metal;
namespace mesh = tt::tt_metal::distributed;
using metal::CoreCoord, metal::CoreRange, metal::CoreRangeSet, metal::MathFidelity, metal::UnpackToDestMode;

namespace {

constexpr uint32_t BUFFERS = 640 * 1024;  // bytes of SRAM for the tiles that come in and go out, in every core
constexpr uint32_t AHEAD = 2;             // blocks of slices that a core has room for

struct Card {
    std::shared_ptr<mesh::MeshDevice> device;
    std::unordered_map<std::string, mesh::MeshWorkload> programs;
    CoreCoord grid;
    uint32_t banks;
    std::vector<uint32_t> xs, ys;  // where the columns and the rows of the grid are for the network
};
Card* current = nullptr;  // never destroyed by the end of the program: see leave()
int wanted = 0;
bool abandoned = false;

Card& card() {
    open();
    return *current;
}

// What the end of the program does, while all threads still run. TT-Metalium would do the rest when the DLL goes; for a card
// that was abandoned nothing may do it, so the program ends right there with the exit code it has.
void leave() {
    try {
        close();
    } catch (...) {
        abandon();
    }
}
void end_at_once() {
    DWORD code = 0;
    if (abandoned && GetExitCodeProcess(GetCurrentProcess(), &code)) {
        TerminateProcess(GetCurrentProcess(), code == STILL_ACTIVE ? 1 : code);
    }
}

mesh::MeshCommandQueue& queue() { return card().device->mesh_command_queue(); }

tt::DataFormat format(Kind kind) {
    switch (kind) {
        case Kind::WORDS: return tt::DataFormat::Float32;
        case Kind::SLICES: return tt::DataFormat::Bfp8_b;
        case Kind::BYTES: return tt::DataFormat::UInt8;
        default: return tt::DataFormat::Int32;
    }
}

metal::CBDescriptor buffer(uint8_t index, Kind kind, uint32_t tiles, const CoreRangeSet& cores) {
    metal::CBDescriptor cb;
    cb.total_size = tiles * page_size(kind);
    cb.core_ranges = cores;
    cb.format_descriptors.push_back({.buffer_index = index, .data_format = format(kind), .page_size = page_size(kind)});
    return cb;
}

// A kernel's text with its constants and the headers in front. They are not given to the compiler as arguments: braces and
// commas do not get through every shell.
std::string source(const std::string& name, const Defines& defines) {
    std::string text;
    for (const auto& [key, value] : defines) {
        text += "#define " + key + " " + value + "\n";
    }
    static const std::set<std::string> movers{"read", "write", "feed", "team_read", "team_write"};
    const bool moves = movers.contains(name);
    if (moves) {
        text += "#include \"api/dataflow/dataflow_api.h\"\n";
    } else {
        for (const char* header : {"common.h", "compute_kernel_api.h", "tile_move_copy.h"}) {
            text += std::string("#include \"api/compute/") + header + "\"\n";
        }
    }
    text += kernel_text("share.h") + kernel_text("team.h");
    if (!moves) {
        for (const char* header : {"bits.h", "order.h", "fp64.h", "formats.h", "round.h"}) {
            text += kernel_text(header);
        }
    }
    return text + kernel_text(name + ".cpp");
}

using Arguments = std::vector<uint32_t>;

metal::KernelDescriptor kernel(
    const std::string& name,
    const Defines& defines,
    const CoreRangeSet& cores,
    Arguments fixed,
    Arguments common,
    metal::KernelDescriptor::ConfigDescriptor config) {
    metal::KernelDescriptor k;
    k.kernel_source = source(name, defines);
    k.source_type = metal::KernelDescriptor::SourceType::SOURCE_CODE;
    k.core_ranges = cores;
    k.compile_time_args = std::move(fixed);
    k.common_runtime_args = std::move(common);
    k.config = std::move(config);
    return k;
}

metal::ComputeConfigDescriptor compute_config(const std::vector<uint8_t>& whole, bool all_of_dst) {
    metal::ComputeConfigDescriptor config;
    config.math_fidelity = MathFidelity::LoFi;
    config.fp32_dest_acc_en = true;
    config.dst_full_sync_en = all_of_dst;
    // Unpacked to DST, 32-bit values stay whole; by way of the source registers they would lose their last bits.
    config.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (uint8_t index : whole) {
        config.unpack_to_dest_mode[index] = UnpackToDestMode::UnpackToDestFp32;
    }
    return config;
}

// What a kernel needs to find the pages of a buffer. TensorAccessorArgs::create_dram_interleaved() leaves the size of a page 0:
// with that a core sends reads without a length to the wrong place, and the card stops answering.
void add_accessor(std::vector<uint32_t>& to, Kind kind) {
    auto args = metal::TensorAccessorArgs::create_dram_interleaved().get_compile_time_args();
    if (args.size() != 2) {
        throw std::logic_error("the arguments of a TensorAccessor are not those this library knows");
    }
    args[1] = page_size(kind);  // a multiple of 64 bytes, as DRAM needs it
    to.insert(to.end(), args.begin(), args.end());
}

// The common arguments of a kernel that can differ when its program is used again: from place `first` on
struct Changes {
    uint32_t kernel, first;
    Arguments values;
};

constexpr size_t PROGRAMS = 1000;  // that are kept, for sizes that may come up again

// Starts the program `key`. Making it takes the PC far longer than starting it, so it is kept for the next time.
template <typename Make>
void start(const std::string& key, const std::vector<Changes>& changes, Make&& make) {
    auto& programs = card().programs;
    auto found = programs.find(key);
    if (found == programs.end()) {
        if (programs.size() >= PROGRAMS) {
            mesh::Finish(queue());
            programs.clear();
        }
        mesh::MeshWorkload work;
        work.add_program(mesh::MeshCoordinateRange(card().device->shape()), metal::Program(make()));
        found = programs.emplace(key, std::move(work)).first;
    } else {
        metal::Program& program = found->second.get_programs().begin()->second;
        for (const auto& change : changes) {
            auto& args = metal::GetCommonRuntimeArgs(program, change.kernel);
            std::copy(change.values.begin(), change.values.end(), args.data() + change.first);
        }
    }
    mesh::EnqueueMeshWorkload(queue(), found->second, false);
}

std::string text(const Defines& defines) {
    std::string out;
    for (const auto& [key, value] : defines) {
        out += key + "=" + value + ";";
    }
    return out;
}

template <typename... Numbers>
std::string key_of(const std::string& name, Numbers... numbers) {
    std::string key = name;
    ((key += "," + std::to_string(numbers)), ...);
    return key;
}

void add(Arguments& to, const Place& place) {
    to.insert(to.end(), {place.buffer->address, place.offset, place.stride});
}

}  // namespace

namespace {

namespace fs = std::filesystem;

// A variable of the environment for as long as this lives. TT-Metalium reads them when a card is opened. Afterwards they are as
// before, for other programs that this one starts, and other libraries in it that use TT-Metalium too.
class Setting {
public:
    Setting(const char* name, const std::string& value, bool always = false) : name_(name) {
        if (const char* before = std::getenv(name)) {
            before_ = before;
        }
        if (always || !before_) {
            _putenv_s(name, value.c_str());
            changed_ = true;
        }
    }
    ~Setting() {
        if (changed_) {
            _putenv_s(name_, before_.value_or("").c_str());
        }
    }
    Setting(const Setting&) = delete;

private:
    const char* name_;
    std::optional<std::string> before_;
    bool changed_ = false;
};

// The files that TT-Metalium needs to make programs for the card, which belong to the version in this DLL: in the folder
// tt_winblas_runtime beside the DLL or one level above it, or in that of an installation, whose place TT_WINBLAS_ROOT tells
// copies of the DLL elsewhere. Without any of these TT_METAL_RUNTIME_ROOT counts.
fs::path runtime() {
    HMODULE module = nullptr;
    GetModuleHandleExW(
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        reinterpret_cast<LPCWSTR>(&runtime), &module);
    std::wstring path(32768, L'\0');
    path.resize(GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size())));
    const fs::path here = fs::path(path).parent_path();
    std::vector<fs::path> places = {here, here.parent_path()};
    if (const wchar_t* root = _wgetenv(L"TT_WINBLAS_ROOT")) {
        places.emplace_back(root);
    }
    for (const auto& place : places) {
        std::error_code none;
        if (fs::is_directory(place / "tt_winblas_runtime" / "tt_metal", none)) {
            return place / "tt_winblas_runtime";
        }
    }
    return {};
}

std::shared_ptr<mesh::MeshDevice> open_device() {
    if (!std::getenv("TT_LOGGER_LEVEL")) {
        tt::LoggerRegistry::instance().set_level(spdlog::level::off);  // it writes to the standard output of the program
    }
    const fs::path root = runtime();
    if (root.empty() && !std::getenv("TT_METAL_RUNTIME_ROOT")) {
        throw std::runtime_error("the folder tt_winblas_runtime is neither beside tt_winblas.dll nor in %TT_WINBLAS_ROOT%");
    }
    std::error_code none;
    const wchar_t* local = _wgetenv(L"LOCALAPPDATA");
    const fs::path own = (local ? fs::path(local) : fs::temp_directory_path(none)) / "tt_winblas";
    fs::create_directories(own, none);
    const Setting files("TT_METAL_RUNTIME_ROOT", root.string(), !root.empty());
    const Setting kernels("TT_METAL_CACHE", (own / "kernels").string()), logs("TT_METAL_LOGS_PATH", own.string());
    // Without a limit a program would wait for ever if a kernel hangs.
    const Setting limit("TT_METAL_OPERATION_TIMEOUT_SECONDS", "60");
    return mesh::MeshDevice::create_unit_mesh(wanted);
}

}  // namespace

void use(int device) {
    if (current && device != wanted) {
        close();
    }
    wanted = device;
}

bool usable() { return !abandoned; }

void abandon() noexcept {
    if (!abandoned) {
        std::atexit(end_at_once);  // the last one registered is the first one called
    }
    abandoned = true;
    current = nullptr;  // left as it is
}

void open() {
    if (abandoned) {
        throw std::runtime_error("the card had an error before");
    }
    if (current) {
        return;
    }
    auto device = open_device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t banks = device->dram_grid_size().x;
    current = new Card{std::move(device), {}, grid, banks, {}, {}};
    for (uint32_t x = 0; x < grid.x; ++x) {
        current->xs.push_back(static_cast<uint32_t>(current->device->worker_core_from_logical_core({x, 0}).x));
    }
    for (uint32_t y = 0; y < grid.y; ++y) {
        current->ys.push_back(static_cast<uint32_t>(current->device->worker_core_from_logical_core({0, y}).y));
    }
    static const bool registered = [] {
        _crt_atexit(leave);  // called before any DLL goes; what std::atexit() gets is called when this one goes
        return true;
    }();
    static_cast<void>(registered);
}

void close() {
    if (!current) {
        return;
    }
    const std::unique_ptr<Card> card(std::exchange(current, nullptr));
    mesh::Finish(card->device->mesh_command_queue());
    card->programs.clear();  // before the device
    card->device->close();
}

Grid grid() { return {static_cast<uint32_t>(card().grid.x), static_cast<uint32_t>(card().grid.y)}; }

#ifdef TT_WINBLAS_TEST
// Only in the library that `build.py` makes for tests/dll_errors.py
namespace {
uint64_t test_memory = 0;  // bytes that the card has, if it isn't 0
int test_error = 0;        // the large read from the card that fails, counted from 1
}  // namespace
// Returns how many reads there would still have been before the error.
extern "C" __declspec(dllexport) int tt_winblas_test(uint64_t memory, int error) {
    test_memory = memory;
    return std::exchange(test_error, error);
}
#endif

// A part is left alone, for what is lost between buffers.
uint64_t free_memory() {
#ifdef TT_WINBLAS_TEST
    if (test_memory) {
        return test_memory;
    }
#endif
    const auto free = card().device->allocator()->get_statistics(metal::BufferType::DRAM).largest_free_block_bytes;
    return static_cast<uint64_t>(0.95 * card().banks * free);
}

Ref allocate(uint32_t pages, Kind kind) {
    const mesh::DeviceLocalBufferConfig local{.page_size = page_size(kind), .buffer_type = metal::BufferType::DRAM};
    const mesh::ReplicatedBufferConfig whole{.size = uint64_t{pages} * page_size(kind)};
    auto memory = mesh::MeshBuffer::create(whole, local, card().device.get());
    const uint32_t address = static_cast<uint32_t>(memory->address());
    return std::make_shared<const Buffer>(Buffer{std::move(memory), address, pages, kind});
}

namespace {
std::vector<mesh::ShardDataTransfer> transfer(uint64_t offset, uint64_t size, void* at) {
    return {mesh::ShardDataTransfer(mesh::MeshCoordinate(0, 0)).host_data(at).region(metal::BufferRegion(offset, size))};
}
std::shared_ptr<mesh::MeshBuffer> memory_of(const Buffer& b) { return std::static_pointer_cast<mesh::MeshBuffer>(b.memory); }
}  // namespace

void write(const Buffer& to, uint64_t offset, uint64_t size, const void* from) {
    queue().enqueue_write_shards(memory_of(to), transfer(offset, size, const_cast<void*>(from)), false);
}

void read(const Buffer& from, uint64_t offset, uint64_t size, void* to) {
#ifdef TT_WINBLAS_TEST
    if (test_error && size >= 1024 * 1024 && --test_error == 0) {
        throw std::logic_error("made by a test");
    }
#endif
    queue().enqueue_read_shards(transfer(offset, size, to), memory_of(from), true);
}

void finish() { mesh::Finish(queue()); }

uint32_t cores_for(uint32_t units) {
    return std::min<uint32_t>(units, static_cast<uint32_t>(card().grid.x * card().grid.y));
}

void run(const Job& job) {
    const uint32_t used = cores_for(job.units);
    // Each core knows from the first three what it has to do (kernels/share.h).
    const Arguments share{job.units, used, static_cast<uint32_t>(card().grid.x)};
    Arguments common = share;
    common.insert(common.end(), {job.columns, job.rows});
    Arguments targets = common;
    for (const auto& place : job.data) {
        add(common, place);
    }
    for (const auto& place : job.lines) {
        common.push_back(place.buffer->address);
    }
    for (const auto& place : job.outputs) {
        add(targets, place);
    }
    const Kind result = job.outputs[0].buffer->kind, in = job.data[0].buffer->kind;
    const std::string key = key_of(
        job.kernel + ":" + text(job.defines), job.columns, job.rows, job.units, job.length, job.data.size(),
        job.outputs.size(), static_cast<int>(in), static_cast<int>(result));
    start(key, {{0, 0, common}, {1, 0, targets}}, [&] {
        const uint32_t banks = card().banks;
        const CoreRangeSet cores = metal::num_cores_to_corerangeset(used, card().grid, true);
        uint32_t batch = banks, write_batch = 1;
        if (!job.length) {
            const uint32_t bytes = job.into * page_size(in) + job.out * page_size(result) + job.also * 4096;
            batch = std::max(1u, std::min(banks, BUFFERS / (2 * bytes)));
            write_batch = std::any_of(job.defines.begin(), job.defines.end(), [](const auto& d) { return d.first == "WB_COLLECT"; }) ? 1 : batch;
        }
        Arguments counts = share;
        counts.insert(counts.end(), {job.length, job.length ? (batch - job.length % batch) % batch : 0});
        metal::ProgramDescriptor program;
        std::vector<uint8_t> whole;
        const auto more = [&](uint8_t index, Kind kind, uint32_t tiles) {
            program.cbs.push_back(buffer(index, kind, tiles, cores));
            if (kind == Kind::WORDS && index != 16) {
                whole.push_back(index);
            }
        };
        more(0, in, 2 * batch * job.into);
        more(16, result, 2 * write_batch * job.out);
        for (const auto& s : job.scratch) {
            more(s.index, s.kind, s.tiles);
        }
        Arguments read_args{batch}, write_args{job.out, write_batch};
        add_accessor(read_args, in);
        add_accessor(write_args, result);
        if (!job.lines.empty()) {
            more(1, job.lines[0].buffer->kind, 2 * batch * job.also);
            add_accessor(read_args, job.lines[0].buffer->kind);
        }
        const auto chosen = [&](std::initializer_list<const char*> names) {
            Defines out;
            for (const auto& d : job.defines) {
                if (std::find(names.begin(), names.end(), d.first) != names.end()) {
                    out.push_back(d);
                }
            }
            return out;
        };
        program.kernels.push_back(kernel(
            "read", chosen({"WB_READ", "WB_TILES", "WB_COUNT"}), cores, read_args, common, metal::ReaderConfigDescriptor{}));
        program.kernels.push_back(kernel(
            "write", chosen({"WB_BELOW", "WB_LINES", "WB_COLLECT", "WB_UNSHUFFLE"}), cores, write_args, targets,
            metal::WriterConfigDescriptor{}));
        program.kernels.push_back(kernel(job.kernel, job.defines, cores, {}, counts, compute_config(whole, true)));
        return program;
    });
}

namespace {

// Clock cycles, measured on a p150a with firmware 19.18
constexpr double CALL = 60;     // to multiply up to 4 tiles at once: setting that up takes as long as 4 of them
constexpr double WHOLE = 260;   // the same for whole numbers, of which the multiplier takes a part at a time, in four steps
constexpr double SUMS = 150;    // to add up to 4 tiles of products to the sums in SRAM
constexpr double CHANGE = 600;  // to change how many tiles are multiplied at once
constexpr double LEFT = 160, RIGHT = 200;  // to read a tile of a slice from DRAM and send it to the other cores

struct Block {
    uint32_t high = 0, wide = 0, deep = 0;  // tiles of the product, and of the inner size
    bool tall = false;                      // if the tiles that are multiplied at once are one below the other
};

std::vector<uint32_t> divisions(uint32_t n) {
    std::set<uint32_t> out;
    for (uint32_t i = 1; i <= n; ++i) {
        out.insert(parts(n, i));
    }
    return {out.begin(), out.end()};
}

// The blocks that a core with `rows` by `columns` tiles of the product works in. `lefts`, `rights`: how many slices have to be
// brought for a tile of each matrix; `groups`: how many pairs of slices in each
Block choose(
    uint32_t rows, uint32_t columns, uint32_t inner, uint32_t lefts, uint32_t rights, const std::vector<Group>& groups, Kind kind,
    int64_t room) {
    Block best;
    double least = -1, pairs = 0;
    for (const auto& g : groups) {
        pairs += static_cast<double>(g.size());
    }
    const int64_t bytes[2] = {lefts * int64_t{page_size(kind)}, rights * int64_t{page_size(kind)}};
    for (uint32_t high : divisions(rows)) {
        for (uint32_t wide : divisions(columns)) {
            const int64_t left = room - 4096 * (int64_t(groups.size()) * high * wide + high + wide + 6);
            const int64_t deep = std::min<int64_t>(inner, left / int64_t(AHEAD * (bytes[0] * high + bytes[1] * wide)));
            if (left <= 0 || deep < 1) {
                continue;
            }
            const double blocks = double(parts(rows, high)) * parts(columns, wide);
            const double feed = std::max(LEFT * lefts * high, RIGHT * rights * wide) * blocks * inner;
            for (bool tall : {false, true}) {
                const uint32_t along = tall ? rows : columns, across = tall ? columns : rows, size = tall ? high : wide;
                const uint32_t full = along / size, rest = along % size;
                const double calls = double(across) * (full * parts(size, 4) + parts(rest, 4));
                const auto changes = [](uint32_t n) { return n > 4 && n % 4 > 0; };
                const double turns = (changes(size) * full + changes(rest)) * double(parts(across, tall ? wide : high));
                double work = pairs * inner * calls * (kind == Kind::BYTES ? WHOLE : CALL);
                work += parts(inner, deep) * (double(groups.size()) * calls * SUMS + 2 * turns * CHANGE);
                // Feeding goes on beside multiplying, but slows it down, and one of them waits for the other's first block.
                const double cost = std::max(work + feed / 10, feed) + std::min(work, feed) / (blocks * parts(inner, deep));
                if (least < 0 || cost < least) {
                    least = cost;
                    best = {high, wide, static_cast<uint32_t>(deep), tall};
                }
            }
        }
    }
    if (least < 0) {
        throw Refused("the matrices need more SRAM than a core has");
    }
    return best;
}

template <typename Numbers, typename Text>
std::string joined(const Numbers& numbers, Text&& text) {
    std::string out;
    for (const auto& n : numbers) {
        out += (out.empty() ? "" : ", ") + text(n);
    }
    return out;
}

int64_t sram() {  // for the buffers of a core
    return int64_t(card().device->allocator()->get_statistics(metal::BufferType::L1).largest_free_block_bytes) - 32 * 1024;
}

}  // namespace

Found multiply(const Product& p) {
    const Kind in = p.left.buffer->kind, sums = in == Kind::BYTES ? Kind::INTEGERS : Kind::WORDS;
    const uint32_t rows = p.left.count, columns = p.right.count, results = p.places.empty() ? 1 : in == Kind::BYTES && p.places.size() < 6 ? 2 : 3;
    const auto number = [](auto n) { return std::to_string(n); };
    std::string key = key_of("grid", rows, p.inner, columns, p.turned, p.powers, static_cast<int>(in));
    for (const auto& g : p.groups) {
        key += "|" + joined(g, [](const Pair& q) { return std::to_string(q.left) + ":" + std::to_string(q.right); });
    }
    key += "@" + joined(p.places, number);
    auto groups = p.groups;
    if (p.check) {
        key += "?" + number(p.check->left) + ":" + number(p.check->right);
        groups.push_back({*p.check});
    }
    const uint32_t high = parts(rows, card().grid.y), wide = parts(columns, card().grid.x);
    const uint32_t down = parts(rows, high), across = parts(columns, wide);  // the cores that are used
    Found found;
    if (p.check) {
        found = {allocate(parts(down * across, 16)), 64 * down * across};
    }
    // In the order of kernels/feed.cpp, where the arguments after these never change
    Arguments changes[2];
    for (int side = 0; side < 2; ++side) {
        const Slices& s = side == 0 ? p.left : p.right;
        changes[side] = {s.buffer->address, s.length, p.start, s.lines, s.first, p.left.first};
        add(changes[side], p.out);
        changes[side].push_back(p.powers ? p.left.powers->address : 0);
        changes[side].push_back(p.powers ? p.right.powers->address : 0);
        changes[side].push_back(p.check ? found.buffer->address : 0);
    }
    start(key, {{0, 0, changes[0]}, {1, 0, changes[1]}}, [&] {
        std::set<uint32_t> sets[2];
        for (const auto& g : groups) {
            for (const auto& q : g) {
                sets[0].insert(q.left);
                sets[1].insert(q.right);
            }
        }
        const std::vector<uint32_t> which[2] = {{sets[0].begin(), sets[0].end()}, {sets[1].begin(), sets[1].end()}};
        const uint32_t slices[2] = {static_cast<uint32_t>(which[0].size()), static_cast<uint32_t>(which[1].size())};
        const Block block = choose(high, wide, p.inner, slices[0], slices[1], groups, in, sram());
        const CoreRangeSet cores(CoreRange({0, 0}, {across - 1, down - 1}));

        const auto index = [&](int side, uint32_t slice) {
            return std::to_string(std::find(which[side].begin(), which[side].end(), slice) - which[side].begin());
        };
        std::string pairs;
        for (const auto& g : groups) {
            for (const auto& q : g) {
                pairs += (pairs.empty() ? "{" : ", {") + index(0, q.left) + ", " + index(1, q.right) + ", " +
                         (&q == &g.back() ? "1" : "0") + "}";
            }
        }
        Defines pieces{{"WB_PAIRS", pairs}, {"WB_LEFTS", number(slices[0])}, {"WB_RIGHTS", number(slices[1])}};
        if (p.turned) {
            pieces.push_back({"WB_TURNED", "1"});
        }
        if (!p.places.empty()) {
            pieces.push_back({"WB_PLACES", joined(p.places, number)});
            pieces.push_back({"WB_RESULTS", number(results)});
        }

        if (p.powers) {
            pieces.push_back({"WB_POWERS", "1"});
        }
        if (p.check) {
            pieces.push_back({"WB_CHECK", "1"});
        }
        if (in == Kind::BYTES) {
            pieces.push_back({"WB_INTEGERS", "1"});
        }

        metal::ProgramDescriptor program;
        for (uint32_t side = 0; side < 2; ++side) {
            Defines defines{
                {"WB_SLICES", number(slices[side])}, {"WB_WHICH", joined(which[side], number)}, {"WB_RESULTS", number(results)}};
            Arguments args, common = changes[side];
            common.insert(common.end(), {rows, columns, p.inner, block.high, block.wide, block.deep, high, wide, across, down});
            common.insert(common.end(), card().xs.begin(), card().xs.begin() + across);
            common.insert(common.end(), card().ys.begin(), card().ys.begin() + down);
            if (side == 1) {
                defines.push_back({"WB_RIGHT", "1"});
                if (in == Kind::BYTES && results > 1) {
                    defines.push_back({"WB_BESIDE", "1"});
                }
                if (p.powers) {
                    defines.push_back({"WB_POWERS", "1"});
                }
                if (p.check) {
                    defines.push_back({"WB_CHECK", "1"});
                }
            }
            add_accessor(args, in);
            if (side == 1) {
                add_accessor(args, Kind::WORDS);  // the product, and the powers
                add_accessor(args, Kind::WORDS);
            }
            metal::KernelDescriptor::ConfigDescriptor config = metal::ReaderConfigDescriptor{};
            if (side == 1) {
                config = metal::WriterConfigDescriptor{};
            }
            program.kernels.push_back(kernel("feed", defines, cores, args, common, config));
        }
        const Arguments sizes{rows, columns, high, wide, block.high, block.wide, block.deep, p.inner, uint32_t{block.tall}};
        auto config = compute_config({2, 3, 24, 25}, false);
        if (in == Kind::BYTES) {
            config.math_fidelity = MathFidelity::HiFi4;  // all four steps, for all bits of both numbers
        }
        program.kernels.push_back(kernel("multiply", pieces, cores, {}, sizes, std::move(config)));
        for (uint32_t i = 0; i < 4; ++i) {
            program.semaphores.push_back({.id = i, .core_ranges = cores, .initial_value = 0});
        }
        program.cbs.push_back(buffer(0, in, AHEAD * slices[0] * block.high * block.deep, cores));
        program.cbs.push_back(buffer(1, in, AHEAD * slices[1] * block.wide * block.deep, cores));
        if (p.powers) {
            program.cbs.push_back(buffer(2, Kind::WORDS, block.high, cores));
            program.cbs.push_back(buffer(3, Kind::WORDS, block.wide, cores));
        }
        program.cbs.push_back(buffer(16, sums, 4 * results, cores));
        program.cbs.push_back(
            buffer(24, sums, static_cast<uint32_t>(groups.size()) * block.high * block.wide, cores));
        if (p.check) {
            program.cbs.push_back(buffer(17, Kind::WORDS, 1, cores));
            program.cbs.push_back(buffer(25, Kind::WORDS, 1, cores));
        }
        return program;
    });
    return found;
}

namespace {

// How cores share the lines of one or two matrices (kernels/team.h)
struct Teams {
    uint32_t team = 0;            // cores in a team
    std::vector<uint32_t> teams;  // for each matrix
};
constexpr uint32_t MOST = 14;                   // cores in a team: each has a semaphore, and there are 16
constexpr double LINE = 2, LINE_OF_ONE = 0.25;  // what a line takes besides its tiles, and for each core of the team; 1: a tile

Teams choose(const std::vector<uint32_t>& lines, uint32_t length, uint32_t cores) {
    Teams best;
    double least = 0;
    for (uint32_t team = 1; team <= std::min({MOST, length, cores}) && cores / team >= lines.size(); ++team) {
        const uint32_t teams = cores / team;
        std::vector<std::vector<uint32_t>> ways;
        if (lines.size() == 1) {
            ways = {{teams}};
        } else {
            const uint32_t part = static_cast<uint32_t>(double(teams) * lines[0] / (lines[0] + lines[1]));
            for (uint32_t first = std::max(part, 1u); first <= std::min(part + 1, teams - 1); ++first) {
                ways.push_back({first, teams - first});
            }
            if (ways.empty()) {
                ways = {{teams - 1, 1}};
            }
        }
        for (auto& way : ways) {
            uint32_t most = 0;
            for (size_t i = 0; i < lines.size(); ++i) {
                way[i] = std::min(way[i], lines[i]);
                most = std::max(most, parts(lines[i], way[i]));
            }
            const double cost = most * (parts(length, team) + LINE + (team > 1 ? LINE_OF_ONE * team : 0));
            if (!best.team || cost < least) {
                least = cost;
                best = {team, way};
            }
        }
    }
    return best;
}

// The cores from number `first` to the one before `end`, counted row by row
CoreRangeSet range(uint32_t first, uint32_t end) {
    const uint32_t width = static_cast<uint32_t>(card().grid.x);
    std::vector<CoreRange> out;
    while (first < end) {
        const uint32_t x = first % width, y = first / width, rows = x == 0 ? (end - first) / width : 0;
        const uint32_t count = rows ? rows * width : std::min(width - x, end - first);
        out.push_back(CoreRange({x, y}, rows ? CoreCoord(width - 1, y + rows - 1) : CoreCoord(x + count - 1, y)));
        first += count;
    }
    return CoreRangeSet(out);
}

}  // namespace

std::vector<Slices> cut(const std::vector<Whole>& matrices, uint32_t count) {
    const uint32_t each = count + 1;
    std::vector<Slices> out;
    std::vector<uint32_t> lines;
    std::string key = key_of("cuts", count);
    for (const auto& [x, right] : matrices) {
        lines.push_back(right ? x.columns : x.rows);
        out.push_back({.buffer = allocate(x.rows * x.columns * each, Kind::SLICES), .powers = allocate(lines.back()), .lines = lines.back(),
                       .length = right ? x.rows : x.columns, .first = 0, .count = lines.back()});
        key += key_of(":", x.rows, x.columns, right);
    }
    constexpr uint32_t MEMBER = 6;  // arguments from which each core knows what it has to do, before the others
    std::vector<Changes> changes;
    for (uint32_t i = 0; i < out.size(); ++i) {
        const Place& x = matrices[i].matrix.place;
        changes.push_back({3 * i, MEMBER + 2, {x.buffer->address, x.offset, x.stride}});
        changes.push_back({3 * i + 1, MEMBER + 2, {out[i].buffer->address, out[i].powers->address}});
    }
    start(key, changes, [&] {
        const uint32_t width = static_cast<uint32_t>(card().grid.x), height = static_cast<uint32_t>(card().grid.y), length = out[0].length;
        const Teams chosen = choose(lines, length, width * height);
        const uint32_t team = chosen.team, most = parts(length, team), faces = parts(team, 4);
        const int64_t room = sram() - 4096 * (1 + 2 * int64_t(faces) + 1 + 2) - 4 * int64_t(each) * page_size(Kind::SLICES);
        const uint32_t ahead = static_cast<uint32_t>(std::clamp<int64_t>(room / (4096 * int64_t(most)), 0, 2));  // lines that a core has room for
        const uint32_t batch = ahead ? most : 16, passes = ahead ? 1 : 2;  // not even one: they come twice
        const CoreRangeSet everywhere(CoreRange({0, 0}, {width - 1, height - 1}));
        metal::ProgramDescriptor program;
        program.cbs.push_back(buffer(0, Kind::WORDS, (ahead ? ahead : 2) * batch, everywhere));
        program.cbs.push_back(buffer(16, Kind::SLICES, 4 * each, everywhere));
        program.cbs.push_back(buffer(24, Kind::WORDS, 1, everywhere));
        program.cbs.push_back(buffer(25, Kind::WORDS, 2 * faces, everywhere));
        program.cbs.push_back(buffer(26, Kind::WORDS, 1, everywhere));
        program.cbs.push_back(buffer(27, Kind::WORDS, 2, everywhere));
        for (uint32_t i = 0; team > 1 && i < team; ++i) {
            program.semaphores.push_back({.id = i, .core_ranges = everywhere, .initial_value = 0});
        }
        uint32_t before = 0;  // cores that other teams have
        for (uint32_t i = 0; i < out.size(); ++i) {
            const Arguments member{lines[i], length, chosen.teams[i], team, before, width};
            const CoreRangeSet cores = range(before, before + chosen.teams[i] * team);
            before += chosen.teams[i] * team;
            const auto with = [&](std::initializer_list<uint32_t> more) {
                Arguments args = member;
                args.insert(args.end(), more);
                return args;
            };
            const Defines side = matrices[i].right ? Defines{{"WB_RIGHT", "1"}} : Defines{};
            Defines defines = side;
            defines.push_back({"WB_SLICES", std::to_string(count)});
            Arguments data, results, reads = with({batch, passes}), writes = with({matrices[i].matrix.rows, matrices[i].matrix.columns});
            add_accessor(data, Kind::WORDS);
            add_accessor(results, Kind::SLICES);
            add_accessor(results, Kind::WORDS);
            const auto &to_read = changes[2 * i].values, &to_write = changes[2 * i + 1].values;
            reads.insert(reads.end(), to_read.begin(), to_read.end());
            writes.insert(writes.end(), to_write.begin(), to_write.end());
            writes.insert(writes.end(), card().xs.begin(), card().xs.end());
            writes.insert(writes.end(), card().ys.begin(), card().ys.end());
            program.kernels.push_back(kernel("team_read", side, cores, data, reads, metal::ReaderConfigDescriptor{}));
            program.kernels.push_back(kernel("team_write", defines, cores, results, writes, metal::WriterConfigDescriptor{}));
            program.kernels.push_back(kernel("cuts", defines, cores, {}, with({batch, passes}), compute_config({0, 25, 26}, true)));
        }
        return program;
    });
    return out;
}

}  // namespace winblas::card

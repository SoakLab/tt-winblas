// SPDX-License-Identifier: Apache-2.0
#include "library.h"

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

#include "card.h"
#include "engine.h"
#include "tt_winblas.h"

namespace winblas {
namespace {

bool is(const char* variable, const char* value) {
    const char* set = std::getenv(variable);
    return set && std::strcmp(set, value) == 0;
}

HMODULE own_module() {
    HMODULE module = nullptr;
    GetModuleHandleExW(
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        reinterpret_cast<LPCWSTR>(&own_module), &module);
    return module;
}

HMODULE host_library() {
    static const HMODULE library = [] {
        std::wstring path(32768, L'\0');
        path.resize(GetModuleFileNameW(own_module(), path.data(), static_cast<DWORD>(path.size())));
        path.resize(path.find_last_of(L'\\') + 1);
        return LoadLibraryExW((path + L"tt_winblas_host.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    }();
    return library;
}

// From measurements with a processor of 6 cores and a card on PCIe 4.0 x4: operations (a multiplication and an addition are
// two) and bytes a second, and what every call takes. For FP32, then FP64
constexpr double HOST[] = {7.4e11, 3.5e11}, CARD[] = {3.0e13, 6.0e12};
constexpr double TRANSFER = 8.0e9, START[] = {0.8e-3, 1.5e-3};

}  // namespace

void* host_function(const char* name) {
    const HMODULE library = host_library();
    if (!library) {
        std::fprintf(stderr, "tt_winblas: tt_winblas_host.dll is missing beside tt_winblas.dll\n");
        std::abort();
    }
    if (void* found = reinterpret_cast<void*>(GetProcAddress(library, name))) {
        return found;
    }
    return reinterpret_cast<void*>(GetProcAddress(library, (std::string("scipy_") + name).c_str()));
}

std::mutex& card_mutex() {
    static std::mutex* mutex = new std::mutex;  // never destroyed: calls may come until the very end of a program
    return *mutex;
}

bool always() {
    static const bool set = is("TT_WINBLAS_CARD", "always");
    return set;
}

bool worth_it(int bytes, double operations, double numbers) { return worth_it(bytes, operations, operations, numbers); }

bool worth_it(int bytes, double host_operations, double card_operations, double numbers) {
    const int i = bytes == 8;
    return worth_sending(numbers * bytes, host_operations / HOST[i], START[i] + card_operations / CARD[i]);
}

bool worth_sending(double bytes, double host_seconds, double card_seconds) {
    static const bool never = is("TT_WINBLAS_CARD", "never");
    if (never || !card::usable()) {
        return false;
    }
    return always() || bytes / TRANSFER + card_seconds < host_seconds;
}

bool verbose() {
    static const bool yes = is("TT_WINBLAS_VERBOSE", "1") || is("TT_WINBLAS_VERBOSE", "2");
    return yes;
}

void refused(const char* why) {
    if (verbose()) {
        std::fprintf(stderr, "tt_winblas: this one is for the PC: %.300s\n", why);
    }
}

void failed(const char* why) {
    card::abandon();
    // Said in any case: the results stay right, but nobody would know why everything has become slow.
    std::fprintf(stderr, "tt_winblas: the card had an error, and the PC does all the work from now on: %.300s\n", why);
}

void ruined() {
    std::fprintf(stderr, "tt_winblas: that was while a result came back over its own input: this result is NaN\n");
}

namespace {
int64_t ticks() {
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return now.QuadPart;
}
}  // namespace

thread_local int Report::depth_ = 0;
thread_local bool Report::card_ = false;

Report::Report(char type, const char* name, Int a, Int b, Int c)
    : type_(type), name_(name), sizes_{a, b, c}, start_(verbose() ? ticks() : 0) {
    ++depth_;
    outer_ = std::exchange(card_, false);
}

Report::~Report() {
    static const bool all = is("TT_WINBLAS_VERBOSE", "2");
    if ((--depth_ == 0 || all) && verbose()) {
        LARGE_INTEGER frequency;
        QueryPerformanceFrequency(&frequency);
        const double ms = 1e3 * double(ticks() - start_) / double(frequency.QuadPart);
        std::fprintf(
            stderr, "tt_winblas: %*s%c%s(%d, %d, %d) %.2f ms on the %s\n", 2 * depth_, "", type_, name_, sizes_[0], sizes_[1], sizes_[2], ms,
            card_ ? "card" : "PC");
    }
    card_ |= outer_;
}

}  // namespace winblas

extern "C" {

void tt_winblas_use_device(int device) {
    winblas::try_card([&] {
        winblas::card::use(device);
        return true;
    });
}

int tt_winblas_open(void) {
    return winblas::try_card([] {
        winblas::card::open();
        return true;
    });
}

int tt_winblas_prepare(void) {
    return winblas::try_card([] {
        winblas::Real<float>::prepare();
        winblas::Real<double>::prepare();
        winblas::prepare_integers();
        winblas::card::finish();
        return true;
    });
}

void tt_winblas_close(void) {
    winblas::try_card([] {
        winblas::card::close();
        return true;
    });
}
}

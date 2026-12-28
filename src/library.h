// SPDX-License-Identifier: Apache-2.0
// What all functions of the library share: the library on the PC that does what the card is not for, and the decision
#pragma once

#include <cstdint>
#include <exception>
#include <mutex>
#include <new>

#include "card.h"

namespace winblas {

using Int = int32_t;  // of Fortran

// A function of the library on the PC, by its Fortran name ("dgemm_")
void* host_function(const char* name);
template <typename Function>
Function* on_host(const char* name) {
    return reinterpret_cast<Function*>(host_function(name));
}

// One thread at a time uses the card.
std::mutex& card_mutex();

// If the card is faster for that many operations, with that many numbers of `bytes` bytes to send and to fetch
bool always();  // if TT_WINBLAS_CARD asks for the card also where it is slower, for tests
bool worth_it(int bytes, double operations, double numbers);
// The same if the PC gets the result with fewer operations
bool worth_it(int bytes, double host_operations, double card_operations, double numbers);
// The same with the seconds that both need to compute, and the bytes on the way
bool worth_sending(double bytes, double host_seconds, double card_seconds);

// Writes a line for each call if the environment variable TT_WINBLAS_VERBOSE is 1; with 2 also for those that it makes itself
class Report {
public:
    Report(char type, const char* name, Int a, Int b, Int c);  // 'd', "gemm"
    Report(const char* name, Int a, Int b, Int c) : Report(name[0], name + 1, a, b, c) {}
    ~Report();
    static void on_card() { card_ = true; }  // did some of the call that is running

private:
    static thread_local int depth_;
    static thread_local bool card_;  // of the innermost call that is running
    char type_;
    const char* name_;
    Int sizes_[3];
    int64_t start_;
    bool outer_;
};

// Runs work() on the card; false if that went wrong, and then the PC has to do it
template <typename Work>
bool try_card(Work&& work);
void refused(const char* why);  // the PC does this one
void failed(const char* why);   // and everything from now on
void ruined();                  // nobody can do it any more

template <typename Work>
bool try_card(Work&& work) {
    std::lock_guard lock(card_mutex());
    if (!card::usable()) {
        return false;
    }
    try {
        const bool done = work();
        if (done) {
            Report::on_card();
        }
        return done;
    } catch (const Refused& e) {
        refused(e.what());
    } catch (const Ruined& e) {
        failed(e.what());
        ruined();
        return true;
    } catch (const std::bad_alloc&) {
        refused("the PC has no memory left for it");
    } catch (const std::exception& e) {
        failed(e.what());
    } catch (...) {
        failed("unknown error");
    }
    return false;
}
}  // namespace winblas

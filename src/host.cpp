// SPDX-License-Identifier: Apache-2.0
#include "host.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

namespace winblas::host {

// One for each core that has two hardware threads: they share what limits them here, the memory.
size_t threads() { return std::clamp(std::thread::hardware_concurrency() / 2, 2u, 8u); }

struct Work::State {
    std::function<void(size_t)> work;
    size_t n = 0;
    std::atomic<size_t> next{0};
    size_t done = 0;
    std::mutex mutex;
    std::condition_variable all;

    // Takes one part after the other until there are none left
    void help() {
        size_t count = 0;
        for (size_t i; (i = next.fetch_add(1)) < n; ++count) {
            work(i);
        }
        if (count) {
            std::lock_guard lock(mutex);
            if ((done += count) == n) {
                all.notify_all();
            }
        }
    }
};

namespace {

// Threads that live as long as the program: Windows ends them with it.
class Pool {
public:
    static Pool& get() {
        static Pool* pool = new Pool;
        return *pool;
    }
    void add(const std::shared_ptr<Work::State>& state) {
        {
            std::lock_guard lock(mutex_);
            jobs_.push_back(state);
        }
        ready_.notify_all();
    }

private:
    Pool() {
        for (size_t i = 0; i < threads(); ++i) {
            std::thread([this] { run(); }).detach();
        }
    }
    void run() {
        while (true) {
            std::shared_ptr<Work::State> job;
            {
                std::unique_lock lock(mutex_);
                ready_.wait(lock, [&] {
                    while (!jobs_.empty() && jobs_.front()->next >= jobs_.front()->n) {
                        jobs_.pop_front();
                    }
                    return !jobs_.empty();
                });
                job = jobs_.front();
            }
            job->help();
        }
    }
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::shared_ptr<Work::State>> jobs_;
};

}  // namespace

Work::Work(size_t n, std::function<void(size_t)> work) : state_(std::make_shared<State>()) {
    state_->work = std::move(work);
    state_->n = n;
    if (n) {
        Pool::get().add(state_);
    }
}

Work& Work::operator=(Work&& other) {
    wait();
    state_ = std::move(other.state_);
    return *this;
}

void Work::wait() {
    if (!state_) {
        return;
    }
    state_->help();
    std::unique_lock lock(state_->mutex);
    state_->all.wait(lock, [&] { return state_->done == state_->n; });
    lock.unlock();
    state_.reset();
}

namespace {

constexpr size_t PAGE = 4096, CELL = 64;  // bytes of a tile of words, and of the half of one of its rows, which lies in one piece
constexpr size_t CHUNK = 4 * 1024 * 1024;  // bytes that go to the card at a time: they stay in the cache of the processor

// Memory for chunks on their way. It is used again and again: memory that is new to a program is slow the first time.
char* staging(int which) {
    static std::vector<char> memory[2];
    auto& m = memory[which];
    if (m.empty()) {
        m.resize(CHUNK + PAGE);
    }
    return reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(m.data()) + PAGE - 1) / PAGE * PAGE);
}

// Runs of pages of a matrix that lie one behind the other in the memory of the card and go there in one piece
struct Run {
    size_t row, page, pages;  // the row of tiles, the first page in it, and how many; whole rows if page is 0
};

std::vector<Run> runs(const Matrix& m, uint32_t words, size_t page = PAGE) {
    const size_t wide = size_t{m.columns} * words, most = CHUNK / page;
    std::vector<Run> out;
    if (m.place.stride == m.columns && wide <= most) {
        const size_t rows = most / wide;
        for (size_t r = 0; r < m.rows; r += rows) {
            out.push_back({r, 0, std::min(rows, m.rows - r) * wide});
        }
        return out;
    }
    for (size_t r = 0; r < m.rows; ++r) {
        for (size_t p = 0; p < wide; p += most) {
            out.push_back({r, p, std::min(most, wide - p)});
        }
    }
    return out;
}

// Calls each(line, byte in the line, where that lies in the tile) for the cells of a page
template <typename Each>
inline void cells(size_t row, size_t page, Each&& each) {
    for (size_t face = 0; face < 4; ++face) {
        for (size_t r = 0; r < 16; ++r) {
            each(32 * row + 16 * (face / 2) + r, 2 * CELL * page + CELL * (face % 2), (16 * face + r) * CELL);
        }
    }
}

constexpr size_t TOGETHER = 16;  // pages that a thread takes at a time

template <typename Each>
Work over_pages(const Run& run, size_t wide, Each each, size_t size = PAGE) {
    return Work((run.pages + TOGETHER - 1) / TOGETHER, [=](size_t part) {
        for (size_t i = part * TOGETHER; i < std::min((part + 1) * TOGETHER, run.pages); ++i) {
            each(run.row + (run.page + i) / wide, (run.page + i) % wide, i * size);
        }
    });
}

uint64_t offset_of(const Matrix& m, const Run& run, uint32_t words, size_t page = PAGE) {
    return ((m.place.offset + uint64_t{run.row} * m.place.stride) * words + run.page) * page;
}

}  // namespace

template <typename T>
void send(const Lines<const T>& x, const Matrix& to) {
    const size_t wide = size_t{to.columns} * WORDS<T>, bytes = x.length * sizeof(T);
    const auto pack = [=](const Run& run, char* memory) {
        return over_pages(run, wide, [=](size_t row, size_t page, size_t at) {
            const size_t count = x.count;
            const auto from = [&](size_t line) { return reinterpret_cast<const char*>(x.line(line)); };
            const bool inside = 32 * row + 32 <= count && 2 * CELL * (page + 1) <= bytes;
            cells(row, page, [&](size_t line, size_t byte, size_t place) {
                char* target = memory + at + place;
                if (inside) {
                    std::memcpy(target, from(line) + byte, CELL);
                    return;
                }
                const size_t n = line < count && byte < bytes ? std::min(CELL, bytes - byte) : 0;
                if (n) {
                    std::memcpy(target, from(line) + byte, n);
                }
                std::memset(target + n, 0, CELL - n);
            });
        });
    };
    const auto all = runs(to, WORDS<T>);
    Work work = pack(all[0], staging(0));
    for (size_t i = 0; i < all.size(); ++i) {
        work.wait();
        if (i + 1 < all.size()) {
            work = pack(all[i + 1], staging((i + 1) % 2));
        }
        card::write(*to.place.buffer, offset_of(to, all[i], WORDS<T>), all[i].pages * PAGE, staging(i % 2));
    }
}

template <typename T>
static void fetch(const Matrix& from, const Lines<T>& to, T alpha, T beta, bool& begun) {
    const size_t wide = size_t{from.columns} * WORDS<T>;
    constexpr size_t N = CELL / sizeof(T);
    const auto unpack = [=](const Run& run, const char* memory) {
        return over_pages(run, wide, [=](size_t row, size_t page, size_t at) {
            cells(row, page, [&](size_t line, size_t byte, size_t place) {
                const size_t column = byte / sizeof(T);
                if (line >= to.count || column >= to.length) {
                    return;
                }
                const T* x = reinterpret_cast<const T*>(memory + at + place);
                T* y = to.line(line) + column;
                const size_t n = std::min(N, to.length - column);
                if (n == N) {  // whole cells: loops of a fixed length become vector instructions
                    if (beta == 0 && alpha == 1) {
                        std::memcpy(y, x, CELL);
                    } else if (beta == 0) {
                        for (size_t i = 0; i < N; ++i) y[i] = alpha * x[i];
                    } else {
                        for (size_t i = 0; i < N; ++i) y[i] = alpha * x[i] + beta * y[i];
                    }
                    return;
                }
                for (size_t i = 0; i < n; ++i) {
                    y[i] = beta == 0 ? alpha * x[i] : alpha * x[i] + beta * y[i];
                }
            });
        });
    };
    const auto all = runs(from, WORDS<T>);
    Work work;
    for (size_t i = 0; i < all.size(); ++i) {
        card::read(*from.place.buffer, offset_of(from, all[i], WORDS<T>), all[i].pages * PAGE, staging(i % 2));
        begun = true;
        work = unpack(all[i], staging(i % 2));  // waits for the last one first
    }
}

template <typename T>
void fetch(const Matrix& from, const Lines<T>& to, T alpha, T beta) {
    bool begun = false;  // if numbers have been written
    try {
        fetch<T>(from, to, alpha, beta, begun);
    } catch (const std::exception& e) {
        if (!begun || beta == 0) {
            throw;
        }
        for (size_t line = 0; line < to.count; ++line) {
            std::fill_n(to.line(line), to.length, std::numeric_limits<T>::quiet_NaN());
        }
        throw Ruined(e.what());
    }
}

// `block` writes 16 by 16 bytes, and `one` is one of them
template <typename X, typename Block, typename One>
static void send_bytes(const X& x, const Matrix& to, const Block& block, const One& one) {
    constexpr size_t SIZE = page_size(Kind::BYTES), FACE = 16;
    const auto pack = [&](const Run& run, char* memory) {
        return over_pages(run, to.columns, [&, memory](size_t row, size_t column, size_t at) {
            for (size_t face = 0; face < 4; ++face) {
                uint8_t* target = reinterpret_cast<uint8_t*>(memory) + at + face * FACE * FACE;
                const size_t line = 32 * row + FACE * (face / 2), place = 32 * column + FACE * (face % 2);
                if (line + FACE <= x.count && place + FACE <= x.length) {
                    block(line, place, target);
                    continue;
                }
                for (size_t i = 0; i < FACE * FACE; ++i) {
                    const size_t r = line + i / FACE, c = place + i % FACE;
                    target[i] = r < x.count && c < x.length ? one(r, c) : 0;
                }
            }
        }, SIZE);
    };
    const auto all = runs(to, 1, SIZE);
    Work work = pack(all[0], staging(0));
    for (size_t i = 0; i < all.size(); ++i) {
        work.wait();
        if (i + 1 < all.size()) {
            work = pack(all[i + 1], staging((i + 1) % 2));
        }
        card::write(*to.place.buffer, offset_of(to, all[i], 1, SIZE), all[i].pages * SIZE, staging(i % 2));
    }
}

void send(const bytes::Lines<uint8_t>& x, const Matrix& to) {
    send_bytes(
        x, to, [&](size_t line, size_t place, uint8_t* target) { bytes::block(x, line, place, target); },
        [&](size_t line, size_t place) { return static_cast<uint8_t>(*x.at(line, place) ^ x.flip); });
}
void send(const bytes::Lines<int16_t>& x, uint32_t byte, const Matrix& to) {
    send_bytes(
        x, to, [&](size_t line, size_t place, uint8_t* target) { bytes::block(x, byte, line, place, target); },
        [&](size_t line, size_t place) { return static_cast<uint8_t>((*x.at(line, place) + 32768) >> 8 * byte); });
}
void send(const bytes::Lines<int32_t>& x, uint32_t byte, const Matrix& to) {
    send_bytes(
        x, to, [&](size_t line, size_t place, uint8_t* target) { bytes::block(x, byte, line, place, target); },
        [&](size_t line, size_t place) { return static_cast<uint8_t>((int64_t{*x.at(line, place)} - x.flip) >> 8 * byte); });
}

void fetch(const Matrix& from, uint32_t words, size_t rows, size_t columns, const Each& each, Reached& reached) {
    const size_t size = words * PAGE;
    const auto all = runs(from, 1, size);
    Work work;
    for (size_t i = 0; i < all.size(); ++i) {
        const char* memory = staging(i % 2);
        // If the next line throws, `work` waits for the run before this one on its way out.
        reached = {static_cast<uint32_t>(all[i].row), static_cast<uint32_t>(all[i].page)};
        card::read(*from.place.buffer, offset_of(from, all[i], 1, size), all[i].pages * size, staging(i % 2));
        // Waits for the last one first
        work = over_pages(all[i], from.columns, [&each, rows, columns, memory](size_t row, size_t page, size_t at) {
            cells(row, page, [&](size_t line, size_t byte, size_t place) {
                const size_t column = byte / 4;
                if (line < rows && column < columns) {
                    each(line, column, reinterpret_cast<const int32_t*>(memory + at + place), std::min<size_t>(16, columns - column));
                }
            });
        }, size);
    }
}

template void send<float>(const Lines<const float>&, const Matrix&);
template void send<double>(const Lines<const double>&, const Matrix&);
template void fetch<float>(const Matrix&, const Lines<float>&, float, float);
template void fetch<double>(const Matrix&, const Lines<double>&, double, double);

}  // namespace winblas::host

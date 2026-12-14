// include/basalt/core/expert_readers.hpp - the threads that read the experts from their files.
//
// Timelines:
//   - RoleReaders: the decode thread fills `batch` and `left_of` between finish() and start(), then waits per blob
//     (wait/ready); kRoleReaders threads claim the tasks.  Everything but the static counters is under `mu`.
//   - AheadReaders: the read-ahead worker pushes items, the decode thread promotes, waits for and cancels them, and
//     the reader threads take them.  The queue and `started` are under `mu`; a slot's chunks left (`left`, owned
//     by the source) are atomics, read without the lock.
//   - read_file_pieces: called from any thread; each thread keeps its own span buffer.
#pragma once

#include "basalt/core/expert_source.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::core {

/// `p`'s unbuffered descriptor could not deliver the bytes it was asked for: the file reads buffered from now on.
/// One failure is enough, because retrying the same descriptor on every job is what turns a refused read into a
/// per-job mapping copy. The descriptor stays open (it is the map's file); only the readers stop choosing it.
void demote_direct(const FilePiece& p, const char* why);

/// Reads the pieces of one blob (`n` ranges of one file) into `dst`.  The pieces are read as one span of the file: one
/// unbuffered read where `direct` is open, through a per-thread aligned buffer, and each piece is copied from it.  A
/// span the read cannot complete is copied from the mapping instead, and the call returns false.
bool read_file_pieces(const FilePiece* parts, int n, uint8_t* dst);

// The threads that read one batch of staged roles, while the caller goes on: blob i's roles are read once wait(i)
// returns.  Each role is read through the buffered descriptor, so the file cache serves what it holds, as the
// mapping would.
struct RoleReaders {
    struct Task {
        FilePiece p;
        uint8_t* dst = nullptr;
        int blob = 0;
        // direct form (the application cache): one aligned chunk [ca, cb) of the expert's span, read unbuffered and
        // scattered into the blob's three roles
        bool chunk = false;
        uint64_t ca = 0, cb = 0;
        FilePiece pc[3];
    };
    struct ChunkBuf {
        uint8_t* data = nullptr;
        uint64_t cap = 0;
        ~ChunkBuf();
    };
    static inline std::atomic<uint64_t> chunks_ok{0}, chunks_fallback{0};
    // Where a fill's latency goes (the application-cache log line): all fields under `mu`.
    using Clock = std::chrono::steady_clock;
    Clock::time_point t0;                 ///< the batch was started
    uint64_t st_fill_us = 0, st_fills = 0, st_fill_max_us = 0;   ///< issue -> every task of the blob read
    uint64_t st_claim_us = 0, st_read_us = 0, st_tasks = 0;      ///< per task: queued, then read
    uint64_t seen_fill_us = 0, seen_fills = 0, seen_claim_us = 0, seen_read_us = 0, seen_tasks = 0;
    static uint64_t us_of(Clock::duration d) {
        return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(d).count();
    }
    /// The averages since the last call (ms): a fill from the batch's start to its last task, the queueing and
    /// reading of one task, and how many fills that was.
    void take_fill_stats(double& fill_ms, double& fill_max_ms, double& claim_ms, double& read_ms, uint64_t& fills,
                         uint64_t& tasks);
    /// The pieces' bytes read through the buffered descriptors, each from the mapping when its read fails.
    static void read_roles(const FilePiece* pc, int n, uint8_t* dst);
    static void read_chunk(const Task& t);
    explicit RoleReaders(int n);
    ~RoleReaders();
    static void read(const Task& t);
    void work();
    // the caller fills `batch` and `left_of` (its tasks per blob), then starts it
    void start();
    void wait(int i);
    bool ready(int i);
    // every task read, the batch emptied for the next
    void finish();
    std::vector<Task> batch;    // written by the caller between finish() and start()
    std::vector<int> left_of;   // per blob, its tasks not yet read
    size_t next = 0, left = 0;
    bool live = false, quit = false;   // live: between start() and finish(), the only time a task is claimed
    std::atomic<int>* busy = nullptr;   // the needed reads not yet done (the read-ahead yields to them)
    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::vector<std::thread> threads;
};

// The read-ahead's threads: each takes one queued chunk of a predicted blob and reads it into the blob's cache slot.
// The queue is ordered by target layer (the nearest first).  The needed reads go first: while any is in flight
// (`busy`), at most `cap_busy` chunks of the read-ahead are, else `cap_idle`; a promoted blob (a layer asked for it
// while it was still queued) goes to the front and ignores the caps.  A slot's chunks left (`left`, owned by the
// source) reach 0 when its blob is whole; a queued blob none of whose chunks has started can be dropped.
struct AheadReaders {
    struct Item {
        RoleReaders::Task t;
        int slot = -1;
        int64_t layer = 0;
        bool urgent = false;
    };
    AheadReaders(int n, std::atomic<int>* l, size_t slots, const std::atomic<int>* b, int cb, int ci);
    ~AheadReaders();
    bool may_start() const;
    void work();
    void push(const std::vector<Item>& items);
    /// Moves the queued chunks of `slot` to the front, past the caps.
    void promote(int slot);
    void wait(int slot);
    bool ready(int slot) const { return left[slot].load(std::memory_order_acquire) == 0; }
    /// Removes the queued chunks of each slot `drop(slot)` names whose read has not started; their slots go to `freed`.
    template <class F> void cancel(F drop, std::vector<int>& freed) {
        std::lock_guard<std::mutex> g(mu);
        size_t w = 0;
        for (size_t r = 0; r < q.size(); ++r) {
            const int sl = q[r].slot;
            if (started[(size_t) sl] == 0 && drop(sl)) {
                if (left[sl].exchange(0, std::memory_order_acq_rel) != 0) freed.push_back(sl);
                continue;
            }
            q[w++] = q[r];
        }
        q.resize(w);
    }
    std::atomic<int>* left;
    std::vector<uint8_t> started;   ///< per slot: one of its chunks was taken (under mu)
    const std::atomic<int>* busy;
    int cap_busy, cap_idle, inflight = 0;
    uint64_t promoted = 0;
    std::deque<Item> q;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::vector<std::thread> threads;
};

}  // namespace basalt::core

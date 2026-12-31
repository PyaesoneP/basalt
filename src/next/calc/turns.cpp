// src/next/calc/turns.cpp - see turns.hpp.
#include "next/calc/turns.hpp"

#include "basalt/kernels/sampler.hpp"
#include "program/serve/logprobs.hpp"

#include <algorithm>
#include <charconv>
#include <format>

namespace basalt::next {
namespace {

constexpr double kLeast = 250, kMost = 1000;   // ms: a client sees its reply move
constexpr double kOfTurn = 0.05;               // of a turn goes to the change, within these

/// The number at `from`, which moves past it; -1 when there is none.
int64_t number_at(const std::string& line, size_t& from) {
    while (from < line.size() && line[from] == ' ') ++from;
    int64_t n = -1;
    const auto read = std::from_chars(line.data() + from, line.data() + line.size(), n);
    if (read.ec != std::errc() || n < 0) return -1;
    from = (size_t) (read.ptr - line.data());
    return n;
}

}  // namespace

SlotRequest slot_request(const std::string& line, int slots) {
    SlotRequest r;
    const bool pictures = line.starts_with("BGENI ");
    size_t at = pictures ? 6 : 5;
    const int64_t slot = number_at(line, at);
    size_t after = at;
    if (slot < 0 || slot >= slots || number_at(line, after) < 1) {
        r.error = std::format("BGEN: no such free slot (--batch {}) or a bad max_new", slots);
        return r;
    }
    r.slot = (int) slot, r.line = (pictures ? "GENI" : "GEN") + line.substr(at);
    return r;
}

int slot_named(const std::string& line) {
    size_t at = std::min(line.find(' '), line.size());
    return (int) std::min<int64_t>(number_at(line, at), 1 << 20);
}

std::string match_line(uint64_t handle, int slots) {
    std::string line = std::format("PMATCH {}", handle);
    for (int i = 0; i < slots; ++i) line += " 0:0";
    return line + "\n";
}

bool turn_is_over(double ran, double change) { return ran >= std::clamp(change / kOfTurn, kLeast, kMost); }

std::string slot_lines(int slot, const int32_t* picks, const Sent& s, const float* logprobs, int top) {
    if (s.count == 0) return {};
    std::string out, ids = std::format("BT {}", slot);
    for (int i = 0; i < s.count; ++i) {
        const int32_t id = picks[s.first + i];
        if (logprobs != nullptr)
            out += std::format("BP {}{}\n", slot, program::serve::logprob_fields(logprobs + (size_t) i * kernels::kLogprobStride, id, top));
        ids += std::format(" {}", id);
    }
    return out + ids + "\n";
}

std::string yield_line(int slot, const Report& r) { return r.yielded < 0 ? "" : std::format("YIELDED {} {}\n", slot, r.yielded); }

std::string slot_done_line(int slot, const Report& r) {
    return std::format("BDONE {} {} {} {:.1f} {} {} {}\n", slot, r.made, r.finish, r.decode_ms, r.accepted, r.offered, r.windows);
}

}  // namespace basalt::next

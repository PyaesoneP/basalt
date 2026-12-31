// src/next/calc/memory.hpp - a layout's buffers, one after another.
#pragma once

#include "next/data/memory.hpp"

namespace basalt::next {

constexpr uint64_t round_up(uint64_t n, uint64_t to) { return (n + to - 1) / to * to; }

/// Room for `n` values, the cursor moved past it.
template <class T> T* take(Cursor& c, int64_t n) {
    T* const p = reinterpret_cast<T*>(c.at);
    c.at += round_up((uint64_t) n * sizeof(T), kAlign);
    return p;
}

/// The bytes `lay(cursor)` hands out.
template <class F> uint64_t measure(F&& lay) {
    Cursor c;
    lay(c);
    return c.at;
}

}  // namespace basalt::next

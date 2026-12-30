// src/next/calc/turns.hpp - batch slots: replies under way take turns on the card, whole windows at a time.
#pragma once

#include "next/data/engine.hpp"
#include "next/data/reply.hpp"
#include "next/data/report.hpp"

#include <string>

namespace basalt::next {

/// What a slot's command asks for: BGEN <slot> <max_new> ..., BGENI.
struct SlotRequest {
    int slot = -1;
    std::string line;      ///< the same request without one: GEN <max_new> ..., GENI
    std::string error;     ///< why it is none
};
SlotRequest slot_request(const std::string& line, int slots);
/// The slot a command names as its only word: BSTOP <slot>, BYIELD <slot>; -1: none.
int slot_named(const std::string& line);

/// Whether a reply that has had the card for `ran` ms gives it to the next one, when the change takes `change` ms.
bool turn_is_over(double ran, double change);

/// A window's tokens for the client of a slot, their log probabilities (null: not asked for) ahead of them.
std::string slot_lines(int slot, const int32_t* picks, const Sent& s, const float* logprobs, int top);
/// What a read that gave way to a shorter one, asked for `slot`, says of how far it came; nothing of another one.
std::string yield_line(int slot, const Report& r);
/// The end of a slot's reply.
std::string slot_done_line(int slot, const Report& r);

}  // namespace basalt::next

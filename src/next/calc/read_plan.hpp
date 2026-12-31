// src/next/calc/read_plan.hpp - which rows of a prompt the card reads together.
#pragma once

#include "next/data/engine.hpp"
#include "next/data/read.hpp"

namespace basalt::next {

/// `n` rows at `pos` in groups of up to `chunks` chunks of up to `rows` rows, a chunk ending at each of `stops` (sorted,
/// inside the read). `group`: the rows of a group at most, a chunk's or more.
std::vector<ReadGroup> plan_read(int64_t pos, int64_t n, const std::vector<int64_t>& stops, int rows, int chunks, int64_t group = INT64_MAX);
/// The `rows` at `pos` cut at each of `stops` that lies among them or at their end.
std::vector<Stretch> stretches(int64_t pos, int rows, const Stops& stops);
/// The rows of RAM the read's widest group takes: a chunk has a whole chunk's room.
int64_t read_ram_rows(const std::vector<ReadGroup>& groups, int rows);

}  // namespace basalt::next

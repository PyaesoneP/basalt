// src/next/data/parking.hpp - conversations that wait in RAM or on disk while another one has the card.
#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace basalt::next {

/// The rows of one cache below a position, where the engine has them: its keys, values, their scales, and an index over them.
struct CacheRows {
    struct Array {
        uint8_t* at = nullptr;
        uint64_t bytes = 0;
    };
    int format = 0;                              ///< of the keys and values, by the model's own numbers
    int64_t rows = 0, page = 1;                  ///< whole pages of rows
    int64_t heads = 0, head_dim = 0;
    int64_t index_rows = 0, index_dim = 0;       ///< 0: it has no index
    Array keys{}, values{}, key_scales{}, value_scales{}, index{};
    std::array<Array, 5> arrays() const { return {keys, values, key_scales, value_scales, index}; }
};

/// Bytes between a cache and the caller's RAM.
struct RowCopy {
    uint8_t *cache = nullptr, *ram = nullptr;
    uint64_t bytes = 0;
};

struct ParkingRules {
    uint64_t ram = 0, disk = 0;     ///< bytes of each shelf (0: there is none)
    int64_t most = 0;               ///< conversations in RAM
    uint64_t left_free = 0;         ///< RAM a copy leaves to the rest of the machine
    int64_t least = 0;              ///< tokens; a shorter conversation is not kept
    std::string folder;             ///< the disk's
};

enum class Shelf : uint8_t { None, Ram, Disk };

/// A conversation that gives way.
struct Leaving {
    int64_t tokens = 0;
    int64_t deepest = 0;            ///< the tokens of its last checkpoint (0: it has none)
    int64_t kept = 0;               ///< what the request goes on from of it (0: another conversation comes)
    int64_t on_disk = 0;            ///< the longest start of it the disk holds
};

}  // namespace basalt::next

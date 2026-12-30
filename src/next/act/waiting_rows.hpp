// src/next/act/waiting_rows.hpp - page-locked RAM for a prompt's rows while they wait for the next layer.
//
// The application cache's lendable segment where it is large enough, else memory of its own.
#pragma once

#include "basalt/core/file_expert_source.hpp"
#include "next/act/device.hpp"

namespace basalt::next {

class WaitingRows {
public:
    explicit WaitingRows(core::FileExpertSource& src) : src_(src) {}
    ~WaitingRows() { close(); }
    /// Throws a refused Failure when there is no room.
    void* open(uint64_t bytes);
    void close();

private:
    core::FileExpertSource& src_;
    bool lent_ = false;
    Region own_;
};

}  // namespace basalt::next

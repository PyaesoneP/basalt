// src/next/act/waiting_rows.cpp - see waiting_rows.hpp.
#include "next/act/waiting_rows.hpp"

namespace basalt::next {

void* WaitingRows::open(uint64_t bytes) {
    close();
    if (void* const at = src_.lend(bytes); at != nullptr) {
        lent_ = true;
        return at;
    }
    try {
        own_ = Region::on_host(bytes, Host::Pinned, "no RAM for the prompt's rows (lower --prefill-layer-major)");
    } catch (const Failure& f) {
        throw Failure(f.what(), true);
    }
    return own_.as();
}

void WaitingRows::close() {
    if (lent_) src_.return_lent();
    lent_ = false;
    own_ = {};
}

}  // namespace basalt::next

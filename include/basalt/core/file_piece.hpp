// include/basalt/core/file_piece.hpp - one range of an expert blob in a model file.
#pragma once

#include <atomic>
#include <cstdint>

namespace basalt::core {

/// One range of a blob that the model file holds in pieces (EXL3: each role is a range of a checkpoint file): `bytes` at
/// `offset` of the open file `fd`, placed at byte `dst` of the blob.  `mapped` is the same range in the mapping, and
/// `direct` is an unbuffered descriptor of that file (-1 when the file system refuses one).
struct FilePiece {
    int fd = -1;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint64_t dst = 0;
    const uint8_t* mapped = nullptr;
    int direct = -1;
    /// The file's unbuffered descriptor as it stands now: -1 once a read through it failed, so later pieces of the
    /// file read buffered instead of retrying a read the file system refuses. The pieces of one file share it; a
    /// reader takes `direct` from here, right before the read, rather than from a value a task captured earlier.
    /// Not const: a reader that fails a read through the descriptor demotes it here, once, for every piece.
    std::atomic<int>* direct_live = nullptr;
};

}  // namespace basalt::core

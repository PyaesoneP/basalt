// include/basalt/core/conversation_container.hpp - the conversation store's file format (inside core only).
//
// Three kinds of file share one container (little-endian, every offset a multiple of 4096):
//   header (4096 B)       magic, version, file kind, identity, keys, geometry, counts, table and hash-table places
//   section table         one Section per payload part: kind, owner (a checkpoint, the live state, a K/V layer),
//                         offset, bytes, its first block hash, kind fields (a K/V layer's format and extents)
//   block hashes          one per 1 MiB block of every section, in section order
//   payload               each section at its own aligned offset, zero padded to 4096
// Writing: a file's sections are Srcs (where each part's bytes come from); write_container lays them out, hashes
// them and writes the file through a temporary one.  Reading: read_index checks a file's header, table and hashes;
// read_parts reads the sections a load asks for and checks each block against its hash.  What a conversation stores
// in its files, and when, is ConversationStore's (conversation_store.cpp).
#pragma once

#include "basalt/core/conversation_store.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

// one aligned buffer, freed on scope exit
struct ConversationStoreBuffer {
    void* p = nullptr;
    explicit ConversationStoreBuffer(size_t n) : p(basalt::platform::DirectFile::alloc_aligned(n)) {}
    ~ConversationStoreBuffer() { basalt::platform::DirectFile::free_aligned(p); }
    ConversationStoreBuffer(const ConversationStoreBuffer&) = delete;
    ConversationStoreBuffer& operator=(const ConversationStoreBuffer&) = delete;
    uint8_t* data() const { return static_cast<uint8_t*>(p); }
};

namespace conversation_file {

constexpr char kMagic[8] = {'B', 'A', 'S', 'A', 'L', 'T', 'C', 'V'};
constexpr uint64_t kAlign = 4096;
constexpr uint64_t kBlock = 1ull << 20;    // one hash per block
constexpr uint64_t kStage = 8ull << 20;    // one write
constexpr uint64_t kPiece = 4ull << 20;    // one read
constexpr int kReaders = 8;                // reads in flight
constexpr uint32_t kLive = 0xFFFFFFFFu;
const char* const kExt = ".bcs";

enum FileKind : uint32_t { kConversationFile = 0, kBlockFile = 1, kStateFile = 2 };

enum Kind : uint32_t {
    kIds = 1, kImgs = 2, kCheck = 3, kRefs = 4,
    kGdn = 10, kPle = 11, kTails = 12, kDead = 13, kBlockPos = 14,
    kKvHead = 20, kK = 21, kV = 22, kKs = 23, kVs = 24, kPooled = 25, kKvRate = 26,
};

struct Header {
    char magic[8];
    uint32_t version, header_bytes;
    uint32_t file_kind, cvec;
    uint64_t identity, key, prefix_key, file_bytes;
    int64_t geometry[18];
    int64_t layer_lo, layer_hi;
    int64_t n_ids, n_imgs, n_checks, n_kv;
    int64_t block_cells, n_blocks, position;   // a block's index, a state's tokens
    uint32_t n_sections, pad;
    uint64_t table_offset, table_bytes, hash_offset, hash_count;
    uint64_t table_hash, hashes_hash, header_hash;
};
static_assert(sizeof(Header) <= kAlign, "the header fits its block");

struct Section {
    uint32_t kind, index;
    uint64_t offset, bytes, first_hash;
    int64_t meta[8];
};
static_assert(sizeof(Section) == 96, "a fixed section record");


inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }
inline uint64_t blocks_of(uint64_t bytes) { return bytes == 0 ? 0 : (bytes - 1) / kBlock + 1; }

inline bool add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline bool mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

// the K/V shapes a conversation file records (its kKvRate sections): a layer's bytes per cell (k, v and their
// scales) and per pooled row
struct Rate {
    uint64_t cell[4] = {0, 0, 0, 0};
    uint64_t row = 0;
};

using Aligned = ConversationStoreBuffer;

std::string hex16(uint64_t v);
// an open file for positional reads: unbuffered when the platform gives that, else cached
struct ReadFd {
    int fd = -1;
    explicit ReadFd(const std::string& path) {
        fd = basalt::platform::open_unbuffered(path);
        if (fd < 0) fd = basalt::platform::open_fd_utf8(path);
    }
    ~ReadFd() { close(); }
    void close() {   // before the file is removed: an open file cannot be deleted everywhere
        basalt::platform::close_fd(fd);
        fd = -1;
    }
    ReadFd(const ReadFd&) = delete;
    ReadFd& operator=(const ReadFd&) = delete;
};

// file names: `<identity>-<key>.bcs` a conversation, `<identity>-b<key>.bcs` a block, `<identity>-s<key>.bcs` a state
std::string conversation_name(uint64_t identity, uint64_t key);
std::string part_name(uint64_t identity, char kind, uint64_t key);
// Name parts: `<16 hex>-<16 hex>.bcs` a conversation, `<16 hex>-b<16 hex>.bcs` a block, `-s` a state.
enum class NameKind { kOther, kConversation, kBlock, kState };
NameKind name_kind(const std::string& name, const std::string& prefix);

// the key of a token prefix: its tokens, the pictures that start in it and the control-vector state
uint64_t key_of(const int32_t* ids, size_t n, const std::vector<ConversationImageKey>& imgs, bool cvec);
uint64_t key_of(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec);
// the images of `all` that start before `tokens`
std::vector<ConversationImageKey> imgs_below(const std::vector<ConversationImageKey>& all, int64_t tokens);
// a part file's key: its token prefix and its bytes (the sections' shapes and their block hashes)
uint64_t content_key(const std::vector<Section>& table, const std::vector<uint64_t>& hashes, uint64_t prefix_key);

// one section to write and where its bytes come from
struct Src {
    Section s{};
    std::function<void(uint64_t, uint8_t*, uint64_t)> copy;            // (offset, destination, count)
    std::function<const uint8_t*(uint64_t, uint64_t)> view;            // the bytes in place when contiguous, or null
};
using Srcs = std::vector<Src>;

Section& add(Srcs& v, uint32_t kind, uint32_t index, uint64_t n, std::function<void(uint64_t, uint8_t*, uint64_t)> copy,
             std::function<const uint8_t*(uint64_t, uint64_t)> view = nullptr);
// a K/V buffer's bytes from `base` on
Section& add_kv(Srcs& v, uint32_t kind, uint32_t index, uint64_t n, const ConversationBuffer* buf, uint64_t base);
void add_state(Srcs& v, const ConversationCheckpoint& c, uint32_t index);
// the table of `srcs` with each section's first block hash; the number of block hashes
uint64_t number_blocks(Srcs& srcs);
std::vector<Section> table_of(const Srcs& srcs);
// the block hashes of `srcs` (numbered): read in place where the source is contiguous, else copied to `stage`
void hash_srcs(const Srcs& srcs, Aligned& stage, std::vector<uint64_t>& hashes);
// Writes `srcs` (numbered) under `h` (kind, identity, keys and counts set) to `path` through a temporary file in the
// same directory.  `hashes`: the block hashes when known, else computed on the way.  The file's size in `file_bytes`.
bool write_container(const std::string& path, Header h, Srcs& srcs, std::vector<uint64_t>* known, Aligned& stage,
                     uint64_t& file_bytes, std::string& error);

// an open file of a read: its descriptor and block hashes
struct Source {
    int fd = -1;
    const std::vector<uint64_t>* hashes = nullptr;
};

// One part to read: section bytes [0, need) of file `file` into `dst(offset, src, n)`, verified block by block.
struct Part {
    size_t file = 0;
    const Section* s = nullptr;
    uint64_t need = 0;
    std::function<void(uint64_t, const uint8_t*, uint64_t)> dst;
};

bool read_exact(int fd, void* dst, uint64_t n, uint64_t off);
// header, table and hashes of an open file; false when any check fails
bool read_index(int fd, uint64_t file_bytes, Header& h, std::vector<Section>& table, std::vector<uint64_t>& hashes,
                std::string& error);
// Reads the parts with a few threads (each its own aligned buffer of kPiece bytes from `bufs`, allocated on first
// use and kept); false at the first failed read or block hash, with the file it was in.
bool read_parts(const std::vector<Source>& files, const std::vector<Part>& parts, uint64_t& bytes_read,
                std::string& error, size_t& bad_file, std::vector<std::unique_ptr<Aligned>>& bufs);

}  // namespace conversation_file
}  // namespace basalt::core

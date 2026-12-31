// src/next/act/files.cpp - see files.hpp.
#include "next/act/files.hpp"

#include "basalt/platform/file.hpp"
#include "next/act/failure.hpp"

#include <cstdio>

namespace basalt::next {

std::vector<uint8_t> read_file(const std::string& name) {
    std::vector<uint8_t> bytes;
    std::FILE* const f = platform::open_file_utf8(name, "rb");
    if (f == nullptr) throw Failure("cannot open " + name, true);
    uint8_t part[1 << 16];
    for (size_t got; (got = std::fread(part, 1, sizeof part, f)) > 0;) bytes.insert(bytes.end(), part, part + got);
    std::fclose(f);
    return bytes;
}

void write_file(const std::string& name, const std::vector<uint8_t>& bytes) {
    std::FILE* const f = platform::open_file_utf8(name, "wb");
    const bool written = f != nullptr && std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    if (f == nullptr || std::fclose(f) != 0 || !written) throw Failure("cannot write " + name, true);
}

}  // namespace basalt::next

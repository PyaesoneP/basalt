#include "models/qwen4exp/prefill/staging.hpp"

#include "basalt/platform/direct_file.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr size_t kBytes = 8192;

bool make_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    std::vector<uint8_t> data(kBytes);
    for (size_t i = 0; i < kBytes; ++i) data[i] = (uint8_t) (i * 31 + 7);
    const bool ok = std::fwrite(data.data(), 1, kBytes, f) == kBytes;
    std::fclose(f);
    return ok;
}

}  // namespace

int main() {
    int failures = 0;
    auto check = [&](const char* name, bool ok) {
        std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
        if (!ok) ++failures;
    };

    const std::string path = basalt::platform::temp_dir() + "/prefill_stager_direct_test.bin";
    check("fixture", make_file(path));
    const int fd = basalt::platform::open_fd_utf8(path);
    check("open", fd >= 0);

    basalt::prefill::DirectFdCache cache;
    const int direct = cache.get(fd);
    check("direct descriptor", direct >= 0);
    check("cached descriptor", cache.get(fd) == direct);
    check("no descriptor", cache.get(-1) == -1);

    uint8_t* buf = (uint8_t*) basalt::platform::DirectFile::alloc_aligned(kBytes);
    check("aligned buffer", buf != nullptr);
    if (buf != nullptr) {
        std::memset(buf, 0, kBytes);
        basalt::prefill::Stager::Job job{nullptr, kBytes, direct, 0};
        check("unbuffered read", basalt::prefill::Stager::read_file(job, buf));
        bool same = true;
        for (size_t i = 0; i < kBytes; ++i) same = same && buf[i] == (uint8_t) (i * 31 + 7);
        check("read bytes", same);
        basalt::platform::DirectFile::free_aligned(buf);
    }

    basalt::platform::close_fd(fd);
    std::remove(path.c_str());
    return failures == 0 ? 0 : 1;
}

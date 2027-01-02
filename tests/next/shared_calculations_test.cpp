// Tests for calculations shared by basalt-next's serving paths.
#include "next/act/console_stats.hpp"
#include "next/calc/drafting.hpp"
#include "next/calc/logprobs.hpp"
#include "next/calc/prefix_anchor.hpp"
#include "next/calc/prompt_parts.hpp"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::next;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failures; } } while (0)

int main() {
    CHECK(drafts_ahead(1, 0) == 0 && drafts_ahead(1, 1) == 0);
    CHECK(drafts_ahead(1, 2) == 1 && drafts_ahead(5, 8) == 5 && drafts_ahead(10, 8) == 7);

    const std::vector<int64_t> ids{1, 9, 2, 3, 4};
    CHECK(root_boundary(ids, 4, 9, 3, 2) == -1);
    CHECK(root_boundary(ids, 4, 9, 3, 5) == -1);
    CHECK(root_boundary(ids, 4, 9, -1, 1) == 1);

    const std::map<int32_t, std::string> bytes{{9, "s"}, {1, "a"}, {2, "b"}, {3, "ab"}, {4, "c"}};
    const auto text = [&](int32_t id) -> std::string_view {
        const auto it = bytes.find(id);
        return it == bytes.end() ? std::string_view() : std::string_view(it->second);
    };
    const std::vector<int32_t> held{9, 1, 2}, prompt{9, 3, 4};
    const HeldMeet meet = meet_held(prompt.data(), 3, held.data(), 3, true, text);
    CHECK(meet.held == 3 && meet.resume == 2 && meet.respelled());
    std::vector<int32_t> out;
    splice_held(held.data(), meet, prompt.data(), 3, out);
    CHECK(out == std::vector<int32_t>({9, 1, 2, 4}));
    CHECK(respell_fits(7, 6, 16, 31) && !respell_fits(7, 6, 16, 30));

    std::vector<float> row(kernels::kLogprobStride, 0.0f);
    row[0] = -0.25f;
    const int32_t alternative = 9;
    std::memcpy(&row[2], &alternative, sizeof alternative);
    row[3] = -1.5f;
    CHECK(logprob_fields(row.data(), 7, 1) == " 7 -0.250000 9:-1.500000");

    ConsoleStats stats;
    stats.on = true;
    stats.lookups_begin({0, 0, 0, 0});
    stats.window(0, 3, 2, 3);
    stats.lookups_end({8, 10, 2, 1});
    CHECK(stats.slot_line(0) == "XSLOT 0 1 3 8 10 2 1 1/1,1/1,0/1\n");

    if (failures == 0) std::printf("shared_calculations_test: ok\n");
    return failures != 0;
}

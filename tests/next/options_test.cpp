// The option table: values, ranges, a model's own options, and the ids a start takes from its pack's vocabulary.
#include "next/calc/options.hpp"
#include "next/calc/vocabulary.hpp"

#include <cstdio>

using namespace basalt;
using namespace basalt::next;

static int g_failed = 0;
#define CHECK(x) do { if (!(x)) { std::printf("%s:%d: %s\n", __FILE__, __LINE__, #x); ++g_failed; } } while (0)

static void values() {
    const Options o = read_options({"--model", "m.basalt", "--max-new", "7", "--serve", "--seed", "18446744073709551615",
                                    "--resident-budget-gib", "7.5", "--expert-cache", "auto", "--grammar", "on"}, {});
    CHECK(o.error.empty() && o.model == "m.basalt" && o.max_new == 7 && o.serve && o.seed == UINT64_MAX);
    CHECK(o.resident_budget_gib == 7.5 && o.expert_cache == -1 && o.grammar == "on");
    CHECK(o.has("--seed") && !o.has("--max-context") && o.max_context == 8192);
    CHECK(read_options({"--expert-cache", "600"}, {}).expert_cache == 600);
    CHECK(read_options({"--slots", "4"}, {}).batch == 4);
    CHECK(read_options({"-h"}, {}).help);
    const std::vector<Option> lists{{"--file", &Options::control_vectors, "FILE", ""}, {"--range", &Options::control_vector_layers, "FIRST LAST", ""}};
    const Options many = read_options({"--file", "a", "--range", "4", "44", "--file", "b"}, lists);
    CHECK(many.error.empty() && many.control_vectors == std::vector<std::string>({"a", "b"}) && many.control_vector_layers == std::vector<std::string>({"4", "44"}));
    CHECK(!read_options({"--range", "4"}, lists).error.empty());
    const std::vector<Option> maybe{{"--some", &Options::relaxed_drafting, "[P]", "", 0, 1, .5, "changes it"}, {"--more", &Options::route_tail_skip, "[R]", "", 0, 9, 9}};
    const Options bare = read_options({"--some", "--more", "--serve"}, maybe), full = read_options({"--some", "0.3", "--more", "4"}, maybe);
    CHECK(bare.error.empty() && bare.relaxed_drafting == .5 && bare.route_tail_skip == 9 && bare.serve && bare.lossy == "--some");
    CHECK(full.error.empty() && full.relaxed_drafting == .3 && full.route_tail_skip == 4 && read_options({"--more"}, maybe).route_tail_skip == 9);
    CHECK(read_options({"--some", "0"}, maybe).lossy.empty() && !read_options({"--some", "2"}, maybe).error.empty());
}

static void refused() {
    const auto error = [](std::vector<std::string> args, std::vector<Option> own = {}) { return read_options(args, own).error; };
    CHECK(error({"--max-neww", "3"}) == "unknown argument: --max-neww");
    CHECK(error({"--max-new"}) == "--max-new needs a value");
    CHECK(!error({"--max-new", "3x"}).empty() && !error({"--max-new", "-1"}).empty() && !error({"--max-new", "auto"}).empty());
    CHECK(!error({"--top-p", "0"}).empty() && !error({"--top-p", "nan"}).empty() && error({"--top-p", "1"}).empty());
    CHECK(!error({"--grammar", "maybe"}).empty() && !error({"--pool-affinity", ""}).empty());
    const std::vector<Option> own = {{"--prefill-chunk", &Options::prefill_chunk, "N", "its own", 0, 256}};
    CHECK(!error({"--prefill-chunk", "128"}).empty() && error({"--prefill-chunk", "128"}, own).empty() && !error({"--prefill-chunk", "512"}, own).empty());
}

static void help() {
    ModelTraits m;
    m.arch = "some", m.options = {{"--its-own", &Options::kv, "WORD", "a model's own"}};
    const std::string text = option_help({m});
    CHECK(text.find("Of some alone:\n  --its-own WORD") != std::string::npos);
    for (const Option& row : shared_options()) CHECK(*row.help == '\0' || text.find(std::string("  ") + row.name) != std::string::npos);
}

static void ids() {
    std::string err;
    CHECK((read_ids("1,2 3\n4", err) == std::vector<int32_t>{1, 2, 3, 4}) && err.empty());
    CHECK(read_ids("1,x", err).empty() && !err.empty());
    CHECK((err.clear(), read_ids(" ", err).empty()) && !err.empty());

    core::Json vocabulary;
    const std::string text = R"({"</s>": 2, "[INST]": 3, "<|pad:9|>": 10})";
    CHECK(core::parse_json(text.data(), text.size(), vocabulary, err));
    ModelTraits m;
    m.arch = "some", m.eos = {"</s>", "<gone>"}, m.turn = "[INST]", m.image_pad = "<|pad*|>";
    const TokenIds pack = token_ids(m, vocabulary, {});
    CHECK(pack.control == 2 && pack.call_open == -1 && pack.eos == std::vector<int32_t>{2} && pack.turn == 3 && pack.image_pad == 10 && pack.video_pad == -1);
    const Options given = read_options({"--eos-ids", "5,6", "--turn-token", "8", "--serve"}, {});
    const TokenIds own = token_ids(m, vocabulary, given);
    CHECK((own.eos == std::vector<int32_t>{5, 6}) && own.turn == 8 && refusal(given, m, own).empty());
    CHECK(!refusal(read_options({"--serve"}, {}), m, {}).empty());
    CHECK(!refusal(read_options({"--batch", "2"}, {}), m, pack).empty());
    m.max_slots = 8;
    CHECK(refusal(read_options({"--batch", "8"}, {}), m, pack).empty() && !refusal(read_options({"--batch", "9"}, {}), m, pack).empty());
}

static void windows() {
    ModelTraits m;
    m.spec = 8;
    CHECK(window_rows(read_options({}, {}), m, true) == 8 && window_rows(read_options({}, {}), m, false) == 0);
    CHECK(window_rows(read_options({"--spec", "4"}, {}), m, true) == 4 && window_rows(read_options({"--spec", "4"}, {}), m, false) == 4);
    CHECK(window_rows(read_options({"--spec", "0"}, {}), m, true) == 0 && window_rows(read_options({"--spec", "1"}, {}), m, true) == 0);
}

int main() {
    values();
    refused();
    help();
    ids();
    windows();
    if (g_failed == 0) std::printf("options_test: ok\n");
    return g_failed != 0;
}

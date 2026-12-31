// src/next/calc/report.hpp - the lines a server prints for its client and its log.
#pragma once

#include "next/data/options.hpp"
#include "next/data/picture.hpp"
#include "next/data/report.hpp"

namespace basalt::next {

/// What a start chose for the options left out: GiB of experts in RAM (-1: given), the pool's cores ("": given) and its
/// workers (0: given).
std::string chosen_text(double ram_gib, const std::string& cores, int workers);
/// The answer to VRAM, SLEEP and WAKE: `reserve` MiB asked to be free, `free` bytes are.
std::string memory_line(const ExpertMemory& m, int64_t reserve, uint64_t free);
/// The INFO lines of a start. `free`: bytes of the card; `l3`: the processors that share each last-level cache.
std::string start_lines(const EngineFacts& f, const ExpertMemory& m, uint64_t free, const Options& o, const std::vector<int32_t>& ends, bool takes_text,
                        const std::string& version, const std::string& commit, const std::vector<std::vector<int>>& l3);
/// `PP <at> <prompt> <ms> <tokens a second>`: the prompt is read as far as `at`, from `from`.
std::string progress_line(int64_t at, int64_t from, int64_t prompt, double ms);
std::string done_line(const Report& r);
/// The line for a picture's rows, or a video's groups (`count` of them), of the grid `p`; without its end.
std::string encoded_line(int count, const Picture& p, double ms);

/// For the log: the request, its share of experts found in VRAM (empty without any), its windows by width.
std::string request_text(const Report& r);
std::string expert_text(const ExpertUse& u);
std::string width_text(const std::vector<WidthTally>& by_rows);
/// The lines of --draft-log: a reply's first one, then one for each window; and those of --diag-logit-hash.
std::string reply_line(double temperature, int most);
std::string window_line(const WindowTimes& w);
std::string hash_line(int64_t pos, const std::vector<float>& logits);

ExpertUse used_since(const ExpertUse& now, const ExpertUse& before);

}  // namespace basalt::next

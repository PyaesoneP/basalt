// src/next/calc/request.cpp - see request.hpp.
#include "next/calc/request.hpp"

#include "basalt/core/logit_bias.hpp"
#include "basalt/kernels/logprobs.hpp"

#include <algorithm>
#include <cfloat>
#include <charconv>
#include <sstream>
#include <variant>

namespace basalt::next {
namespace {

using R = Request;
using P = kernels::SamplerParams;

struct Key {
    const char* name;
    std::variant<int R::*, int64_t R::*, double R::*, int P::*, float P::*, uint64_t P::*> to;
    double least, most;
    const char* range;   ///< what the refusal says
};
constexpr double kAny = 1e18;

const std::vector<Key> kKeys = {
    {"temperature", &P::temperature, 0, FLT_MAX, "temperature: a number >= 0"},
    {"top_p", &P::top_p, FLT_MIN, 1, "top_p: 0 < top_p <= 1"},
    {"top_k", &P::top_k, -1, INT32_MAX, "top_k: an integer >= 0 (0 or -1 = off)"},
    {"min_p", &P::min_p, 0, 1, "min_p: 0 <= min_p <= 1"},
    {"seed", &P::seed, 0, 2e19, "seed: an integer >= 0"},
    {"penalty_last_n", &P::penalty_last_n, 0, kMostPenaltyRows, "penalty_last_n: 0 to the engine's penalty window (4096)"},
    {"penalty_repeat", &P::penalty_repeat, FLT_MIN, FLT_MAX, "penalty_repeat: a number > 0"},
    {"penalty_freq", &P::penalty_freq, -FLT_MAX, FLT_MAX, "penalty_freq, penalty_present: numbers"},
    {"penalty_present", &P::penalty_present, -FLT_MAX, FLT_MAX, "penalty_freq, penalty_present: numbers"},
    {"tfs", &P::tfs_z, 0, 1, "tfs: 0 <= tfs <= 1 (0 or 1 = off)"},
    {"typ", &P::typical_p, 0, 1, "typ: 0 <= typical <= 1 (0 or 1 = off)"},
    {"top_a", &P::top_a, 0, 1, "top_a: 0 <= top_a <= 1"},
    {"xtc_p", &P::xtc_prob, 0, 1, "xtc_p: 0 <= xtc_p <= 1"},
    {"xtc_t", &P::xtc_thresh, 0, 0.5, "xtc_t: 0 <= xtc_t <= 0.5"},
    {"dyna_lo", &P::dyna_low, 0, FLT_MAX, "dyna_lo, dyna_hi: numbers >= 0"},
    {"dyna_hi", &P::dyna_high, 0, FLT_MAX, "dyna_lo, dyna_hi: numbers >= 0"},
    {"dyna_exp", &P::dyna_exp, 0, FLT_MAX, "dyna_exp: a number >= 0"},
    {"sm_f", &P::smooth_factor, 0, FLT_MAX, "sm_f: a number >= 0"},
    {"sm_c", &P::smooth_curve, -FLT_MAX, FLT_MAX, "sm_c: a number"},
    {"logprobs", &R::logprobs, 0, kernels::kLogprobMaxTop, "logprobs: 0 to 20 alternatives"},
    {"reply", &R::reply, -kAny, kAny, "reply: an integer"},
    {"gprompt", &R::made, -kAny, kAny, "gprompt: an integer"},
    {"clip", &R::clip, 0, 1, "clip: 0 or 1"},
    {"cvec", &R::steering, 0, 1, "cvec: 0 or 1"},
    {"relax", &R::relaxed, 0, 1, "relax: 0..1"},
    {"ppl", &R::chunk, -1, INT32_MAX, "ppl: a chunk's number"},
    {"ppl_t", &R::forced_rows, 1, INT32_MAX, "ppl_t: rows a window, from 1"},
    {"score", &R::score, -1, kAny, "score: a position"},
    {"score_top", &R::score_top, 0, 256, "score_top: 0 to 256"},
};

bool put(Request& r, const Key& key, const std::string& text) {
    return std::visit([&](auto field) {
        auto& to = [&]() -> auto& {
            if constexpr (requires { r.*field; }) return r.*field;
            else return r.how.*field;
        }();
        const char* const end = text.data() + text.size();
        const auto read = std::from_chars(text.data(), end, to);
        return read.ec == std::errc() && read.ptr == end && (double) to >= key.least && (double) to <= key.most;
    }, key.to);
}

/// The filters over a kept list, which need one: they run on the top_k survivors.
std::string refused_filters(const P& p, bool more_samplers) {
    const bool list = (p.tfs_z > 0 && p.tfs_z < 1) || (p.typical_p > 0 && p.typical_p < 1) || p.top_a > 0 || p.xtc_prob > 0;
    const bool shape = p.dyna_low != p.dyna_high || p.smooth_factor > 0;
    if ((list || shape) && !more_samplers) return "tfs, typ, top_a, xtc_p, dyna_*, sm_f: start the engine with --more-samplers on";
    if ((list || shape) && (p.top_k <= 0 || p.top_k > kernels::kSamplerNarrowMax))
        return list ? "tfs, typ, top_a, xtc_p: the list filters need top_k 1..64"
                    : "dyna_lo/dyna_hi, sm_f: the dynamic temperature needs top_k 1..64";
    return {};
}

/// Takes the next word off `rest`.
std::string next_word(std::string& rest) {
    const size_t from = std::min(rest.find_first_not_of(' '), rest.size()), to = std::min(rest.find(' ', from), rest.size());
    std::string word = rest.substr(from, to - from);
    rest.erase(0, to);
    return word;
}

}  // namespace

Request read_request(const std::string& line, int vocab, bool more_samplers) {
    Request r;
    r.how.temperature = 0, r.how.top_p = 1, r.how.top_k = 0;   // absent: greedy, nothing cut
    std::string rest = line;
    const std::string command = next_word(rest);
    if (command != "GEN" && command != "GENI") {
        r.error = "expected: GEN <max_new> <id,id,...>, GENI <max_new> <file> <id,id,...> or GENT <max_new> <nbytes> + text";
        return r;
    }
    const std::string most = next_word(rest);
    const auto read = std::from_chars(most.data(), most.data() + most.size(), r.max_new);
    if (read.ec != std::errc() || r.max_new < 1) {
        r.error = "bad request: max_new";
        return r;
    }
    std::string word;
    while (!(word = next_word(rest)).empty()) {
        const size_t eq = word.find('=');
        if (eq == std::string::npos) break;
        const std::string name = word.substr(0, eq), value = word.substr(eq + 1);
        const auto key = std::find_if(kKeys.begin(), kKeys.end(), [&](const Key& k) { return name == k.name; });
        r.seeded |= name == "seed";
        if (name == "grammar") r.grammar = value;
        else if (name == "logit_bias" && !core::parse_logit_bias(value, vocab, r.bias, r.error)) return r.error = "logit_bias: " + r.error, r;
        else if (key != kKeys.end() && !put(r, *key, value)) return r.error = std::string("sampling ") + key->range, r;
        // (a key this engine does not know is another version's)
    }
    if (const std::string why = refused_filters(r.how, more_samplers); !why.empty()) return r.error = "sampling " + why, r;
    r.how.greedy = r.how.temperature <= 0;
    r.how.draw_drafts = !r.seeded;   // a given seed fixes the reply at any window
    if (command == "GENI") r.pictures = word, word = next_word(rest);
    r.prompt = word + rest;
    if (r.prompt.empty()) r.error = "bad request: prompt is empty";
    return r;
}

HeldPrompt read_held(const std::string& text) {
    HeldPrompt h;
    const char* const end = text.data() + text.size();
    const auto read = std::from_chars(text.data() + 1, end, h.handle);
    if (read.ec != std::errc() || (read.ptr != end && *read.ptr != '+')) return {};
    if (read.ptr != end) h.more.assign(read.ptr + 1, end);
    return h;
}

std::vector<std::string> words_of(const std::string& line) {
    std::istringstream in(line);
    std::vector<std::string> words;
    for (std::string w; in >> w;) words.push_back(w);
    return words;
}

bool has_text(const std::string& line) {
    for (const char* c : {"GENT ", "SGENT ", "BGENT ", "PROMPT "})
        if (line.starts_with(c)) return true;
    return false;
}

TextHeader read_text_header(const std::string& line) {
    TextHeader h;
    const std::vector<std::string> words = words_of(line);
    const bool prompt = words[0] == "PROMPT";
    const size_t lead = prompt ? 1 : words[0] == "GENT" ? 2 : 3;   // the command, a slot, max_new
    h.bytes = -1;
    if (!prompt) h.command = words[0].substr(0, words[0].size() - 1);
    const auto number = [](const char*& at, const char* end, auto& to) {
        const auto r = std::from_chars(at, end, to);
        at = r.ptr;
        return r.ec == std::errc();
    };
    for (size_t i = 1; i < words.size(); ++i) {
        const std::string& w = words[i];
        const char *at = w.data(), *end = at + w.size();
        if (i < lead) h.command += " " + w;
        else if (w == "sp=0") h.control_tokens = false;
        else if (w.starts_with("plain=")) {
            at += 6;
            for (size_t from = 0, to = 0; at < end; at += at < end) {
                if (!number(at, end, from) || at == end || *at++ != ':' || !number(at, end, to)) break;
                h.plain.push_back({from, to});
            }
        } else if (w.find('=') != std::string::npos) h.command += " " + w;
        else if (h.bytes < 0 && (!number(at, end, h.bytes) || at != end)) h.bytes = -1;
    }
    if (words.size() < lead || h.bytes < 0 || h.bytes > (1ll << 31)) h.error = "bad header: GENT <max_new> [k=v ...] <nbytes> [plain=a:b,...]";
    return h;
}

int64_t read_reserve(const std::vector<std::string>& words, int64_t at_start) {
    if (words.size() < 2) return at_start;
    const std::string& text = words[1];
    int64_t mib = -1;
    const auto r = std::from_chars(text.data(), text.data() + text.size(), mib);
    const bool whole = r.ec == std::errc() && r.ptr == text.data() + text.size() && words.size() == 2;
    return whole && mib >= 0 && mib <= (int64_t) 1 << 40 ? mib : -1;
}

}  // namespace basalt::next

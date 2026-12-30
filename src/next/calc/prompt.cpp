// src/next/calc/prompt.cpp - see prompt.hpp.
#include "next/calc/prompt.hpp"

#include "basalt/program/conv_cache.hpp"
#include "program/serve/prefix_anchor.hpp"
#include "program/serve/prompt_parts.hpp"

#include <algorithm>

namespace basalt::next {
namespace {
constexpr int64_t kKeptFree = 8;   // positions of the context no request may use
}  // namespace

bool continues(const Text& held, const Text& prompt) {
    const size_t n = held.ids.size();
    if (held.steered != prompt.steered || n < 1 || n + 1 > prompt.ids.size() || !std::equal(held.ids.begin(), held.ids.end(), prompt.ids.begin())) return false;
    const auto below = std::partition_point(prompt.images.begin(), prompt.images.end(), [&](const Image& i) { return i.start < (int64_t) n; });
    return std::equal(held.images.begin(), held.images.end(), prompt.images.begin(), below);
}

Resume resume_point(const Text* live, const std::vector<const Text*>& checkpoints, const Text& prompt) {
    Resume r;
    if (live != nullptr && continues(*live, prompt)) r.at = (int64_t) live->ids.size();
    for (size_t i = 0; i < checkpoints.size(); ++i)
        if ((int64_t) checkpoints[i]->ids.size() > r.at && continues(*checkpoints[i], prompt))
            r = {(int64_t) checkpoints[i]->ids.size(), (int) i};
    return r;
}

Respelled respelled(const Text& held, const Text& prompt, int64_t want, int64_t context,
                    const std::function<std::string_view(int32_t)>& bytes) {
    using namespace program::serve;
    Respelled out;
    if (!held.images.empty() || !prompt.images.empty() || held.steered != prompt.steered) return out;
    const int64_t n = (int64_t) prompt.ids.size();
    const HeldMeet meet = meet_held(prompt.ids.data(), n, held.ids.data(), (int64_t) held.ids.size(), true, bytes);
    if (!meet.respelled() || !respell_fits(meet.held + n - meet.resume, n, want, context)) return out;
    splice_held(held.ids.data(), meet, prompt.ids.data(), n, out.ids);
    out.until = meet.resume, out.longer = meet.held - meet.resume;
    return out;
}

TurnStops turn_stops(const Text& prompt, int64_t resume, int64_t reply, const TokenIds& t, int64_t least_root) {
    const std::vector<int32_t>& ids = prompt.ids;
    const int64_t n = (int64_t) ids.size(), end = reply > 0 && reply < n ? reply : n;
    // the last turn before `below` that opens past `resume`
    const auto turn_before = [&](int64_t below) -> int64_t {
        for (int64_t i = below - 1; t.turn >= 0 && i > resume; --i)
            if (ids[(size_t) i] == t.turn) return i;
        return -1;
    };
    TurnStops s;
    s.turn = t.turn_is_users && end - 1 > resume ? end - 1 : turn_before(end);
    if (s.turn > 0 && t.tail_role >= 0)   // a short turn the server adds before the reply stays out
        if (const int64_t tail = turn_before(s.turn); tail > 0 && ids[(size_t) tail + 1] == t.tail_role) s.turn = tail;
    if (resume == 0) s.root = program::serve::root_boundary(ids, s.turn, t.turn, t.reply_role, least_root);
    if (!prompt.images.empty()) {
        int64_t at = prompt.images.back().start;
        while (at < n && (ids[(size_t) at] == t.image_pad || (t.video_pad >= 0 && ids[(size_t) at] == t.video_pad))) ++at;
        if (at > std::max(resume, s.root) && at < (s.turn > 0 ? s.turn : n - 1)) s.media = at;
    }
    return s;
}

std::vector<int64_t> stop_positions(const TurnStops& s) {
    std::vector<int64_t> at;
    for (const int64_t p : {s.root, s.media, s.turn})
        if (p > 0) at.push_back(p);
    std::sort(at.begin(), at.end());
    at.erase(std::unique(at.begin(), at.end()), at.end());
    return at;
}

std::vector<int64_t> spaced_stops(const std::vector<int64_t>& stops, int64_t from, int64_t last, int64_t every, int64_t most) {
    constexpr int64_t kGrid = 256;   // a running state steps in blocks of rows: whole ones from the stop before
    const int64_t more = most - (int64_t) stops.size();
    if (every <= 0 || more <= 0) return stops;
    const int64_t step = (std::max(every, (last - from + more) / (more + 1)) + kGrid - 1) / kGrid * kGrid;
    std::vector<int64_t> all;
    int64_t at = from;
    for (size_t i = 0; i <= stops.size(); ++i) {
        const int64_t end = i < stops.size() ? stops[i] : last;
        for (at += step; at < end; at += step) all.push_back(at);
        if (i < stops.size()) all.push_back(at = end);
    }
    return all;
}

int64_t room_to_write(int64_t n, int64_t want, bool clip, int64_t context, std::string& refusal) {
    const int64_t room = context - kKeptFree - n;
    const std::string prompt = std::to_string(n), most = std::to_string(context);
    if (clip && room < 1) {
        refusal = "context_no_room prompt=" + prompt + " context=" + most + ": prompt (" + prompt +
                  " tokens) leaves no room to answer in the context (" + most + ")";
        return 0;
    }
    if (clip) want = std::min(want, room);
    if (want <= room) return want;
    const std::string asked = std::to_string(want);
    refusal = "context_overflow prompt=" + prompt + " max_new=" + asked + " context=" + most + ": prompt (" + prompt +
              " tokens) + max_new (" + asked + ") exceeds the context (" + most + ")";
    return 0;
}

int checkpoint_to_drop(const std::vector<uint64_t>& used, int64_t most) {
    if (used.empty() || (int64_t) used.size() < most) return -1;
    return (int) program::conv_cache::eviction_victim(used.data(), used.size(), most);
}

}  // namespace basalt::next

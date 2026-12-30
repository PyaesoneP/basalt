// src/next/calc/vocabulary.cpp - see vocabulary.hpp.
#include "next/calc/vocabulary.hpp"

#include "next/calc/options.hpp"

#include <algorithm>

namespace basalt::next {
namespace {

int64_t id_of(const core::Json& vocabulary, const std::string& name) {
    const size_t star = name.find('*');
    if (name.empty()) return -1;
    if (star == std::string::npos) {
        const core::Json* v = vocabulary.get(name);
        return v ? (int64_t) v->u64() : -1;
    }
    const std::string head = name.substr(0, star), tail = name.substr(star + 1);
    for (const auto& [text, v] : vocabulary.members)
        if (text.size() >= head.size() + tail.size() && text.starts_with(head) && text.ends_with(tail)) return (int64_t) v.u64();
    return -1;
}

}  // namespace

TokenIds token_ids(const ModelTraits& m, const core::Json& vocabulary, const Options& o) {
    TokenIds ids;
    std::string err;
    if (o.has("--eos-ids")) ids.eos = read_ids(o.eos_ids, err);
    else
        for (const std::string& name : m.eos)
            if (const int64_t id = id_of(vocabulary, name); id >= 0) ids.eos.push_back((int32_t) id);
    ids.turn = o.has("--turn-token") ? o.turn_token : id_of(vocabulary, m.turn);
    ids.reply_role = id_of(vocabulary, m.reply_role);
    ids.image_pad = o.has("--image-pad-id") ? o.image_pad_id : id_of(vocabulary, m.image_pad);
    ids.video_pad = id_of(vocabulary, m.video_pad);
    ids.tail_role = o.tail_role_token, ids.turn_is_users = m.turn_is_users;
    ids.call_open = id_of(vocabulary, m.call_open), ids.call_close = id_of(vocabulary, m.call_close);
    std::vector<std::string> controls = m.eos;
    controls.insert(controls.end(), {m.turn, m.image_pad, m.call_open});
    for (const std::string& name : controls)
        if (const int64_t id = id_of(vocabulary, name); id >= 0) ids.control = std::min(ids.control, id);
    return ids;
}

std::string refusal(const Options& o, const ModelTraits& m, const TokenIds& ids) {
    if (o.batch > 0 && m.max_slots == 1) return "--batch: " + m.arch + " serves one conversation at a time";
    if (o.batch > m.max_slots && !m.arch.empty())
        return "--batch " + std::to_string(o.batch) + ": " + m.arch + " batches at most " + std::to_string(m.max_slots) + " slots";
    if (o.kv_pool == "off" && o.batch <= 1) return "--kv-pool off takes --batch 2 or more";
    if (ids.eos.empty() && (o.has("--eos-ids") || (!m.arch.empty() && (o.serve || o.stop_eos) && !o.gpu_plan)))
        return "no end-of-turn token: give --eos-ids";
    return {};
}

}  // namespace basalt::next

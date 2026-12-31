// src/next/act/jobs.cpp - see jobs.hpp.
#include "next/act/jobs.hpp"

#include "basalt/log.hpp"
#include "basalt/program/ppl_gate.hpp"
#include "basalt/protocol.hpp"
#include "next/act/failure.hpp"
#include "next/act/files.hpp"
#include "next/calc/options.hpp"
#include "next/calc/picture.hpp"
#include "next/calc/prompt.hpp"
#include "next/calc/request.hpp"

#include <algorithm>
#include <utility>

namespace basalt::next {
namespace {

using protocol::emit_text;

constexpr const char* kTag = "basalt serve";

void refuse_if(const std::string& why) {
    if (!why.empty()) throw Failure(why, true);
}

}  // namespace

void JobReader::read_prompt_ids(const Command& c, Job& j) {
    std::vector<int32_t>& ids = j.prompt.ids;
    std::string more = j.ask.prompt, err;
    if (c.text) {
        ids = c.ids;
        return;
    }
    const bool named = more[0] == '#';   // a held prompt, and with + the reply so far
    if (named) {
        HeldPrompt h = read_held(more);
        if (h.handle == 0) throw Failure("bad request: expected #<handle>[+<id>,...]", true);
        if (!pipe_.held(h.handle, ids)) throw Failure("bad request: the held prompt is gone", true);
        more = std::move(h.more);
        if (!more.empty()) j.ask.reply = (int64_t) ids.size();
    }
    if (named && more.empty()) return;
    const std::vector<int32_t> rest = read_ids(more, err);
    refuse_if(err.empty() ? "" : "bad request: " + err);
    ids.insert(ids.end(), rest.begin(), rest.end());
}

void JobReader::begin_grammar(Job& j) {
    if (j.ask.grammar.empty()) return;
    if (!texts_.grammar) return log::warn(kTag, "the request has a grammar but this engine runs with --grammar off; ignored");
    const std::vector<int64_t> ids(j.prompt.ids.begin(), j.prompt.ids.end());
    const size_t given = j.ask.made > 0 ? std::min(ids.size(), (size_t) j.ask.made) : ids.size();
    std::string err;
    j.grammar = std::make_unique<program::grammar::Guard>(*texts_.grammar);
    if (!j.grammar->begin(j.ask.grammar, ids.data(), given, err)) throw Failure("grammar: " + err, true);
    if (!j.grammar->on()) return j.grammar.reset();
    if (j.grammar->scan(j.prompt.ids.data() + given, (int) (ids.size() - given), 0) >= 0)
        throw Failure("grammar: the tokens already generated do not satisfy the grammar", true);
}

void JobReader::place(Job& j) {
    if (j.ask.pictures.empty()) return;
    if (!o_.vision && !o_.vision_external) throw Failure("this engine was started without --vision or --vision-external", true);
    j.pictures = read_records(read_file(j.ask.pictures), f_.width);
    refuse_if(j.pictures.error);
    std::vector<int64_t> pads = {ids_.image_pad};
    if (ids_.video_pad >= 0) pads.push_back(ids_.video_pad);
    Placed placed = place_pictures(j.prompt.ids, pads, j.pictures);
    refuse_if(placed.error);
    j.prompt.images = std::move(placed.images), j.overlays = std::move(placed.overlays);
}

void JobReader::begin_score(Job& j) {
    if (j.ask.chunk < 0 && j.ask.score < 0) return;
    if (!j.ask.pictures.empty()) throw Failure("ppl: text only", true);
    program::PplGate& gate = program::PplGate::get();
    const std::vector<int64_t> ids(j.prompt.ids.begin(), j.prompt.ids.end());
    const int64_t n = (int64_t) ids.size();
    std::string err;
    const bool ok = j.ask.score >= 0 ? gate.begin_stream(ids.data(), n, j.ask.score, j.ask.score_top, f_.vocab, err)
                                     : gate.begin(j.ask.chunk, ids.data(), n, f_.vocab, err);
    if (!ok) throw Failure(err, true);
    if (j.ask.score >= 0) j.prompt.ids.resize((size_t) j.ask.score + 1), j.ask.max_new = gate.end() - gate.first();
    j.scored = true;
}

Job JobReader::read(const Command& c, const Text* live) {
    Job j;
    j.ask = read_request(c.line, f_.vocab, o_.more_samplers == "on");
    refuse_if(j.ask.error);
    read_prompt_ids(c, j);
    begin_grammar(j);
    begin_score(j);
    place(j);
    j.prompt.steered = f_.steering.empty() || j.ask.steering != 0;
    std::string refusal;
    const int64_t n = (int64_t) j.prompt.ids.size();
    j.want = room_to_write(n, j.ask.max_new, c.text && j.ask.clip != 0, f_.context, refusal);
    refuse_if(refusal);
    if (c.text) emit_text("PT " + std::to_string(n) + " " + std::to_string(j.want) + "\n");
    for (const int32_t id : j.prompt.ids)
        if (id < 0 || id >= f_.vocab) throw Failure("a token id is outside the vocabulary", true);
    if (!j.scored && live != nullptr) respell(j, *live);
    return j;
}

void JobReader::respell(Job& j, const Text& live) {
    Respelled r = respelled(live, j.prompt, j.want, f_.context, [&](int32_t id) { return texts_.spelled(id); });
    if (r.ids.empty()) return;
    log::info(kTag, "the prompt keeps the reply's own tokens up to %lld: the same bytes in other pieces (%+lld tokens)",
              (long long) r.until, (long long) r.longer);
    j.prompt.ids = std::move(r.ids);
    if (j.ask.reply >= r.until) j.ask.reply += r.longer;
}

}  // namespace basalt::next

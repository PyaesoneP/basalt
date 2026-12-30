// tests/models/qwen4exp/next/calc_test.cpp - the Qwen4 family's calculations on a small pack: its metadata, and where its
// weights go.
#include "models/qwen4exp/next/calc/spec.hpp"
#include "models/qwen4exp/next/calc/weights.hpp"
#include "tiny.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::qwen4exp;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok && ++failures <= 30) std::printf("FAIL %s\n", what.c_str());
}
bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

void packs() {
    const Pack p = tiny::read(tiny::keys(), tiny::whole(), tiny::experts());
    check(p.error.empty(), "a whole pack is read: " + p.error);
    const Spec& s = p.spec;
    check(s.layers.size() == 48 && s.attn_layers == 12 && s.delta_layers == 36, "every fourth layer is attention");
    check(s.layers[3].mixer == Mixer::Attention && s.layers[3].state == 0 && s.layers[7].state == 1 && s.layers[4].state == 3 &&
              s.layers[1].ngram && !s.layers[2].ngram, "a layer's index among its kind");
    check(s.vocab == 9088 && s.hyper() == 10240 && s.conv_cols() == 10240 && s.value_cols() == 6144 && s.q_cols() == 6144, "the widths");
    check(s.draft_experts == 512 && s.draft_expert_type == 168 && s.draft_blob == 2476800 && s.max_blob == 2476800, "the experts' forms");
    const Tensor& q = p.tensors.at("blk.3.attn_q.weight");
    const auto lay = bk::exl3n::blob_layout(tiny::kX3, 2560, 12288);
    check(q.pieces.size() == 3 && q.pieces[1].to == lay.suh && q.pieces[2].to == lay.svh && q.pieces[2].bytes == 12288 * 2 &&
              q.pieces[1].offset == q.pieces[0].offset + q.pieces[0].bytes, "an EXL3 matrix is read in three pieces");
    auto keys = tiny::keys();
    keys["embedding_length"] = "512";
    check(has(tiny::read(keys, tiny::whole(), tiny::experts()).error, "none of the built shapes"), "other widths are refused");
    check(has(tiny::read(tiny::keys(), tiny::whole(), tiny::experts(47)).error, "experts.layout"), "a missing expert layer");
    tiny::Source bad = tiny::whole();
    bad.draft += "extra exl3_999 1 1 0 2\n";
    check(has(tiny::read(tiny::keys(), bad, tiny::experts()).error, "does not read"), "a drafter's tensor in an unknown form");
    tiny::Source plain = tiny::whole();
    plain.draft.clear();
    const Pack none = tiny::read(tiny::keys(), plain, tiny::experts());
    check(none.error.empty() && none.spec.draft_experts == 0, "a pack without a drafter");
}

void weights() {
    const Pack p = tiny::read(tiny::keys(), tiny::whole(), tiny::experts());
    next::Cursor card, ram;
    const WeightPlan sized = place_weights(p, true, card, ram);
    check(sized.error.empty(), "every tensor has its place: " + sized.error);
    next::Cursor at{1 << 20}, in_ram{1ull << 40};
    const WeightPlan plan = place_weights(p, true, at, in_ram);
    check(at.at - (1 << 20) == card.at && in_ram.at - (1ull << 40) == ram.at, "a layout measures what it hands out");
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (const Placed& t : plan.tensors)
        if (!t.in_ram) spans.emplace_back((uint64_t) t.to, (uint64_t) t.to + t.bytes);
    std::sort(spans.begin(), spans.end());
    bool apart = !spans.empty();
    for (size_t i = 1; i < spans.size(); ++i) apart &= spans[i].first >= spans[i - 1].second;
    check(apart && spans.back().second <= at.at, "tensors do not overlap");
    const Weights& w = plan.at;
    check(w.layers.size() == 48 && w.layers[3].attn.q.rows == 12288 && w.layers[3].delta.qkv.w == nullptr && w.layers[2].delta.a != nullptr, "a layer's weights are its kind's");
    check(w.layers[5].ffn_read.down.scales == (const uint16_t*) (w.layers[5].ffn_read.down.codes + 320 * 10240), "scales follow their codes");
    check(w.ngram.conv_f16 && w.ngram.key.type == kTypeF16 && w.head_read.inject.codes == nullptr && w.draft.experts != nullptr, "the parts of their own");

    const WidenPlan wide = plan_widening(p, plan.tensors);
    std::vector<uint8_t> values(wide.in_bytes);
    const core::LoadPlan reads = weight_reads(p, plan, wide, values.data(), 0, 0);
    uint64_t to_card = 0, on_card = 0;
    bool inside = true;
    for (const core::LoadItem& i : reads.items()) {
        if (i.dev != nullptr) to_card += i.bytes, inside &= (uint64_t) i.dev >= (1 << 20) && (uint64_t) i.dev + i.bytes <= at.at;
        else if (i.host >= values.data() && i.host < values.data() + values.size()) inside &= i.host + i.bytes <= values.data() + values.size();
        else inside &= i.bytes == 9088ull * 2560 * 2;
    }
    for (const Placed& t : plan.tensors)
        if (!t.in_ram && t.widen == Widen::None) on_card += t.bytes;
    check(inside, "a read lands in its tensor's place");
    check(to_card > on_card - (1 << 20) && to_card <= on_card + 512ull * 2476800, "the reads fill the tensors");

    tiny::Source bad = tiny::whole();
    bad.mixes.pop_back();
    next::Cursor c, r;
    check(has(place_weights(tiny::read(tiny::keys(), bad, tiny::experts()), true, c, r).error, "8-bit copy of mtp."), "a missing 8-bit copy is named");
    check(place_weights(tiny::read(tiny::keys(), bad, tiny::experts()), false, c, r).error.empty(), "without drafts the drafter is not asked for");
    Pack less = p;
    less.tensors.erase("blk.7.attn_k.weight");
    check(has(place_weights(less, false, c, r).error, "blk.7.attn_k.weight is missing"), "a missing tensor is named");
    less = p;
    less.tensors.at("blk.0.ssm_alpha.weight").type = kTypeBf16;
    check(has(place_weights(less, false, c, r).error, "not of one format"), "a DeltaNet's gates are of one format");
}

void widening() {
    const uint16_t f16[2] = {0x3C00, 0xB800}, bf16[2] = {0x3F80, 0xBF00};   // 1, -0.5
    float out[2];
    widen(Widen::OnePlus, kTypeF16, f16, 2, out);
    check(out[0] == 2.f && out[1] == 0.5f, "a gain is stored less one");
    widen(Widen::NegExp, kTypeBf16, bf16, 2, out);
    check(out[0] == (float) -std::exp(1.0) && out[1] == (float) -std::exp(-0.5), "a decay is stored as a logarithm");
    widen(Widen::Same, kTypeBf16, bf16, 2, out);
    check(out[0] == 1.f && out[1] == -0.5f, "a plain vector keeps its values");
}

}  // namespace

int main() {
    packs();
    weights();
    widening();
    if (failures == 0) std::printf("ok\n");
    return failures == 0 ? 0 : 1;
}

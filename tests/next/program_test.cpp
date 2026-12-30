// tests/next/program_test.cpp - a program holds its steps in order with their arguments by value, and a layout measures
// what it hands out.
#include "next/calc/memory.hpp"
#include "next/calc/program.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::next;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok && ++failures) std::printf("FAIL %s\n", what);
}

struct Shape {
    int rows = 0;
    double scale = 0;
};
std::vector<std::string> calls;
void first_kernel(const float* x, int n, const Shape& s, void* stream) {
    calls.push_back("first " + std::to_string((size_t) x) + " " + std::to_string(n) + " " + std::to_string(s.rows) + " " +
                    std::to_string((int) s.scale) + " " + std::to_string((size_t) stream));
}
bool second_kernel(int64_t n, void* stream) {
    calls.push_back("second " + std::to_string(n) + " " + std::to_string((size_t) stream));
    return true;
}

void third_kernel(int n, void* stream, void* other, void* event) {
    calls.push_back("third " + std::to_string(n) + " " + std::to_string((size_t) stream) + " " + std::to_string((size_t) other) + " " +
                    std::to_string((size_t) event));
}

void programs() {
    Program p;
    {
        Shape s{3, 2.0};   // the step keeps the values, not the reference
        on(p).launch<&first_kernel>((const float*) 64, 5, s);
        s.rows = 9;
    }
    on(p, 2).wait(4);
    on(p, 2).launch<&second_kernel>(7);
    on(p, 2).signal(5);
    on(p).copy((void*) 8, (const void*) 16, 0);        // nothing to copy: no step
    on(p).copy2d((void*) 8, 100, (const void*) 16, 200, 10, 3, Way::HostToCard);
    on(p).fill((void*) 32, 1, 12);
    on(p, 1).launch<&third_kernel>(6, kHere, stream_at(0), event_at(1));
    check(p.size() == 7, "seven steps");
    check(p[0].name == "first_kernel" && p[2].name == "second_kernel" && p[1].name.empty(), "kernels carry their names");
    check(p[1].op == Op::Wait && p[1].event == 4 && p[1].stream == 2 && p[3].op == Op::Signal && p[3].event == 5, "events");
    const Copy& c = p[4].copy;
    check(p[4].op == Op::Copy && c.rows == 3 && c.bytes == 10 && c.to_pitch == 100 && c.from_pitch == 200 && c.way == Way::HostToCard,
          "a copy of rows");
    check(p[5].op == Op::Fill && p[5].fill.bytes == 12 && p[5].fill.value == 1, "a fill");
    Program q;
    const On main = on(q, 1), chain = main.starting(Start::Overlap);
    main.starting(Start::OverlapInner).launch<&second_kernel>(1);
    chain.launch<&second_kernel>(2);
    chain.wait(3);
    main.launch<&second_kernel>(4);
    check(q[0].start == Start::OverlapInner && q[1].start == Start::Overlap && q[1].stream == 1 && q[2].start == Start::After &&
              q[3].start == Start::After, "launches carry when they may start, and the stream they came from keeps its own");
    const Program moved = p;
    void* const streams[] = {(void*) 70, (void*) 71, (void*) 72};
    void* const events[] = {(void*) 80, (void*) 81};
    for (const Step& s : moved)
        if (s.op == Op::Launch) s.launch.call(s.launch.args, s.stream, {streams, events});
    check(calls == std::vector<std::string>{"first 64 5 3 2 70", "second 7 72", "third 6 71 70 81"},
          "a copied program launches with its values, its streams and events by their handles");
}

void layouts() {
    int32_t* a = nullptr;
    uint8_t* b = nullptr;
    const auto lay = [&](Cursor& c) { a = take<int32_t>(c, 3), b = take<uint8_t>(c, 257); };
    check(measure(lay) == 256 + 512, "a layout measures whole grid steps");
    Cursor c{4096};
    lay(c);
    check((uint64_t) a == 4096 && (uint64_t) b == 4096 + 256 && c.at == 4096 + 768, "the same layout hands out addresses");
    check(round_up(0, 256) == 0 && round_up(1, 256) == 256 && round_up(256, 256) == 256, "round_up");
}

}  // namespace

int main() {
    programs();
    layouts();
    std::printf(failures ? "%d failures\n" : "program_test: ok\n", failures);
    return failures ? 1 : 0;
}

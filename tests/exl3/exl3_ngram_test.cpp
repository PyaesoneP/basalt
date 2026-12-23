// tests/exl3/exl3_ngram_test.cpp - turboderp's EXL3 n-gram table, the `ngram` section of an EXL3 pack, through
// PleTable (direct reads) against the rows tools/exl3_ref.py decodes from the same section (`<pack>.rows`: row id,
// then 160 values).
//
//   python3 tools/exl3_ref.py ngram-rows <pack.basalt>
//   exl3_ngram_test <pack.basalt>       exit 0 pass, 1 fail
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: exl3_ngram_test <pack.basalt>\n"); return 2; }
    std::string err;
    basalt::core::ModelFile m;
    if (!m.open(argv[1], err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    basalt::core::ModelSources srcs;
    basalt::core::model_sources(m, srcs);
    std::vector<uint8_t> idx;
    if (!basalt::core::read_range(srcs.ngram_idx, idx, err)) { std::fprintf(stderr, "ngram.idx: %s\n", err.c_str()); return 1; }
    basalt::kernels::PleTable t;
    basalt::kernels::PleIoOptions io;
    io.mode = basalt::kernels::PleIo::Direct;
    if (!t.open_exl3(std::string(idx.begin(), idx.end()), srcs.ngram.path, srcs.ngram.offset, srcs.ngram.bytes,
                     "ngram.idx", err, io)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    std::ifstream ref(std::string(argv[1]) + ".rows");
    std::string line;
    int n = 0, bad = 0;
    double worst = 0;
    while (std::getline(ref, line)) {
        std::istringstream is(line);
        unsigned row = 0;
        is >> row;
        float want[160], got[160];
        for (float& v : want) is >> v;
        t.read_row(row, got);
        for (int j = 0; j < 160; ++j) {
            const double d = std::fabs((double) got[j] - want[j]) / (1e-6 + std::fabs(want[j]));
            worst = std::max(worst, d);
            if (d > 1e-5) ++bad;
        }
        ++n;
    }
    std::printf("%s: %d rows, worst relative difference %.3g, %d values off\n", bad || n == 0 ? "FAIL" : "ok", n, worst, bad);
    return bad || n == 0 ? 1 : 0;
}

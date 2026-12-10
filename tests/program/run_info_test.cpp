// tests/program/run_info_test.cpp - the labels a run reports (run_info.hpp) and the host link figures' parser. CPU only.
#include "basalt/program/host_rates.hpp"
#include "basalt/program/run_info.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::program;

namespace {
int failures = 0;
void check(bool ok, const std::string& what, const std::string& got = "") {
    std::printf("run_info %-60s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) std::printf("  got: [%s]\n", got.c_str());
    failures |= !ok;
}
}  // namespace

int main() {
    {
        const std::vector<int> none;
        auto str = [](const std::vector<int>& v) { std::string t; for (int d : v) t += (t.empty() ? "" : ",") + std::to_string(d); return t; };
        check(str(engine_gpu_order(-1, none, none)) == "0", "one card");
        check(str(engine_gpu_order(1, {1}, none)) == "0,1", "two cards, one tier");
        check(str(engine_gpu_order(1, {1, 2, 3}, none)) == "0,1,2,3", "four cards, three tiers", str(engine_gpu_order(1, {1, 2, 3}, none)));
        check(str(engine_gpu_order(-1, none, {1, 2})) == "0,1,2", "layer split stages");
        check(str(engine_gpu_order(1, {1, 1, 2}, {2, 3})) == "0,1,2,3", "repeats listed once, in order");
    }
    check(json_quote("a\"b\\c\n\t\r\x01\x7f\xC3\xA9") == "\"a\\\"b\\\\c\\n\\t\\r\\u0001\x7f\xC3\xA9\"", "json_quote escapes like json.dumps",
          json_quote("a\"b\\c\n\t\r\x01\x7f\xC3\xA9"));
    check(json_quote("\b\f") == "\"\\b\\f\"", "json_quote spells backspace and form feed like json.dumps", json_quote("\b\f"));
    check(cpu_label("AMD Ryzen 9 9950X 16-Core Processor", 16) == "AMD Ryzen 9 9950X, 16 cores", "cpu_label: AMD name");
    check(cpu_label("13th Gen Intel(R) Core(TM) i9-13900K", 24) == "13th Gen Intel Core i9-13900K, 24 cores", "cpu_label: marks");
    check(cpu_label("Intel(R) Xeon(R) Gold 6130 CPU @ 2.10GHz", 1) == "Intel Xeon Gold 6130, 1 core", "cpu_label: clock and CPU");
    check(cpu_label("AMD Ryzen Threadripper PRO 9955WX 16-Cores", 16) == "AMD Ryzen Threadripper PRO 9955WX, 16 cores",
          "cpu_label: plural cores tag");
    check(cpu_label("AMD Ryzen Threadripper PRO 7995WX 96-Cores Foo", 96) == "AMD Ryzen Threadripper PRO 7995WX Foo, 96 cores",
          "cpu_label: plural cores tag before more text");
    check(cpu_label("AMD Ryzen Threadripper PRO 7995WX 96-Cores (rev2)", 96) == "AMD Ryzen Threadripper PRO 7995WX (rev2), 96 cores",
          "cpu_label: plural cores tag before punctuation");
    check(cpu_label("Foo 16-Coresx", 16) == "Foo 16-Coresx, 16 cores", "cpu_label: tag kept when the word continues");
    check(cpu_label("Foo 16-Cores2", 16) == "Foo 16-Cores2, 16 cores", "cpu_label: tag kept when a digit follows the s");
    check(cpu_label("Intel Pentium Dual-Cores", 2) == "Intel Pentium Duals, 2 cores", "cpu_label: plural s kept without a count");
    check(cpu_label("AMD Phenom II X6 Hexa-Core", 6) == "AMD Phenom II X6 Hexa, 6 cores" &&
              cpu_label("Foo Hexa-Corex", 6) == "Foo Hexax, 6 cores", "cpu_label: tag without a count");
    check(pack_quant_label("Qwen3.8-Flash-Next NVIDIA-NVFP4") == "NVFP4" && pack_quant_label("DeepSeek-V4.1-Flash-1017 UD-IQ1_M") == "IQ1_M" &&
              pack_quant_label("") == "unknown", "pack_quant_label");
    check(pack_quant_label("Qwen3.8-Flash-Next") == "unknown" && pack_quant_label("Qwen3.8-Flash-Next UD-Q4_K_XL") == "Q4_K_XL" &&
              pack_quant_label("Qwen3.8-Flash-Next UD-IQ3_XXS") == "IQ3_XXS", "pack_quant_label: a name without a space is unknown");
    check(pack_quant_label("Qwen3.8-Flash-Next ud-q4_k_m") == "q4_k_m" &&
              pack_quant_label("Qwen3.8-Flash-Next Q4_K_M ") == "Q4_K_M" &&
              pack_quant_label("Qwen3.8-Flash-Next nvidia-NVFP4-DQ8") == "NVFP4-DQ8" &&
              pack_quant_label(" Qwen3.8-Flash-Next Huihui-Abliterated-V2\t") == "Huihui-Abliterated-V2" &&
              pack_quant_label("  Qwen3.8-Flash-Next  ") == "unknown",
          "pack_quant_label: edge spaces trimmed, prefixes stripped in any case, the label keeps its own case");
    check(pack_quant_label("Qwen3.8-Flash-Next UD-NVIDIA-Q4_K_XL") == "Q4_K_XL" &&
              pack_quant_label("Qwen3.8-Flash-Next UD-UD-Q4") == "Q4",
          "pack_quant_label: prefixes stripped repeatedly in any order");
    check(pack_quant_label("Inkling 2 Mini") == "unknown" && pack_quant_label("Hy4-flash NVFP4") == "NVFP4" &&
              pack_quant_label("Foo Q8_0") == "Q8_0" && pack_quant_label("Foo BF16") == "BF16" && pack_quant_label("Foo UD-Mini") == "unknown",
          "pack_quant_label: a last word without a digit is no quant label");
    check(pack_quant_label("Gemma 4") == "unknown" && pack_quant_label("Gemma 4 12B") == "unknown" &&
              pack_quant_label("Gemma 4 31B") == "unknown" && pack_quant_label("Gemma 4 31B FP8") == "FP8" &&
              pack_quant_label("Gemma 4 26B A4B") == "unknown" && pack_quant_label("Gemma 4 26B A4B NVFP4") == "NVFP4" &&
              pack_quant_label("Foo 8bit") == "8bit",
          "pack_quant_label: a size or a version is no quant label");
    check(cpu_label("", 8).empty() && cpu_label("X", 0) == "X", "cpu_label: empty name, unknown cores");

    const auto links = parse_link_rates("noise\npcie_h2d 0000:01:00.0 55.3\npcie_h2d 0000:02:00.0 bad\npcie_h2d 0000:03:00.0 27.9\n");
    check(links.size() == 2 && links[0].second == 55.3 && normalize_bus_id(links[1].first) == normalize_bus_id("00000000:03:00.0"),
          "parse_link_rates keeps the good lines, bus ids compare across domain widths");
    return failures ? 1 : 0;
}

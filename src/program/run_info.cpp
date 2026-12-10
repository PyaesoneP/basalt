// src/program/run_info.cpp - see include/basalt/program/run_info.hpp.
#include "basalt/program/run_info.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace basalt::program {

std::string json_quote(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '\"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            case '\r': o += "\\r"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", (unsigned) c);
                    o += b;
                } else {
                    o += (char) c;
                }
        }
    }
    return o + "\"";
}

std::string cpu_label(const std::string& raw_name, int physical_cores) {
    std::string n = raw_name;
    const auto erase_all = [&](const std::string& what) {
        for (size_t p; (p = n.find(what)) != std::string::npos;) n.erase(p, what.size());
    };
    for (const char* m : {"(R)", "(TM)", "(r)", "(tm)", " with Radeon Graphics", " Processor"}) erase_all(m);
    if (const size_t at = n.find(" @ "); at != std::string::npos) n.erase(at);   // the clock
    const auto word_ends = [&n](size_t i) { return i == n.size() || !std::isalnum((unsigned char) n[i]); };
    for (size_t p = 0; (p = n.find("-Core", p)) != std::string::npos;) {   // "16-Core"
        size_t b = p, e = p + 5;
        while (b > 0 && std::isdigit((unsigned char) n[b - 1])) --b;
        if (b < p) {   // a count tag is erased only when it ends the word, a plural "16-Cores" too
            if (e < n.size() && n[e] == 's' && word_ends(e + 1)) {
                ++e;
            } else if (!word_ends(e)) {
                p = e;
                continue;
            }
        }
        n.erase(b, e - b);
        p = b;
    }
    if (n.size() >= 4 && n.compare(n.size() - 4, 4, " CPU") == 0) n.erase(n.size() - 4);
    std::string out;
    for (char c : n) {   // single spaces, no edge spaces
        if (std::isspace((unsigned char) c)) {
            if (!out.empty() && out.back() != ' ') out += ' ';
        } else {
            out += c;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    if (out.empty()) return out;
    if (physical_cores > 0) out += ", " + std::to_string(physical_cores) + (physical_cores == 1 ? " core" : " cores");
    return out;
}

std::string pack_quant_label(const std::string& name) {
    size_t b = 0, e = name.size();
    while (b < e && std::isspace((unsigned char) name[b])) ++b;
    while (e > b && std::isspace((unsigned char) name[e - 1])) --e;
    const std::string t = name.substr(b, e - b);
    const size_t sp = t.rfind(' ');
    if (sp == std::string::npos) return "unknown";   // a name without a space carries no quant label
    std::string q = t.substr(sp + 1);
    const auto strip = [&q](const char* pre) {   // the prefix in any case, the rest of the label as it is written
        const size_t n = std::strlen(pre);
        if (q.size() < n) return;
        for (size_t i = 0; i < n; ++i)
            if (std::tolower((unsigned char) q[i]) != std::tolower((unsigned char) pre[i])) return;
        q.erase(0, n);
    };
    for (size_t before = 0; q.size() != before;) {   // repeatedly, in any order, until neither prefix matches
        before = q.size();
        for (const char* pre : {"NVIDIA-", "UD-"}) strip(pre);
    }
    // a quant label starts with a letter and carries a digit (NVFP4, Q4_K_M, IQ1_M, BF16); a last word without a digit
    // ("Mini") or starting with one (a size or a version: "12B", "4") is part of the model's name
    const bool digit = std::any_of(q.begin(), q.end(), [](char c) { return std::isdigit((unsigned char) c) != 0; });
    const auto all_digits = [](const std::string& s, size_t from, size_t to) {
        if (from >= to) return false;
        for (size_t i = from; i < to; ++i)
            if (std::isdigit((unsigned char) s[i]) == 0) return false;
        return true;
    };
    // an active-parameter tag ("A4B", the 26B A4B's) is a size too; a bit width ("8bit", "4bit") is a label
    const bool active = q.size() >= 3 && (q.front() == 'A' || q.front() == 'a') && (q.back() == 'B' || q.back() == 'b') &&
                        all_digits(q, 1, q.size() - 1);
    size_t k = 0;
    while (k < q.size() && std::isdigit((unsigned char) q[k]) != 0) ++k;
    const bool bits = k > 0 && q.size() == k + 3 && (q.compare(k, 3, "bit") == 0 || q.compare(k, 3, "BIT") == 0 || q.compare(k, 3, "Bit") == 0);
    const bool letter = !q.empty() && std::isalpha((unsigned char) q.front()) != 0;
    return digit && !active && (letter || bits) ? q : "unknown";
}

std::vector<int> engine_gpu_order(int peer_device, const std::vector<int>& peer_devices, const std::vector<int>& split_devices) {
    std::vector<int> out{0};
    auto add = [&out](int d) {
        if (d >= 0 && std::find(out.begin(), out.end(), d) == out.end()) out.push_back(d);
    };
    add(peer_device);
    for (int d : peer_devices) add(d);
    for (int d : split_devices) add(d);
    return out;
}

}  // namespace basalt::program

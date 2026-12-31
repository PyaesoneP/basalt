// src/next/calc/options.cpp - see options.hpp.
#include "next/calc/options.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <sstream>

namespace basalt::next {
namespace {

using O = Options;
constexpr double kMibMost = (double) (1ull << 43);

const std::vector<Option> kTable = {
    {"--model", &O::model, "FILE", "the .basalt model file (required)"},
    {"--tokens", &O::tokens, "LIST", "the prompt as comma-separated token ids"},
    {"--tokens-file", &O::tokens_file, "PATH", "the same from a file, commas or blanks between the ids"},
    {"--max-new", &O::max_new, "N", "tokens to generate (default 16)"},
    {"--max-context", &O::max_context, "N", "the positions a conversation can have (default 8192)", 1},
    {"--greedy", &O::greedy, "", "the likeliest token each time (the default)"},
    {"--seed", &O::seed, "S", "draw the tokens, with this seed", 0, 18446744073709551615.0},
    {"--top-k", &O::top_k, "N", "draw from the N likeliest (default 20, 0 = all)"},
    {"--top-p", &O::top_p, "F", "draw from the likeliest tokens that hold this much probability (default 0.95)", 1e-30, 1},
    {"--temperature", &O::temperature, "F", "the draw's temperature (default 1)", 0, 1e30},
    {"--stop-eos", &O::stop_eos, "", "stop at an end-of-turn token"},
    {"--eos-ids", &O::eos_ids, "LIST", "the end-of-turn token ids (default the pack's); implies --stop-eos"},
    {"--gpu", &O::gpu, "N", "the GPU to use, as nvidia-smi numbers it (within CUDA_VISIBLE_DEVICES when set; default 0)"},
    {"--gpu-plan", &O::gpu_plan, "", "print the GPU choice as one JSON line and exit"},
    {"--serve", &O::serve, "", "stay resident and take requests on stdin (the server's mode)"},

    {"--spec", &O::spec, "N", "windows of at most N tokens: the last accepted one and up to N - 1 drafts, 0 or 1 = no drafts\n"
                              "(default: the model's own where the pack has a drafter, else 0)", 0, 64},
    {"--suffix-draft", &O::suffix_draft, "N", "draft from an earlier repeat of the last N or more tokens when it pays (default 3, 0 = off)"},
    {"--kv-resident", &O::kv_resident, "N", "the attention rows of the first N positions stay in VRAM, the others in page-locked RAM\n"
                                            "(default 0: all in VRAM)"},

    {"--expert-cache", &O::expert_cache, "N|auto", "experts kept in VRAM (default auto: what fits)"},
    {"--expert-profile", &O::expert_profile, "FILE", "the experts' ranking the start places from"},
    {"--expert-profile-save", &O::expert_profile_save, "FILE", "save what the run learned as a ranking here; a start with the file present\n"
                                                               "places from it"},
    {"--expert-profile-save-every", &O::expert_profile_save_every, "MIN", "and do so every MIN minutes between requests (default 10, 0 = at the end only)", 0, 1e6},
    {"--vram-reserve-mib", &O::vram_reserve_mib, "N", "VRAM left free (default 700)", 0, kMibMost},
    {"--resident-budget-gib", &O::resident_budget_gib, "F", "experts copied into page-locked RAM, the hottest VRAM does not hold (default 0, or what fits\n"
                                                            "beside 8 GiB for a model whose windows also compute them on the card)", 0, 1e6},
    {"--direct-cache-gib", &O::direct_cache_gib, "F", "RAM for the experts read from the drive, past the OS file cache", 0, 4096},
    {"--ram-reserve-mib", &O::ram_reserve_mib, "N", "RAM left free for the rest of the system (default 2048, 0 = no guard)", 0, kMibMost},
    {"--pool-workers", &O::pool_workers, "N", "the CPU expert pool's workers (default chosen from the cores)", 0, 1024},
    {"--pool-affinity", &O::pool_affinity, "auto|p-cores|all", "the cores the pool is sized for (default auto)"},

    {"--batch", &O::batch, "N", "requests answered at once, their replies written in turns (default 0: one at a time)", 0, 64},
    {"--slots", &O::batch, "N", "the same as --batch", 0, 64},
    {"--grammar", &O::grammar, "on|off", "a request's grammar binds its reply (default off)"},
    {"--more-samplers", &O::more_samplers, "on|off", "a request may set tfs, typ, top_a, xtc, dyna and sm (default off)"},
    {"--vision", &O::vision, "", "take pictures, encoded in this process"},
    {"--vision-external", &O::vision_external, "", "take pictures encoded by basalt-vision"},
    {"--image-pad-id", &O::image_pad_id, "ID", "the token that stands for a picture's rows (default the pack's)"},
    {"--turn-token", &O::turn_token, "ID", "the token that opens a chat turn (default the pack's)"},
    {"--tail-role-token", &O::tail_role_token, "ID", "a turn of this role right before the last one stays out of the checkpoint (default -1: none)", -1},
    {"--prompt-cache", &O::prompt_cache, "N", "checkpoints kept between requests (default 6, 0 = every prompt from its start)"},
    {"--prompt-cache-root", &O::prompt_cache_root, "N", "checkpoint a prompt's first turn boundary from N tokens on (default 2048, 0 = never)"},
    {"--checkpoint-pool-mib", &O::checkpoint_pool_mib, "N", "page-locked RAM the checkpoints share (default 4096)", 0, kMibMost},
    {"--conversation-cache-mib", &O::conversation_cache_mib, "N", "RAM for parked conversations (default 0 = off)", 0, kMibMost},
    {"--conversation-cache-slots", &O::conversation_cache_slots, "N", "conversations parked at most (default 4)", 0, 2147483647},
    {"--conversation-cache-min-free-mib", &O::conversation_cache_min_free_mib, "N", "RAM left free when parking (default 2560)", 0, kMibMost},
    {"--conversation-cache-min-tokens", &O::conversation_cache_min_tokens, "N", "park conversations of at least N tokens (default 0)", 0, 2147483647},
    {"--conversation-cache-disk-mib", &O::conversation_cache_disk_mib, "N", "disk for parked conversations (default 0 = off)", 0, kMibMost},
    {"--conversation-cache-dir", &O::conversation_cache_dir, "DIR", "the folder they are parked in"},
    {"--ppl-base", &O::ppl_base, "FILE", "the reference logits of ppl= requests"},
    {"--ppl-out", &O::ppl_out, "FILE", "where ppl= and score= requests write their rows"},
    {"--draft-log", &O::draft_log, "FILE", "a line for each window: its rows, the drafts kept, whether a repeat made them, and its times"},
    {"--diag-logit-hash", &O::diag_logit_hash, "", "a hash of each kept row's logits in the log"},
    {"--help", &O::help, "", "print this"},
    {"-h", &O::help, "", ""},
};

bool one_of(const std::string& word, const std::string& words) { return ("|" + words + "|").find("|" + word + "|") != std::string::npos; }

template <class T>
bool number(const std::string& text, T& out) {
    const char* const end = text.data() + text.size();
    const auto r = std::from_chars(text.data(), end, out);
    return r.ec == std::errc() && r.ptr == end;
}

/// Puts `text` into the option's field; false when it is no such value.
bool put(Options& o, const Option& row, const std::string& text) {
    return std::visit([&](auto field) {
        auto& to = o.*field;
        using T = std::decay_t<decltype(to)>;
        const std::string words = row.value;
        if constexpr (std::is_same_v<T, bool>) {
            return to = true;
        } else if constexpr (std::is_same_v<T, std::string>) {
            to = text;
            return words.find('|') == std::string::npos || one_of(text, words);
        } else if constexpr (std::is_same_v<T, std::vector<std::string>>) {
            return to.push_back(text), true;
        } else {
            if (text == "auto" && one_of(text, words)) return to = (T) -1, true;
            return number(text, to) && std::isfinite((double) to) && (double) to >= row.least && (double) to <= row.most;
        }
    }, row.to);
}

}  // namespace

const std::vector<Option>& shared_options() { return kTable; }

Options read_options(const std::vector<std::string>& args, const std::vector<Option>& own) {
    const auto find = [&](const std::string& name) -> const Option* {
        for (const std::vector<Option>* table : {&kTable, &own})
            for (const Option& row : *table)
                if (name == row.name) return &row;
        return nullptr;
    };
    Options o;
    for (size_t i = 0; i < args.size() && o.error.empty(); ++i) {
        const Option* const row = find(args[i]);
        if (row == nullptr) {
            o.error = "unknown argument: " + args[i];
            break;
        }
        const std::string value = row->value;
        double any = 0;
        const bool left_out = value.starts_with('[') && (i + 1 >= args.size() || !number(args[i + 1], any));
        const size_t takes = value.empty() || left_out ? 0 : 1 + (size_t) std::count(value.begin(), value.end(), ' ');
        if (i + takes >= args.size()) o.error = args[i] + " needs a value";
        if (takes == 0) (void) put(o, *row, left_out ? std::format("{}", row->left_out) : "");
        for (size_t k = 1; k <= takes && o.error.empty(); ++k)
            if (!put(o, *row, args[i + k])) o.error = args[i] + " " + args[i + k] + ": not a value of " + value;
        o.given.insert(row->name);
        i += takes;
    }
    for (const Option* row : lossy_options(o, own)) o.lossy += (o.lossy.empty() ? "" : ",") + std::string(row->name);
    return o;
}

std::vector<const Option*> lossy_options(const Options& o, const std::vector<Option>& own) {
    std::vector<const Option*> out;
    for (const std::vector<Option>* table : {&kTable, &own})
        for (const Option& row : *table) {
            const bool on = std::visit([&](auto field) {
                if constexpr (requires { o.*field > 0; }) return o.*field > 0;
                else return o.has(row.name);
            }, row.to);
            if (*row.lossy != '\0' && on) out.push_back(&row);
        }
    return out;
}

std::string option_help(const std::vector<ModelTraits>& models) {
    std::string out;
    const auto list = [&](const std::vector<Option>& rows) {
        for (const Option& row : rows) {
            if (*row.help == '\0') continue;
            std::string line = std::string("  ") + row.name + (*row.value ? " " : "") + row.value;
            line += line.size() < 30 ? std::string(30 - line.size(), ' ') : "\n" + std::string(30, ' ');
            for (const char* c = row.help; *c; ++c) line += *c == '\n' ? "\n" + std::string(30, ' ') : std::string(1, *c);
            out += line + "\n";
        }
    };
    list(kTable);
    for (const ModelTraits& m : models) {
        out += "\nOf " + m.arch + " alone:\n";
        list(m.options);
    }
    return out;
}

int window_rows(const Options& o, const ModelTraits& m, bool drafts) {
    if (o.spec < 0) return drafts ? m.spec : 0;
    return o.spec >= 2 ? (int) o.spec : 0;
}

std::vector<int32_t> read_ids(const std::string& text, std::string& error) {
    std::string blanks = text;
    std::replace(blanks.begin(), blanks.end(), ',', ' ');
    std::istringstream words(blanks);
    std::vector<int32_t> ids;
    for (std::string word; words >> word;) {
        int32_t id = 0;
        if (!number(word, id) || id < 0) {
            error = "'" + word.substr(0, 40) + "' is no token id";
            return {};
        }
        ids.push_back(id);
    }
    if (ids.empty()) error = "no token ids";
    return ids;
}

}  // namespace basalt::next

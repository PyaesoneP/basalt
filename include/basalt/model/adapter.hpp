// include/basalt/model/adapter.hpp - the seam between the shared engine and one model.
//
// Shared code (core, kernels, tiers, cache, server) sees a model only through `ModelDesc` and this interface.
// Each model lives in src/models/<arch>/ and registers an adapter under its architecture name. Shared code
// never includes a model's headers, and models never include each other (tools/check_model_layering.sh).
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/model/peer_hooks.hpp"
#include "basalt/model/rope_flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/program/gpu_select.hpp"
#include "basalt/program/grammar/reply_form.hpp"
#include "basalt/program/grammar/tool_form.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace basalt {
class GgufFile;
}
namespace basalt::core {
struct Json;
class LoadPlan;
class ModelFile;
}
namespace basalt::program {
struct CommonOptions;
}

namespace basalt::model {

/// Geometry of the model as shared code needs it. A model fills what it has; the rest stays zero.
struct ModelDesc {
    std::string arch;
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int64_t n_vocab = 0;
    int64_t n_expert = 0;        ///< routed experts per layer
    int64_t n_expert_used = 0;   ///< router top-k
    int64_t n_ff_exp = 0;        ///< routed expert hidden width
    int64_t n_expert_shared = 0;
    int64_t context_length = 0;  ///< the longest context the model supports (0: not stated)
    /// ggml type id of the gate/up/down blobs of one routed expert, per layer (empty: read from the tensors).
    std::vector<int32_t> expert_gate_up_type;
    std::vector<int32_t> expert_down_type;
};

/// A per-token side table read from storage (a per-layer embedding or an Engram table).
struct SideTableSpec {
    enum class Kind { Ple, Engram };
    Kind kind = Kind::Ple;
    std::string tensor;          ///< tensor name in the pack
    int64_t row_values = 0;
    int64_t rows = 0;
};

/// Tokenizer source: where the vocabulary lives and which chat template family the server uses.
struct TokenizerSpec {
    std::string vocab_key;       ///< metadata key holding the token list
    std::string chat_format;     ///< server-side chat format name
};

/// Outcome of a model operation.
/// Refused: the request cannot run (no room for its positions) and the session holds what it held before it; the engine
/// answers ERR and serves the next request. Error: the session cannot go on.
enum class Status { Ok, NotImplemented, Error, Refused };

struct Result {
    Status status = Status::Ok;
    std::string message;
    bool ok() const { return status == Status::Ok; }
};

struct DecodeRequest {
    const int32_t* tokens = nullptr;  ///< window of tokens, row 0 is the next position
    int n_tokens = 0;
    int64_t pos = 0;
    int32_t* next_token = nullptr;    ///< greedy token after the window's last row (optional)
    /// The pick after each row (optional, [n_tokens]). The window's rows then stay until a later call starts at an earlier
    /// position, which drops those past it.
    int32_t* row_tokens = nullptr;
    float* logits = nullptr;          ///< n_vocab logits after the window's last row (optional)
    const kernels::SamplerParams* sampling = nullptr;   ///< how next_token is drawn (null: greedy)
    const int32_t* history = nullptr; ///< per row, the last `history_len` tokens the pick follows (host), for the penalties
    int history_len = 0;
    /// Rows 1 .. n_tokens-1 are the drafts the session's own drafter left last (draft_end), in order. A sampled window may
    /// then keep each by the drafter's proposal (speculative sampling) instead of comparing it with its own draw.
    bool drawn_drafts = false;
};

struct PrefillRequest {
    const int32_t* tokens = nullptr;
    int n_tokens = 0;
    int64_t pos = 0;
    /// Positions between these tokens and the read's stop, -1 unknown. State is saved or resumed only at that stop: a model
    /// may leave rows further back short of its last layers.
    int64_t rows_after = -1;
    std::function<void(int)> progress;   ///< optional: called with the tokens of this request read so far
    std::function<void(int)> live;       ///< optional: an estimate of the same, from a driver thread, inside a chunk
    std::function<bool()> stop;          ///< optional: true ends the read at a chunk's end; nothing can continue from there
    int total_tokens = 0;                ///< what the whole prompt still has to read, this part included: sizes the workspaces
    bool more = false;                   ///< another part follows: the workspaces stay until end_prompt()
};

/// Model-owned per-conversation state (recurrent state, KV, windows).
class ModelSession {
public:
    virtual ~ModelSession() = default;
    virtual Result decode_window(const DecodeRequest& r) = 0;
    virtual Result prefill_chunk(const PrefillRequest& r) = 0;
    /// The rows a decode_batch call holds in all; 0: this model's sessions do not batch their windows.
    virtual int batch_rows() const { return 0; }
    /// The windows reqs[0..n) of the distinct sessions[0..n) (sessions of one model, this one among them) as one batch, the
    /// model's weights read once: each session ends as after its own decode_window(reqs[i]). The windows' rows total at most
    /// batch_rows().
    virtual Result decode_batch(ModelSession* const* sessions, const DecodeRequest* reqs, int n) {
        for (int i = 0; i < n; ++i)
            if (Result r = sessions[i]->decode_window(reqs[i]); !r.ok()) return r;
        return {};
    }
    /// After the batch rounds' last decode_batch over sessions[0..n) (this one first; a lone decode_window, n = 1) and before
    /// any of them drafts: the rows each window keeps (its accepted drafts and the pick after them, fewer where its request
    /// ended). A model that settles a window's state at once (a verifier that rolls the rejected rows back) does it here;
    /// the default leaves it to the next window's position.
    virtual Result decode_kept(ModelSession* const* sessions, const int* kept, int n) {
        (void) sessions; (void) kept; (void) n;
        return {};
    }
    /// Draws the token of row `row` of the last decoded window again under `bias` (n_vocab floats): the grammar's mask.
    virtual Result resample_row(int row, const float* bias, int32_t& token) { (void) row; (void) bias; (void) token; return {Status::NotImplemented, "this model cannot draw again"}; }
    /// The rows a decode window may hold; 1 when the session drafts nothing.
    virtual int max_window() const { return 1; }
    /// For a drafter that sets its windows' length itself (a stop rule in its chain): the rows of the next window over its
    /// drafts `chance[0..n)` (one plus the drafts it keeps); the draft policy then only weighs a lookup proposal against
    /// them. 0: the policy picks the length from the drafts' stated chances.
    virtual int own_window(const float* chance, int n) const { (void) chance; (void) n; return 0; }
    /// Starts `n` drafts (at most max_window() - 1) after `anchor`, the token at position `pos`. The rows of the last window
    /// before `pos` were accepted.
    virtual Result draft_begin(int32_t anchor, int64_t pos, int n) { (void) anchor; (void) pos; (void) n; return {Status::NotImplemented, "this model has no drafter"}; }
    /// draft_begin for `count` sessions of this model (peers[i] after anchors[i] at pos[i], n[i] drafts), in one pass where
    /// the model can; each session's draft_end then reads its own.  The default starts each in turn.
    virtual Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
        for (int i = 0; i < count; ++i)
            if (Result r = peers[i]->draft_begin(anchors[i], pos[i], n[i]); !r.ok()) return r;
        return {};
    }
    /// Whether draft `j` (from 0) of `n` can be in the next window, from the chances of drafts 0..j (the later ones not
    /// known yet).
    using DraftNeed = std::function<bool(const float* chance, int j, int n)>;
    /// The drafts draft_begin started: `n` tokens and each one's estimated chance of acceptance, at most `max_n`. A
    /// session that makes its drafts in turn may stop before the first draft `need` rules out (when set): no window
    /// would verify it, so only its time is at stake.
    virtual Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) { (void) ids; (void) conf; (void) max_n; (void) n; (void) need; return {Status::NotImplemented, "this model has no drafter"}; }
    /// Rows row0..row0+n of the last decoded window: picks[t]'s log probability and the row's `top` likeliest tokens,
    /// kernels::kLogprobStride floats a row to the host `out` (basalt/kernels/logprobs.hpp).
    virtual Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) { (void) row0; (void) n; (void) picks; (void) top; (void) out; return {Status::NotImplemented, "this model keeps no logits"}; }
    /// The logits of row `row` of the last decoded window (n_vocab floats).
    virtual Result copy_logits(int row, float* out) { (void) row; (void) out; return {Status::NotImplemented, "this model keeps no logits"}; }
    /// The running state at position `pos`: what cannot be rewound. Positional state stays valid below it.  Its size, which
    /// a checkpoint's host buffer takes, and the device regions it lives in (packed in this order into the checkpoint's
    /// bytes, the same list whatever the position) with the stream the session works on: the shared engine copies them
    /// (basalt/core/checkpoint_transfer.hpp).  `save`: a checkpoint is about to be taken at `pos`; the session brings its
    /// state to `pos` first, or refuses.
    virtual Result running_state(int64_t pos, bool save, core::RunningState& s) { (void) pos; (void) save; (void) s; return {Status::NotImplemented, "this model keeps no checkpoint"}; }
};

/// The texts of the model's own tokens in the pack's vocabulary (a name may hold one `*` for a suffix that differs between files): the defaults of --eos-ids, --turn-token, --image-pad-id,
/// and a video group's pad ("" for a model that reads no video).
struct TokenNames {
    std::vector<std::string> eos;
    std::string turn;
    std::string image_pad;
    std::string video_pad;
    /// The role word after `turn` that opens the model's own reply (empty: the turn token opens no reply).
    std::string reply_role;
};

class FlagArgs;

class ModelAdapter {
public:
    virtual ~ModelAdapter() = default;
    /// Architecture name: the pack `meta.arch` and the GGUF `general.architecture`.
    virtual const char* arch() const = 0;
    /// Refuses a file that is not this model; empty string when it is.
    virtual std::string validate(const GgufFile& meta) const = 0;
    /// Geometry from the file's metadata.
    virtual ModelDesc describe(const GgufFile& meta) const = 0;
    virtual std::vector<SideTableSpec> side_tables(const ModelDesc&) const { return {}; }
    virtual TokenizerSpec tokenizer_spec() const = 0;
    /// Starts and serves the model (or runs the CLI path) to the process's exit code.
    virtual int run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const = 0;
    /// The verify window a start with these flags runs (0: plain decode), once finish_flags() has run.
    virtual int planned_spec(const program::CommonOptions& o) const;
    /// The flags the quality gate starts this model with, space separated.
    virtual const char* quality_flags() const { return ""; }
    /// The model's name as a community benchmark row records it, for the pack whose metadata is `gguf_kv`; empty for a
    /// model that has none.
    virtual const char* model_name(const core::Json& gguf_kv) const {
        (void) gguf_kv;
        return "";
    }
    /// The KV cache format a community benchmark row runs this model with when it takes no int8; empty: its default.
    virtual const char* community_kv() const { return ""; }
    /// The quant label of a community row when the pack's name carries none (its name ends in no format word), for the
    /// pack whose metadata is `meta`; empty: "unknown".
    virtual const char* community_quant(const core::Json& meta) const {
        (void) meta;
        return "";
    }
    /// The widest window the gate scores on this model; 0 takes what the request asks.
    virtual int quality_window() const { return 1; }
    /// The most parallel slots (--batch) the model batches: each slot's window takes at least one row of a batch window. A
    /// start asking for more is refused.
    virtual int max_slots() const = 0;
    /// What the model runs with several cards: the most cards each mode takes, 0 for a mode it does not run.
    virtual program::GpuModes gpu_modes() const = 0;
    virtual TokenNames token_names() const = 0;
    /// The pre-tokenizer's name in the pack's tokenizer.json and its rule.
    struct PreTokenizer {
        const char* name = "";
        void (*split)(const char* text, size_t size, std::vector<size_t>& ends) = nullptr;
    };
    virtual PreTokenizer pretokenizer() const = 0;
    virtual program::grammar::ToolForm tool_form() const = 0;
    /// Pack-aware tool form (for models whose special tags carry a pack-specific suffix); defaults to tool_form().
    virtual program::grammar::ToolForm tool_form(const core::ModelFile& /*file*/) const { return tool_form(); }
    /// Where the model's reply holds its thinking, for the grammar guard (the default: a <think> block).
    virtual program::grammar::ReplyForm reply_form() const { return {}; }
    /// Pack-aware reply form; defaults to reply_form().
    virtual program::grammar::ReplyForm reply_form(const core::ModelFile& /*file*/) const { return reply_form(); }
    /// The options object of this model: the common flags and its own.
    virtual std::unique_ptr<program::CommonOptions> make_options() const;
    /// Takes a flag outside the common set; false when this model has no such flag. `code`: an exit code for a bad value.
    virtual bool parse_flag(const std::string& name, FlagArgs& args, program::CommonOptions& o, int& code) const {
        (void) name; (void) args; (void) o; (void) code;
        return false;
    }
    /// After the last flag: what the model's flags imply; an exit code when they conflict.
    virtual std::optional<int> finish_flags(program::CommonOptions& o) const { (void) o; return std::nullopt; }
};

/// Registry of adapters by architecture name. Registration is explicit (`models::register_builtin_models()`
/// from the program's main), so linking order never decides what exists.
void register_adapter(std::unique_ptr<ModelAdapter> a);
/// Null when no adapter has that architecture.
const ModelAdapter* find_adapter(const std::string& arch);
std::vector<std::string> adapter_names();
/// Why no adapter serves `arch`: a Basalt model this build left out (what the build holds and the option that adds
/// it), or an architecture Basalt does not have.
std::string unavailable_architecture(const std::string& arch);
/// The adapter for a file's `general.architecture`, or null with `err` set.
const ModelAdapter* adapter_for(const GgufFile& meta, std::string& err);
/// Replaces the old architecture guard: empty when the file belongs to a registered model and validates.
std::string check_architecture(const GgufFile& meta);

}  // namespace basalt::model

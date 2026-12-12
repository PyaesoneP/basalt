// basalt/core/read_ahead_predictor.hpp - the read-ahead's learned predictor of a later layer's routing.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::core {

/// An expert is read ahead when some token's predicted logit for it beats that token's predicted k-th logit by this.
constexpr float kReadAheadMargin = 0.1f;
/// At most this many experts of a layer are read ahead.
constexpr int kReadAheadMost = 32;
/// A layer is predicted from the FFN input this many layers before it: one layer ahead leaves the drive no time.
constexpr int kReadAheadLead = 2;

/// The read-ahead's pick from predicted router logits z [n_tok][n_expert]: the experts some token's logit puts at least
/// `margin` above that token's k-th, at most `most`, the largest lead first, none `skip(e)` turns down.  Returns the
/// count written to `out`.
int read_ahead_pick(const float* z, int64_t n_tok, int n_expert, int k, float margin,
                    const std::function<bool(int)>& skip, int32_t* out, int most);

/// For each layer t from `lead` on, a linear map from layer t - lead's FFN input to layer t's router logits: int8 rows
/// with a scale per 32 values, and a bias.  Learned by ridge regression from the prompts a server read
/// (--read-ahead-train).  A prediction only: what is computed is unchanged.
struct ReadAheadPredictor {
    int n_layers = 0, n_embd = 0, n_expert = 0;
    int k = 0;      ///< the experts each token routes
    int lead = 2;   ///< layers between the input a layer is predicted from and that layer
    uint64_t tokens = 0;        ///< prompt tokens it was learned from
    uint64_t fingerprint = 0;   ///< the routers it was learned beside (router_fingerprint)
    std::vector<int8_t> q;      ///< [n_layers][n_expert][n_embd]; layers below `lead` are zero
    std::vector<float> s;       ///< [n_layers][n_expert][n_embd / 32]
    std::vector<float> b;       ///< [n_layers][n_expert]

    void resize(int layers, int embd, int experts, int top_k, int lead_layers);
    /// Layer t's experts to read ahead, most likely first, at most `most`: from layer t - lead's FFN input `x`
    /// (`n_tok` rows of n_embd).  `skip(e)`: an expert not worth reading (a GPU holds it).  Returns the count.
    int pick(int t, const float* x, int64_t n_tok, const std::function<bool(int)>& skip, int32_t* out, int most) const;
    /// Layer t's rows from a solved ridge W [n_embd + 1][n_expert] (the last row is the bias).
    void set_layer(int t, const double* W);
};

/// A 64-bit FNV-1a over the routers' int8 codes: a predictor is refused beside other routers.
uint64_t router_fingerprint(const int8_t* q, size_t n);

bool save_read_ahead_predictor(const std::string& path, const ReadAheadPredictor& p, std::string& err);
bool load_read_ahead_predictor(const std::string& path, ReadAheadPredictor& p, std::string& err);

/// Ridge regression: W [m][nz] = (A + lam * mean(diag A) * I)^-1 C, with A [m][m] symmetric (its lower triangle is
/// read and overwritten by the Cholesky factor) and C [m][nz].  false: A is not positive definite.
bool ridge_solve(std::vector<double>& A, const double* C, int m, int nz, double lam, double* W);

}  // namespace basalt::core

// include/basalt/models/qwen4exp/shape.hpp - the widths of the Qwen4 family the kernels are compiled for.
//
// A pack states its widths in its metadata; the load picks the shape they make (`select_shape`, meta.hpp) and refuses
// any other.  Host code reads the active shape at run time.  A kernel that holds a width as a compile-time constant is
// built once per shape (its code in a <name>_body.inc, included in a namespace per shape) and its entry points call the
// active shape's copy.  A new width of the family is a row here and a copy in each such kernel (they `static_assert` on
// kShapeCount).
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp {

struct Shape {
    int embd;     ///< hidden size
    int heads;    ///< attention query heads (head width 256)
    int gdn_v;    ///< GDN value heads (key heads 16, head width 128)
    int ff;       ///< routed (and shared) expert width
    int lr;       ///< hyper-connection low rank
    int k;        ///< experts the router picks per token
    int ne;       ///< routed experts per layer
    int layers;   ///< layers (every fourth is full attention)
    const char* name;   ///< the model's name (--gpu-plan's "model", the GPU-mode refusals)
    constexpr int conv() const { return 2 * 128 * 16 + 128 * gdn_v; }   ///< GDN conv channels
    constexpr int value() const { return 128 * gdn_v; }                 ///< GDN value width (equals heads * 256)
};
inline constexpr Shape kFlash{2560, 24, 48, 640, 320, 10, 512, 48, "Qwen3.8-Flash-Next"};
inline constexpr Shape kA3b{2048, 16, 32, 512, 256, 8, 256, 40, "Qwen4-35B-A3B"};
static_assert(kFlash.value() == kFlash.heads * 256 && kA3b.value() == kA3b.heads * 256,
              "the attention output and the GDN output share buffers of one width");

/// Every shape built in, by index: what the per-shape entry points switch on.
inline constexpr Shape kShapes[] = {kFlash, kA3b};
inline constexpr int kShapeCount = (int) (sizeof kShapes / sizeof kShapes[0]);
inline constexpr int kFlashShape = 0, kA3bShape = 1;

/// The shape the loaded pack runs on (Flash-Next's until a load selects another); one model per process.
inline int& active_shape_index_ref() {
    static int index = kFlashShape;
    return index;
}
inline int shape_index() { return active_shape_index_ref(); }
inline const Shape& active_shape() { return kShapes[shape_index()]; }
/// Flash-Next's shape: the paths built for its widths only key on this.
inline bool shape_is_flash() { return shape_index() == kFlashShape; }

}  // namespace basalt::models::qwen4exp

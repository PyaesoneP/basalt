// include/basalt/models/qwen4exp/shape.hpp - the widths of the Qwen4 family the kernels are compiled for.
//
// A pack states its widths in its metadata; the load picks the shape they make (`select_shape`, meta.hpp) and refuses
// any other.  Host code reads the active shape at run time.  A kernel that holds a width as a compile-time constant is
// instantiated for every shape and called through the active one, so each shape runs the code built for it.  A new width
// of the family is a row here and a case in each such kernel (they `static_assert` on kShapeCount).
#pragma once

#include <cstdint>
#include <type_traits>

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
    constexpr int conv() const { return 2 * 128 * 16 + 128 * gdn_v; }   ///< GDN conv channels
    constexpr int value() const { return 128 * gdn_v; }                 ///< GDN value width (equals heads * 256)
    constexpr bool operator==(const Shape&) const = default;
};
inline constexpr Shape kFlash{2560, 24, 48, 640, 320, 10, 512, 48};   ///< Qwen3.8-Flash-Next
inline constexpr Shape kA3b{2048, 16, 32, 512, 256, 8, 256, 40};      ///< Qwen4-35B-A3B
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

/// Calls `f(std::integral_constant<int, i>{})` for the active shape's index i: a kernel instantiated per shape takes its
/// shape as `kShapes[decltype(i)::value]`.
template <class F>
decltype(auto) with_shape(F&& f) {
    static_assert(kShapeCount == 2, "a shape added to kShapes needs its case here");
    return shape_index() == kA3bShape ? f(std::integral_constant<int, kA3bShape>{})
                                      : f(std::integral_constant<int, kFlashShape>{});
}

}  // namespace basalt::models::qwen4exp

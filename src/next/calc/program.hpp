// src/next/calc/program.hpp - programs written down step by step: `on(p, stream).launch<&kernel>(arguments...)`.
#pragma once

#include "next/data/program.hpp"

#include <cstring>
#include <new>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

namespace basalt::next {

namespace detail {

template <auto Fn> constexpr std::string_view kernel_name() {
    std::string_view s = __PRETTY_FUNCTION__;
    s = s.substr(s.find("Fn = ") + 5);
    s = s.substr(0, s.find_first_of(";]"));
    if (const size_t paren = s.find('('); paren != std::string_view::npos && paren > 0) s = s.substr(0, paren);
    return s.substr(s.rfind(':') + 1);
}

/// A kernel function's parameters.
template <class F> struct Params;
template <class R, class... P> struct Params<R (*)(P...)> {
    static constexpr size_t count = sizeof...(P);
    template <size_t I> using at = std::decay_t<std::tuple_element_t<I, std::tuple<P...>>>;
};

/// What a step keeps of the arguments `A`: each as its parameter's type, a handle as it is.
template <class F, class I, class... A> struct Kept;
template <class F, size_t... I, class... A> struct Kept<F, std::index_sequence<I...>, A...> {
    using type = std::tuple<std::conditional_t<std::is_same_v<std::decay_t<A>, Handle>, Handle, typename Params<F>::template at<I>>...>;
    static constexpr bool plain =
        (std::is_trivially_copyable_v<std::conditional_t<std::is_same_v<std::decay_t<A>, Handle>, Handle, typename Params<F>::template at<I>>> && ...);
};

template <class T> const T& given(const T& x, int, const Handles&) { return x; }
inline void* given(const Handle& x, int stream, const Handles& h) {
    return x.kind == Handle::Event ? h.events[x.index] : h.streams[x.kind == Handle::Here ? stream : x.index];
}

}  // namespace detail

/// Appends steps on one stream of a program.
class On {
public:
    On(Program& p, int stream, Start start = Start::After) : p_(p), stream_((uint8_t) stream), start_(start) {}

    /// The same stream, its launches starting as `start` says.
    On starting(Start start) const { return {p_, stream_, start}; }

    /// `Fn(args...)`, the step's stream where kHere stands among them, or last.
    template <auto Fn, class... A> void launch(A&&... args) const {
        using F = decltype(Fn);
        if constexpr (sizeof...(A) + 1 == detail::Params<F>::count) {
            launch<Fn>(std::forward<A>(args)..., kHere);
        } else {
            static_assert(sizeof...(A) == detail::Params<F>::count, "every argument is given");
            using Kept = detail::Kept<F, std::index_sequence_for<A...>, A...>;
            using Tuple = typename Kept::type;
            static_assert(sizeof(Tuple) <= kMaxArgs && alignof(Tuple) <= 16 && Kept::plain);
            Step& s = add(Op::Launch, detail::kernel_name<Fn>());
            std::memset(s.launch.args, 0, sizeof(Tuple));
            new (s.launch.args) Tuple(std::forward<A>(args)...);
            s.launch.call = [](const void* a, int stream, const Handles& h) {
                std::apply([&](const auto&... x) { (void) Fn(detail::given(x, stream, h)...); }, *std::launder(static_cast<const Tuple*>(a)));
            };
        }
    }
    void copy(void* to, const void* from, size_t bytes, Way way = Way::CardToCard) const { copy2d(to, bytes, from, bytes, bytes, 1, way); }
    void copy2d(void* to, size_t to_pitch, const void* from, size_t from_pitch, size_t bytes, size_t rows,
                Way way = Way::CardToCard) const {
        if (bytes > 0 && rows > 0) add(Op::Copy).copy = {to, from, bytes, rows, to_pitch, from_pitch, way};
    }
    void fill(void* to, int value, size_t bytes) const { add(Op::Fill).fill = {to, bytes, value}; }
    void signal(int event) const { add(Op::Signal).event = (uint16_t) event; }
    void wait(int event) const { add(Op::Wait).event = (uint16_t) event; }

private:
    Step& add(Op op, std::string_view name = {}) const {
        Step& s = p_.emplace_back();
        s.op = op;
        s.stream = stream_;
        s.start = op == Op::Launch ? start_ : Start::After;
        s.event = 0;
        s.name = name;
        return s;
    }
    Program& p_;
    uint8_t stream_;
    Start start_;
};

inline On on(Program& p, int stream = 0) { return {p, stream}; }

}  // namespace basalt::next

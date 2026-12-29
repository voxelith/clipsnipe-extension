// Forward-mode automatic differentiation for generated Cmajor code.
//
// The C++ that Cmajor emits is compiled a second time with `float` and `double`
// swapped for these types, which carry LANES partial derivatives alongside each
// value. That gives exact gradients for any Cmajor program, custom ones included.
#pragma once
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace ad
{
constexpr int LANES = 16;
typedef float Lanes __attribute__ ((vector_size (LANES * 4), aligned (4)));

template <typename T>
struct Dual
{
    T v {};
    Lanes d {};

    Dual() = default;
    template <typename N, typename = std::enable_if_t<std::is_arithmetic_v<N>>>
    Dual (N n) : v (static_cast<T> (n)) {}
    Dual (T value, Lanes deriv) : v (value), d (deriv) {}
    template <typename U> Dual (const Dual<U>& o) : v (static_cast<T> (o.v)), d (o.d) {}

    template <typename N, typename = std::enable_if_t<std::is_arithmetic_v<N>>>
    explicit operator N() const { return static_cast<N> (v); }

    Dual operator-() const { return { -v, -d }; }
    Dual& operator+= (const Dual& o) { v += o.v; d += o.d; return *this; }
    Dual& operator-= (const Dual& o) { v -= o.v; d -= o.d; return *this; }
    Dual& operator*= (const Dual& o) { return *this = *this * o; }

    friend Dual operator+ (const Dual& a, const Dual& b) { return { a.v + b.v, a.d + b.d }; }
    friend Dual operator- (const Dual& a, const Dual& b) { return { a.v - b.v, a.d - b.d }; }
    friend Dual operator* (const Dual& a, const Dual& b) { return { a.v * b.v, a.d * (float) b.v + b.d * (float) a.v }; }
    friend Dual operator/ (const Dual& a, const Dual& b) { auto r = 1 / b.v; auto q = a.v * r; return { q, (a.d - b.d * (float) q) * (float) r }; }

    // Constants have no derivative, so skip the work.
    #define AD_IF template <typename N, typename = std::enable_if_t<std::is_arithmetic_v<N>>>
    AD_IF friend Dual operator+ (const Dual& a, N n) { return { a.v + (T) n, a.d }; }
    AD_IF friend Dual operator+ (N n, const Dual& a) { return { a.v + (T) n, a.d }; }
    AD_IF friend Dual operator- (const Dual& a, N n) { return { a.v - (T) n, a.d }; }
    AD_IF friend Dual operator- (N n, const Dual& a) { return { (T) n - a.v, -a.d }; }
    AD_IF friend Dual operator* (const Dual& a, N n) { return { a.v * (T) n, a.d * (float) n }; }
    AD_IF friend Dual operator* (N n, const Dual& a) { return { a.v * (T) n, a.d * (float) n }; }
    AD_IF friend Dual operator/ (const Dual& a, N n) { return a * (1 / (T) n); }
    #undef AD_IF

    friend bool operator<  (const Dual& a, const Dual& b) { return a.v <  b.v; }
    friend bool operator>  (const Dual& a, const Dual& b) { return a.v >  b.v; }
    friend bool operator<= (const Dual& a, const Dual& b) { return a.v <= b.v; }
    friend bool operator>= (const Dual& a, const Dual& b) { return a.v >= b.v; }
    friend bool operator== (const Dual& a, const Dual& b) { return a.v == b.v; }
    friend bool operator!= (const Dual& a, const Dual& b) { return a.v != b.v; }
};

template <typename T> struct IsDual : std::false_type {};
template <typename T> struct IsDual<Dual<T>> : std::true_type {};

// Plain numbers fall through to <cmath>.
#define AD_UNARY(name, deriv) \
    template <typename T> Dual<T> name (const Dual<T>& a) { using std::name; T x = a.v, y = name (x); (void) x; (void) y; return { y, a.d * (float) (deriv) }; } \
    template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>> T name (T a) { return std::name (a); }

AD_UNARY (sin,   std::cos (x))
AD_UNARY (cos,   -std::sin (x))
AD_UNARY (tan,   1 + y * y)
AD_UNARY (exp,   y)
AD_UNARY (log,   1 / x)
AD_UNARY (log10, T (0.4342944819032518) / x)
AD_UNARY (sqrt,  y > 0 ? T (0.5) / y : T (0))
AD_UNARY (sinh,  std::cosh (x))
AD_UNARY (cosh,  std::sinh (x))
AD_UNARY (tanh,  1 - y * y)
AD_UNARY (asinh, 1 / std::sqrt (x * x + 1))
AD_UNARY (acosh, 1 / std::sqrt (x * x - 1))
AD_UNARY (atanh, 1 / (1 - x * x))
AD_UNARY (asin,  1 / std::sqrt (1 - x * x))
AD_UNARY (acos,  -1 / std::sqrt (1 - x * x))
AD_UNARY (atan,  1 / (1 + x * x))
AD_UNARY (abs,   x < 0 ? T (-1) : T (1))
AD_UNARY (floor, 0)
AD_UNARY (ceil,  0)
AD_UNARY (rint,  0)
#undef AD_UNARY

template <typename T> bool isnan (const Dual<T>& a) { return std::isnan (a.v); }
template <typename T> bool isinf (const Dual<T>& a) { return std::isinf (a.v); }
template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>> bool isnan (T a) { return std::isnan (a); }
template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>> bool isinf (T a) { return std::isinf (a); }

template <typename T> T fmod (const T& a, const T& b)
{
    if constexpr (IsDual<T>::value) { auto n = std::trunc (a.v / b.v); return { std::fmod (a.v, b.v), a.d - b.d * (float) n }; }
    else return std::fmod (a, b);
}

template <typename T> T remainder (const T& a, const T& b)
{
    if constexpr (IsDual<T>::value) { auto n = std::rint (a.v / b.v); return { std::remainder (a.v, b.v), a.d - b.d * (float) n }; }
    else return std::remainder (a, b);
}

template <typename T> T pow (const T& a, const T& b)
{
    if constexpr (IsDual<T>::value)
    {
        auto y = std::pow (a.v, b.v);
        auto da = a.v != 0 ? b.v * y / a.v : (b.v == 1 ? 1.0f : 0.0f);
        auto db = a.v > 0 ? y * std::log (a.v) : 0.0f;
        return { y, a.d * (float) da + b.d * (float) db };
    }
    else return std::pow (a, b);
}

template <typename T> T atan2 (const T& a, const T& b)
{
    if constexpr (IsDual<T>::value) { auto r = 1 / (a.v * a.v + b.v * b.v + 1e-30f); return { std::atan2 (a.v, b.v), (a.d * (float) b.v - b.d * (float) a.v) * (float) r }; }
    else return std::atan2 (a, b);
}

using Float = Dual<float>;
using Double = Dual<double>;
} // namespace ad

template <typename T> struct std::is_floating_point<ad::Dual<T>> : std::true_type {};

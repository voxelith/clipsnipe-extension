// Renders a population of parameter sets in parallel, and pulls gradients back
// through the dual-number build. Included after the generated code, which
// provides plain::Synth, dual::Synth and the setters.
#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>
#include <vector>
#if defined (__SSE__) || defined (__x86_64__)
 #include <immintrin.h>
#endif

#if defined (_WIN32)
 #define EXPORT extern "C" __declspec (dllexport)
#else
 #define EXPORT extern "C" __attribute__ ((visibility ("default")))
#endif

static void flushDenormals()
{
   #if defined (__SSE__) || defined (__x86_64__)
    _mm_setcsr (_mm_getcsr() | 0x8040);
   #elif defined (__aarch64__)
    uint64_t r; asm volatile ("mrs %0, fpcr" : "=r" (r)); asm volatile ("msr fpcr, %0" : : "r" (r | (1 << 24)));
   #endif
}

template <typename Fn>
static void parallel (int jobs, int threads, Fn&& fn)
{
    std::atomic<int> next { 0 };
    auto work = [&] { flushDenormals(); for (int i; (i = next++) < jobs;) fn (i); };
    std::vector<std::thread> pool;
    for (int i = 1; i < std::min (threads, jobs); ++i) pool.emplace_back (work);
    // A fresh thread even when alone, so the caller's float mode is left as it was.
    pool.emplace_back (work);
    for (auto& t : pool) t.join();
}

// Applies parameters, lets their ramps settle for one frame, then strikes.
template <typename Synth, typename Param, typename Sink>
static void run (const Param* params, int frames, double rate, float velocity, float pitch, int seed, Sink&& sink)
{
    auto s = std::make_unique<Synth>();
    s->initialise (seed, rate);
    applyParams (*s, params, pitch);
    s->advance (1);
    s->settling = false;
    strike (*s, velocity);

    for (int done = 0; done < frames;)
    {
        auto n = std::min (frames - done, (int) Synth::maxFramesPerBlock);
        s->advance (n);
        sink (s->cmajIO.out.elements, done, n);
        done += n;
    }
}

EXPORT int paramCount() { return NUM_PARAMS; }

/// params [batch, NUM_PARAMS] -> out [batch, frames]
EXPORT void render (const float* params, int batch, int frames, double rate, float velocity, float pitch, int seed, int threads, float* out)
{
    parallel (batch, threads, [&] (int b)
    {
        using Real = std::decay_t<decltype (plain::Synth().cmajIO.out.elements[0])>;  // float, or double in a reference build
        std::vector<Real> p (params + b * NUM_PARAMS, params + (b + 1) * NUM_PARAMS);
        run<plain::Synth> (p.data(), frames, rate, velocity, pitch, seed,
                           [&] (const Real* x, int at, int n) { std::copy (x, x + n, out + (size_t) b * frames + at); });
    });
}

/// Given dLoss/dAudio [batch, frames], accumulates dLoss/dParam for the listed parameters into grads [batch, count].
EXPORT void pullback (const float* params, const float* adjoint, int batch, int frames, double rate, float velocity, float pitch, int seed,
                      const int* which, int count, int threads, float* grads)
{
    const int passes = (count + ad::LANES - 1) / ad::LANES;

    parallel (batch * passes, threads, [&] (int job)
    {
        const int b = job / passes, first = (job % passes) * ad::LANES, lanes = std::min (ad::LANES, count - first);
        std::vector<ad::Float> p (NUM_PARAMS);
        for (int i = 0; i < NUM_PARAMS; ++i) p[i] = params[b * NUM_PARAMS + i];
        for (int l = 0; l < lanes; ++l) p[which[first + l]].d[l] = 1;

        const float* w = adjoint + (size_t) b * frames;
        ad::Lanes total {};
        run<dual::Synth> (p.data(), frames, rate, velocity, pitch, seed,
                          [&] (const ad::Float* x, int at, int n) { for (int i = 0; i < n; ++i) total += x[i].d * w[at + i]; });
        for (int l = 0; l < lanes; ++l) grads[b * count + first + l] = total[l];
    });
}

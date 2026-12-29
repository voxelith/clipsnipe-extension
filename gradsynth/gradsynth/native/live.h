// Plays a patch in real time. Compiled to WebAssembly and run in the browser's
// audio thread; included after the generated code, like host.h.
#include <algorithm>
#include <cmath>

#define EXPORT extern "C" __attribute__ ((visibility ("default")))

static constexpr int VOICES = 8, BLOCK = 128;

struct Voice
{
    plain::Synth synth;
    float pitch = 1, peak = 0;
    int age = 0;
    bool active = false;
};

static Voice* voices;
static float params[NUM_PARAMS + 1], mix[BLOCK];
static double sampleRate = 48000;
static int hits = 0;

EXPORT float* parameters() { return params; }

EXPORT void start (double rate)
{
    sampleRate = rate;
    if (voices == nullptr) voices = new Voice[VOICES];
    for (int i = 0; i < VOICES; ++i) voices[i].active = false;
}

static void configure (Voice& v)
{
    applyParams (v.synth, params, v.pitch);
    v.synth.settling = true;  // makes the next block pass the new values on
}

/// Call after writing to parameters().
EXPORT void update()
{
    for (int i = 0; i < VOICES; ++i)
        if (voices[i].active) configure (voices[i]);
}

static void advance (Voice& v, float* out, int frames, float gain, float gainStep)
{
    v.synth.advance (frames);
    v.synth.settling = false;
    v.peak = 0;
    for (int i = 0; i < frames; ++i)
    {
        const float x = v.synth.cmajIO.out.elements[i];
        v.peak = std::max (v.peak, std::abs (x));
        out[i] += x * std::max (0.0f, gain);
        gain += gainStep;
    }
    v.age += frames;
}

/// again: strike whatever is already ringing at this pitch, rather than a fresh copy.
EXPORT void hit (float velocity, float pitch, int again)
{
    Voice* v = nullptr;
    if (again)
        for (int i = 0; i < VOICES; ++i)
            if (voices[i].active && voices[i].pitch == pitch && (v == nullptr || voices[i].age < v->age)) v = &voices[i];

    if (v == nullptr)
    {
        for (int i = 0; i < VOICES && v == nullptr; ++i)
            if (! voices[i].active) v = &voices[i];

        if (v == nullptr)  // all busy: fade out the quietest over one block
        {
            v = voices;
            for (int i = 1; i < VOICES; ++i) if (voices[i].peak < v->peak) v = &voices[i];
            advance (*v, mix, BLOCK, 1.0f, -1.0f / BLOCK);
        }

        v->synth.initialise (++hits, sampleRate);
        v->pitch = pitch;
        v->active = true;
        configure (*v);
        v->synth.advance (1);
        v->synth.settling = false;
    }

    v->age = 0;
    v->peak = 1;
    strike (v->synth, velocity);
}

EXPORT void silence()
{
    for (int i = 0; i < VOICES; ++i)
    {
        if (voices[i].active) advance (voices[i], mix, BLOCK, 1.0f, -1.0f / BLOCK);
        voices[i].active = false;
    }
}

/// Returns BLOCK mono samples.
EXPORT float* process()
{
    static float out[BLOCK];
    std::copy (mix, mix + BLOCK, out);  // tails of voices that were just cut
    std::fill (mix, mix + BLOCK, 0.0f);

    for (int i = 0; i < VOICES; ++i)
    {
        auto& v = voices[i];
        if (! v.active) continue;
        advance (v, out, BLOCK, 1.0f, 0.0f);
        if ((v.peak < 1.0e-5f && v.age > sampleRate) || ! std::isfinite (v.peak)) v.active = false;
    }
    return out;
}

EXPORT int ringing()
{
    int n = 0;
    for (int i = 0; i < VOICES; ++i) n += voices[i].active;
    return n;
}

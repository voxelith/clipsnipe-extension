"""Cmajor toolchain: source -> C++ -> a native library with gradients.

Cmajor's own compiler does the parsing, checking and C++ generation. We compile
that C++ twice, once as is and once with dual numbers in place of floats (see
native/dual.h), so there is a single source of truth for the DSP.
"""
import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
NATIVE = HERE / "native"
CACHE = Path(os.environ.get("GRADSYNTH_CACHE", Path.home() / ".cache" / "gradsynth"))
CMAJOR_COMMIT = "9cac3f4"
EXE = ".exe" if os.name == "nt" else ""
LIB = {"nt": ".dll"}.get(os.name, ".dylib" if sys.platform == "darwin" else ".so")
THREADS = int(os.environ.get("GRADSYNTH_THREADS", os.cpu_count() or 4))

FLAGS = ["-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math", "-ffp-contract=fast",
         "-fno-signed-zeros", "-fassociative-math", "-freciprocal-math",
         *(["-mprefer-vector-width=512"] if platform.machine().lower() in ("x86_64", "amd64") else [])]


class CmajorError(ValueError):
    """A problem in Cmajor code, worded by the Cmajor compiler."""


def cxx():
    """A C++ compiler: $CXX, clang++, g++, or the one in `pip install ziglang`."""
    if os.environ.get("CXX"):
        return os.environ["CXX"].split()
    for c in ("clang++", "g++"):
        if shutil.which(c) and os.name != "nt":
            return [c]
    try:
        import ziglang  # noqa: F401
        return [sys.executable, "-m", "ziglang", "c++"]
    except ImportError:
        raise RuntimeError("no C++ compiler found; run: pip install ziglang") from None


def _run(cmd, **kw):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)


def codegen_tool():
    return CACHE / "bin" / f"cmajcpp{EXE}"


def setup(source=None, log=print):
    """Builds the small code generator in native/cmajcpp.cpp from Cmajor's source."""
    from concurrent.futures import ThreadPoolExecutor
    src = Path(source) if source else CACHE / "cmajor"
    if not (src / "modules").exists():
        log("Fetching Cmajor source...")
        for r in ([["git", "clone", "-q", "https://github.com/cmajor-lang/cmajor", src],
                   ["git", "-C", src, "checkout", "-q", CMAJOR_COMMIT]]):
            p = _run(r)
            if p.returncode:
                raise RuntimeError(p.stderr)
    if not (src / "include/choc/choc").exists():
        # The submodule URLs use SSH, which needs a GitHub key; fetch CHOC over HTTPS instead.
        commit = _run(["git", "-C", src, "ls-tree", "HEAD", "include/choc"]).stdout.split()[2]
        choc = src / "include/choc"
        for r in (["git", "clone", "-q", "https://github.com/Tracktion/choc", choc], ["git", "-C", choc, "checkout", "-q", commit]):
            p = _run(r)
            if p.returncode:
                raise RuntimeError(p.stderr)
    out = codegen_tool()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Cmajor zips its headers into this file for JIT use, which we never need.
        (tmp / "cmaj_EmbeddedIncludeFolder.h").write_text("static const unsigned char cmajorIncludeFolderZip[1] = {};\n")
        flags = ["-std=c++17", "-O1", "-w", f"-I{tmp}", f"-I{src}/include", f"-I{src}/include/choc", f"-I{src}/3rdParty",
                 f"-I{src}/modules/compiler/src/AST", "-DCMAJ_VERSION=\"src\"", "-DCHOC_ASSERT(x)=",
                 "-DCMAJ_ENABLE_PERFORMER_LLVM=0", "-DCMAJ_ENABLE_PERFORMER_WEBVIEW=0", "-DCMAJ_ENABLE_PERFORMER_CPP=1",
                 "-DCMAJ_ENABLE_CODEGEN_CPP=1", "-DCMAJ_ENABLE_CODEGEN_LLVM_WASM=0",
                 "-include", src / "modules/compiler/include/cmaj_ErrorHandling.h"]
        files = [*(src / "modules/compiler/src").rglob("*.cpp"), NATIVE / "cmajcpp.cpp"]
        log(f"Compiling {len(files)} files, about a minute...")

        def build(f):
            p = _run([*cxx(), *flags, "-c", f, "-o", tmp / f"{f.stem}.o"])
            if p.returncode:
                raise RuntimeError(f"{f.name}: {p.stderr[-3000:]}")
        with ThreadPoolExecutor(THREADS) as pool:
            list(pool.map(build, files))
        libs = ["-ldl", "-lpthread"] if sys.platform.startswith("linux") else []
        p = _run([*cxx(), *[tmp / f"{f.stem}.o" for f in files], "-o", out, *libs])
        if p.returncode:
            raise RuntimeError(p.stderr[-3000:])
    log(f"Built {out}")


def generate(source):
    """C++ for a Cmajor program, plus the JSON description of its endpoints."""
    tool = codegen_tool()
    if not tool.exists():
        raise RuntimeError("the Cmajor code generator is not built yet; run: python -m gradsynth setup")
    key = hashlib.sha256((source + str(tool.stat().st_mtime_ns)).encode()).hexdigest()[:24]
    cached = CACHE / "cpp" / f"{key}.cpp"
    if not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "patch.cmajor", Path(tmp) / "out.cpp"
            src.write_text(source, encoding="utf-8")
            p = _run([tool, dst, src])
            if p.returncode:
                raise CmajorError(p.stderr.replace(str(src), "").replace("\n:", "\nline ").lstrip(":").strip() or "Cmajor compiler failed")
            part = cached.with_suffix(f".{os.getpid()}.{threading.get_ident()}")
            shutil.copy(dst, part)
            os.replace(part, cached)
    cpp = cached.read_text(encoding="utf-8")
    block = re.search(r"programDetailsJSON =\s*((?:\"(?:[^\"\\]|\\.)*\"\s*)+);", cpp).group(1)
    text = "".join(json.loads(s) for s in re.findall(r"\"(?:[^\"\\]|\\.)*\"", block))
    return cpp, json.loads(text)


_MATH = "abs|min|max|fmod|remainder|floor|ceil|rint|sqrt|pow|exp|log|log10|sin|cos|tan|sinh|cosh|tanh|asinh|acosh|atanh|asin|acos|atan|atan2|isnan|isinf"

_BINARY = ("add", "subtract", "multiply", "modulo", "addModulo2Pi", "min", "max", "wrap", "fmod", "remainder", "pow", "atan2")


def _dual(cpp):
    """The same class with float and double replaced by dual numbers."""
    at = cpp.index("struct intrinsics")
    head, body = cpp[:at], cpp[at:]
    # Bit-level reinterpretation has no derivative; act on the plain value.
    body = re.sub(r"static int32_t reinterpretFloatToInt \(float.*", "static int32_t reinterpretFloatToInt (float a) { auto x = a.v; int32_t i; memcpy (&i, &x, 4); return i; }", body)
    body = re.sub(r"static int64_t reinterpretFloatToInt \(double.*", "static int64_t reinterpretFloatToInt (double a) { auto x = a.v; int64_t i; memcpy (&i, &x, 8); return i; }", body)
    body = re.sub(r"static float   reinterpretIntToFloat.*", "static float reinterpretIntToFloat (int32_t a) { decltype (float().v) f; memcpy (&f, &a, 4); return f; }", body)
    body = re.sub(r"static double  reinterpretIntToFloat.*", "static double reinterpretIntToFloat (int64_t a) { decltype (double().v) f; memcpy (&f, &a, 8); return f; }", body)
    body = re.sub(r"constexpr (T|auto|void|Vector)\b", r"\1", body)
    body = body.replace("void initialise (int32_t sessionID, double frequency)", "void initialise (int32_t sessionID, @double frequency)")
    # Infinity and NaN constants stay plain.
    body = re.sub(r"static constexpr (?:float|double)\s+_.*", lambda m: re.sub(r"\b(float|double)\b", r"@\1", m[0]), body)
    body = re.sub(rf"std::(?!min|max)({_MATH}) \(", r"ad::\1 (", body)
    body = re.sub(r"static constexpr (?=float g_|double g_|Array<|Vector<)", "static inline const ", body)
    body = re.sub(r"(?<!@)\bfloat\b", "ad::Float", body)
    body = re.sub(r"(?<!@)\bdouble\b", "ad::Double", body)
    # Literals stay plain, so intrinsics also have to accept a dual next to a number.
    mixed = "".join(f"""
    template <typename A, typename B, typename = std::enable_if_t<! std::is_same_v<A, B>>>
    static auto {f} (A a, B b) {{ using C = std::common_type_t<A, B>; return {f}<C> (C (a), C (b)); }}""" for f in _BINARY)
    mixed += """
    template <typename A, typename B, typename D, typename = std::enable_if_t<! (std::is_same_v<A, B> && std::is_same_v<B, D>)>>
    static auto clamp (A a, B b, D c) { using C = std::common_type_t<A, B, D>; return clamp<C> (C (a), C (b), C (c)); }
    template <typename A, typename B, typename = std::enable_if_t<! std::is_same_v<A, B>>>
    static auto select (bool c, A a, B b) { using C = std::common_type_t<A, B>; return select<C> (c, C (a), C (b)); }"""
    body = body.replace("{", "{" + mixed, 1)
    return head + body.replace("@", "")


def _double(cpp):
    """The same class in 64-bit, as a reference to check gradients against."""
    cpp = re.sub(r"static (int32_t reinterpretFloatToInt \(float|float   reinterpretIntToFloat).*", "", cpp)
    cpp = re.sub(r"\b(\d+\.\d*(?:e[-+]?\d+)?)f\b", r"\1", cpp)
    return re.sub(r"\bfloat\b", "double", cpp)


def _wrap(source, params, precise=False, live=False):
    """C++ for a patch plus the glue that sets its parameters: (text, parameter count)."""
    cpp, _ = generate(source)
    cpp = cpp[cpp.index("struct Synth"):]
    # Our parameters hold still during a render, but the graph code recopies them
    # every sample, which dominates the cost of large tables. Copy on the first frame only.
    cpp = re.sub(r"^(\s*)(_state\.[\w.]+ = _state\._v_p\d+;)$", r"\1if (settling) \2", cpp, flags=re.M)
    cpp = cpp.replace("int32_t initSessionID;", "int32_t initSessionID;\n    bool settling = true;", 1)
    sets, k = [], 0
    for name, size, kind in params:
        if size is None:
            value = f"p[{k}]" if kind == "float" else f"static_cast<{'int32_t' if kind == 'int' else 'bool'}> (static_cast<float> (p[{k}]) + 0.5f)"
            sets.append(f"{{ auto v = {value}; s._setValue_{name} (s.cmajState, v, 0); }}")
        else:
            sets.append(f"{{ typename std::decay_t<decltype (s.cmajState._v_{name})> v; for (int i = 0; i < {size}; ++i) v[i] = p[{k} + i]; s._setValue_{name} (s.cmajState, v, 0); }}")
        k += size or 1
    # A patch where nothing listens to pitch or trigger has no such endpoint.
    pitch = "{ std::decay_t<decltype (*p)> v (pitch); s._setValue_pitch (s.cmajState, v, 0); }" if "_setValue_pitch (" in cpp else ""
    event = re.search(r"void (_sendEvent_trigger\w*) \((.*)\) noexcept", cpp)
    hit = f"{{ V v (velocity); s.{event.group(1)} (s.cmajState, v); }}" if event else ""
    duals = [] if live else ["namespace dual {", _dual(cpp), "}"]
    text = "\n".join([
        "#include <array>", "#include <cstring>", "#include <stdexcept>", "#include <string>", "#include <string_view>",
        *([] if live else ['#include "dual.h"']), f"#define NUM_PARAMS {k}",
        "namespace plain {", _double(cpp) if precise else cpp, "}", *duals,
        "template <typename S, typename P> static void applyParams (S& s, const P* p, float pitch) { (void) p; (void) pitch;",
        *sets, pitch, "}",
        "template <typename S> static void strike (S& s, float velocity) { using V = std::decay_t<decltype (s.cmajIO.out.elements[0])>; (void) sizeof (V);",
        hit, "}", f'#include "{"live" if live else "host"}.h"'])
    return text, k


def live(source, params):
    """A patch as a WebAssembly module that plays it in real time (see native/live.h)."""
    try:
        import ziglang  # noqa: F401
    except ImportError:
        raise RuntimeError("playing in real time needs the WebAssembly compiler; run: pip install ziglang") from None
    text, _ = _wrap(source, params, live=True)
    key = hashlib.sha256((text + (NATIVE / "live.h").read_text()).encode()).hexdigest()[:24]
    wasm = CACHE / "live" / f"{key}.wasm"
    if not wasm.exists():
        wasm.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "live.cpp", Path(tmp) / "live.wasm"
            # There are no exceptions in the audio thread; the ones here only guard misuse of the generated API.
            src.write_text(re.sub(r"throw std::runtime_error \(.*\);", "__builtin_trap();", text), encoding="utf-8")
            p = _run([sys.executable, "-m", "ziglang", "c++", "-target", "wasm32-wasi", "-mexec-model=reactor", "-std=c++17", "-O3", "-msimd128",
                      "-ffast-math", "-fno-finite-math-only", "-fno-exceptions", "-fno-rtti", "-w", "-s", f"-I{NATIVE}", src, "-o", dst,
                      *(f"-Wl,--export={f}" for f in ("parameters", "start", "update", "hit", "silence", "process", "ringing"))])
            if p.returncode:
                raise RuntimeError("compiling for WebAssembly failed:\n" + p.stderr[:4000])
            part = wasm.with_suffix(f".{os.getpid()}.{threading.get_ident()}")
            shutil.copy(dst, part)
            os.replace(part, wasm)
    return wasm.read_bytes()


class Library:
    """A compiled patch. Parameters are flattened in declaration order."""

    _cache, _lock = {}, threading.Lock()

    def __new__(cls, source, params, precise=False):
        """params: [(endpoint name, size or None, "float" | "int" | "bool")]
        precise: `render` works in 64-bit internally"""
        key = (source, tuple(params), precise)
        with cls._lock:
            if key not in cls._cache:
                self = super().__new__(cls)
                self._build(source, params, precise)
                if len(cls._cache) > 64:
                    cls._cache.pop(next(iter(cls._cache)))
                cls._cache[key] = self
            return cls._cache[key]

    def _build(self, source, params, precise):
        text, k = _wrap(source, params, precise)
        stamp = "".join((NATIVE / f).read_text() for f in ("dual.h", "host.h"))
        key = hashlib.sha256((text + stamp + platform.machine() + platform.node() + str(cxx()) + str(FLAGS)).encode()).hexdigest()[:24]
        lib = CACHE / "lib" / f"{key}{LIB}"
        if not lib.exists():
            lib.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory() as tmp:
                src, dst = Path(tmp) / "synth.cpp", Path(tmp) / f"synth{LIB}"
                src.write_text(text, encoding="utf-8")
                p = _run([*cxx(), "-std=c++17", *FLAGS, "-w", "-shared", *([] if os.name == "nt" else ["-fPIC"]), f"-I{NATIVE}", src, "-o", dst,
                          *(["-lpthread"] if sys.platform.startswith("linux") else [])])
                if p.returncode:
                    raise RuntimeError("compiling the generated C++ failed:\n" + p.stderr[:4000])
                part = lib.with_suffix(f".{os.getpid()}{LIB}")
                shutil.copy(dst, part)
                os.replace(part, lib)
        self.lib = ctypes.CDLL(str(lib))
        f, i, d = ctypes.c_float, ctypes.c_int, ctypes.c_double
        fp = np.ctypeslib.ndpointer(np.float32, flags="C")
        ip = np.ctypeslib.ndpointer(np.int32, flags="C")
        self.lib.render.argtypes = [fp, i, i, d, f, f, i, i, fp]
        self.lib.pullback.argtypes = [fp, fp, i, i, d, f, f, i, ip, i, i, fp]
        self.lib.render.restype = self.lib.pullback.restype = None
        self.size = k

    def render(self, params, frames, sr, velocity=1., pitch=1., seed=1):
        """params [batch, size] -> audio [batch, frames]"""
        params = np.ascontiguousarray(params, np.float32)
        assert params.ndim == 2 and params.shape[1] == self.size
        out = np.empty((len(params), frames), np.float32)
        self.lib.render(params, len(params), frames, sr, velocity, pitch, seed, THREADS, out)
        return out

    def pullback(self, params, adjoint, sr, which, velocity=1., pitch=1., seed=1):
        """Gradient [batch, len(which)] of a loss whose dLoss/dAudio is `adjoint`."""
        params = np.ascontiguousarray(params, np.float32)
        adjoint = np.ascontiguousarray(adjoint, np.float32)
        which = np.ascontiguousarray(which, np.int32)
        assert params.shape[1] == self.size and len(adjoint) == len(params) and (which < self.size).all()
        out = np.zeros((len(params), len(which)), np.float32)
        self.lib.pullback(params, adjoint, len(params), adjoint.shape[1], sr, velocity, pitch, seed,
                          which, len(which), THREADS, out)
        return out

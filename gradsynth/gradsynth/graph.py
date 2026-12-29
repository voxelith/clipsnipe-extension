"""Turns a JSON patch into one Cmajor program and a differentiable renderer.

Patch: {"nodes": [{"id", "type", "x", "y", "params": {name: value}, "lock": [names], "code"?}],
        "edges": [{"from": id, "output"?: name, "to": id, "port": name, "amount"?: float}]}

A module is one Cmajor processor. Its endpoints decide what appears on the node:

    input value  float x    [[ min, max, init ]]   a knob
    input value  float<N> x [[ min, max, init ]]   a row of bars
    input stream float x    [[ min, max, init ]]   a knob other nodes can modulate
    input stream float x                           a signal input
    input event  float trigger                     wired up for you: velocity on each hit
    input value  float pitch                       wired up for you: played note / root note

Extra annotations: `log: true` for a logarithmic range, `phase: true` for anything
that changes a frequency or delay (see fit.py), and `learn: "..."` to seed it from
an analysis of the target.
"""
import copy
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .cmajor import CmajorError, Library, generate, live

MODULES = Path(__file__).with_name("modules")
RESERVED = {"trigger", "pitch"}


class PatchError(ValueError):
    pass


@dataclass(frozen=True)
class P:
    """A bounded parameter. The optimizer sees an unbounded u; the sigmoid keeps it in range."""
    lo: float
    hi: float
    init: object
    log: bool = False
    phase: bool = False
    mod: bool = False
    size: int = None
    kind: str = "float"
    name: str = ""
    unit: str = ""
    learn: str = ""
    needs: str = ""  # an input port; without a cable there, the parameter does nothing

    def to_value(self, u):
        x = torch.sigmoid(u)
        return self.lo * torch.exp(x * math.log(self.hi / self.lo)) if self.log else self.lo + (self.hi - self.lo) * x

    def from_value(self, v):
        v = torch.as_tensor(v, dtype=torch.float32)
        x = torch.log(v.clamp(min=self.lo) / self.lo) / math.log(self.hi / self.lo) if self.log else (v - self.lo) / (self.hi - self.lo)
        return torch.logit(x.clamp(0.001, 0.999))


def _amount(p):
    """Modulation depth: octaves for log parameters, fraction of the range for linear ones."""
    r = 6. if p.log else 1.
    return P(-r, r, 0., phase=p.phase, name="amount")


@dataclass(frozen=True)
class Module:
    type: str
    family: str
    help: str
    source: str
    processor: str
    inputs: tuple
    outputs: tuple
    params: dict
    trigger: bool
    pitch: bool


def _describe(type, source, family, help):
    # Connecting an array inside a Cmajor graph broadcasts its elements one at a time,
    # leaving every slot holding the last one. Vectors connect whole, and index the same.
    source = re.sub(r"(input\s+value\s+float)\s*\[\s*(\d+)\s*\]", r"\1<\2>", source)
    _, info = generate(source)
    inputs, outputs, params, trigger, pitch = [], [], {}, False, False
    for e in info["inputs"]:
        name, kind, t, a = e["endpointID"], e["endpointType"], e["dataType"], e.get("annotation", {})
        if name in RESERVED:
            want = ("event", "float32") if name == "trigger" else ("value", "float32")
            if (kind, (t[0] if isinstance(t, list) else t)["type"]) != want:
                raise PatchError(f"{type}: `{name}` must be `input {want[0]} float {name}`")
            trigger, pitch = trigger or name == "trigger", pitch or name == "pitch"
            continue
        if kind == "event":
            raise PatchError(f"{type}: event input `{name}` is not supported; only `trigger` is")
        size = t.get("size") if t["type"] == "vector" else None
        base = t["element"]["type"] if size else t["type"]
        scalar = {"float32": "float", "float64": "float64", "int32": "int", "bool": "bool"}.get(base)
        if scalar is None or (size and scalar != "float") or (kind == "stream" and (size or scalar != "float")):
            raise PatchError(f"{type}: input `{name}` has an unsupported type; use float, or float<N> for values")
        if kind == "stream" and "min" not in a:
            inputs.append(name)
            continue
        if scalar == "bool":
            a = {"min": 0, "max": 1, "init": 0, **a}
        lo, hi = a.get("min", 0), a.get("max", 1)
        if not lo < hi:
            raise PatchError(f"{type}: `{name}` needs min < max")
        log = bool(a.get("log"))
        if log and lo <= 0:
            raise PatchError(f"{type}: `{name}` is logarithmic, so min must be above 0")
        init = float(a.get("init", lo if not log else math.sqrt(lo * hi)))
        clip = lambda v: min(max(v, lo), hi)
        params[name] = P(float(lo), float(hi), [clip(init * a.get("spacing", 1) ** i) for i in range(size)] if size else clip(init),
                         log, bool(a.get("phase")), kind == "stream", size, "float" if scalar == "float64" else scalar,
                         str(a.get("name", name)), str(a.get("unit", "")), str(a.get("learn", "")), str(a.get("needs", "")))
    for e in info["outputs"]:
        if e["endpointType"] != "stream" or e["dataType"]["type"] != "float32":
            raise PatchError(f"{type}: output `{e['endpointID']}` must be `output stream float`; nodes are mono")
        outputs.append(e["endpointID"])
    if not outputs:
        raise PatchError(f"{type}: needs at least one `output stream float`")
    return Module(type, family, help, source, info["mainProcessor"], tuple(inputs), tuple(outputs), params, trigger, pitch)


_registry, _customs, _lock = {}, {}, threading.Lock()


def builtin():
    """{type: Module} for every file in modules/."""
    with _lock:
        if not _registry:
            for f in sorted(MODULES.glob("*.cmajor")):
                src = f.read_text(encoding="utf-8")
                head = re.match(r"// family: (\w+)\n// (.*)\n", src)
                _registry[f.stem] = _describe(f.stem, src, head[1], head[2])
        return _registry


def custom(code):
    """The Module for a custom node's Cmajor code."""
    if code not in _customs:
        if len(_customs) > 200:
            _customs.clear()
        _customs[code] = _describe("Custom", code, "custom", "Your own Cmajor code")
    return _customs[code]


CUSTOM_TEMPLATE = """// Any Cmajor processor works here. Its endpoints become the node's knobs and ports.
processor RingBell
{
    input event float trigger;     // velocity, on each hit
    input value float pitch;       // played note / root note
    input stream float in;         // a signal input

    input value  float freq  [[ name: "Frequency", min: 40, max: 8000, init: 700, log: true, unit: "Hz", phase: true ]];
    input stream float depth [[ name: "Ring depth", min: 0, max: 1, init: 0.7 ]];   // stream = can be modulated
    input value  float decay [[ name: "Decay", min: 0.02, max: 10, init: 1.5, log: true, unit: "s" ]];

    output stream float out;

    float env, phase;

    event trigger (float velocity)  { env = velocity; phase = 0; }

    void main()
    {
        loop
        {
            let carrier = sin (float (twoPi) * phase);
            let ring = 1.0f - depth + depth * sin (float (twoPi) * phase * 2.76f);
            out <- in * ring + env * carrier * ring * 0.5f;

            phase += freq * pitch * float (processor.period);
            env *= exp (-6.9078f / (decay * float (processor.frequency)));
            advance();
        }
    }
}
"""

GLUE = """
/// Applies modulation to a knob: octaves on logarithmic ranges, fractions of the range otherwise.
processor Mod (float lo, float hi, bool isLog)
{
    input value float base;
    input stream float in;
    output stream float out;
    void main() { loop { out <- clamp (isLog ? base * exp (0.6931472f * in) : base + in * (hi - lo), lo, hi); advance(); } }
}

processor Scale
{
    input value float amount;
    input stream float in;
    output stream float out;
    void main() { loop { out <- in * amount; advance(); } }
}
"""


def _num(x):
    return f"{float(x):.9g}" + ("" if any(c in f"{float(x):.9g}" for c in ".e") else ".0") + "f"


class Graph:
    def __init__(self, patch):
        self.patch = copy.deepcopy(patch)
        self.nodes, self.modules = {}, {}
        for n in self.patch["nodes"]:
            if n["id"] in self.nodes:
                raise PatchError(f"duplicate node id {n['id']!r}")
            if n["type"] == "Custom":
                try:
                    m = custom(n.get("code") or CUSTOM_TEMPLATE)
                except CmajorError as e:
                    raise PatchError(f"{n['id']}: {e}") from None
            elif n["type"] in builtin():
                m = builtin()[n["type"]]
            else:
                raise PatchError(f"unknown node type {n['type']!r}")
            self.nodes[n["id"]], self.modules[n["id"]] = n, m
        self.incoming = {i: {} for i in self.nodes}
        for k, e in enumerate(self.patch.setdefault("edges", [])):
            for end in (e["from"], e["to"]):
                if end not in self.nodes:
                    raise PatchError(f"edge refers to missing node {end!r}")
            m = self.modules[e["to"]]
            if e["port"] not in m.inputs and not (e["port"] in m.params and m.params[e["port"]].mod):
                raise PatchError(f"{e['to']} ({m.type}) has no input {e['port']!r}")
            if e.get("output", self.modules[e["from"]].outputs[0]) not in self.modules[e["from"]].outputs:
                raise PatchError(f"{e['from']} has no output {e['output']!r}")
            self.incoming[e["to"]].setdefault(e["port"], []).append((k, e))
        outs = [i for i, n in self.nodes.items() if n["type"] == "Out"]
        if len(outs) != 1:
            raise PatchError("a patch needs exactly one Out node")
        self.out = outs[0]
        self.order = self._sort()
        # Everything reachable from Out, in the order the native code takes it.
        self.spec = {}
        for i in self.order:
            for name, p in self.modules[i].params.items():
                self.spec[f"{i}.{name}"] = p
            for port, edges in self.incoming[i].items():
                if port in self.modules[i].params:
                    for k, _ in edges:
                        self.spec[f"edge.{k}"] = _amount(self.modules[i].params[port])
        self.offset, at = {}, 0
        for key, p in self.spec.items():
            self.offset[key] = at
            at += p.size or 1
        self.size = at
        self._library = None

    def _sort(self):
        order, state = [], {}

        def visit(i):
            if state.get(i) == 1:
                raise PatchError(f"feedback loop through {i!r}; patches must be acyclic")
            if i in state:
                return
            state[i] = 1
            for edges in self.incoming[i].values():
                for _, e in edges:
                    visit(e["from"])
            state[i] = 2
            order.append(i)
        visit(self.out)
        return order

    # ---- Cmajor

    def source(self, export=None):
        """The patch as Cmajor. With `export`, a playable MIDI instrument whose
        knobs start at the patch's current values, instead of the training version."""
        used, customs, parts = [], [], []
        ref, var = {}, {i: f"n{k}_{re.sub(r'[^A-Za-z0-9]', '_', i)}" for k, i in enumerate(self.order)}
        for i in self.order:
            m = self.modules[i]
            if m.type == "Custom":
                space = f"custom{len(customs)}"
                body = re.sub(r"\[\[\s*main\s*\]\]", "", m.source)
                customs.append(f"namespace {space}\n{{\n{body}\n}}")
                ref[i] = f"{space}::{m.processor}"
            else:
                if m not in used:
                    used.append(m)
                ref[i] = f"modules::{m.processor}"
        parts += ["namespace modules\n{" + GLUE + "\n".join(m.source for m in used) + "\n}", *customs]

        nodes, wires, ends, fixed = [], [], [], []
        here = {k: self.current(k) for k in self.spec} if export else {}

        def param(key):
            p, at = self.spec[key], self.offset[key]
            type = f"{p.kind}<{p.size}>" if p.size else p.kind
            if export and (p.size or key.startswith("edge.")):
                # Hosts only take scalar parameters, so learned tables and depths are baked in.
                v = f"({', '.join(map(_num, here[key]))})" if p.size else _num(here[key])
                fixed.append(f"processor Fixed{at} {{ output value {type} out; void main() {{ out <- {v}; loop advance(); }} }}")
                nodes.append(f"node f{at} = Fixed{at};")
                return f"f{at}.out"
            note = ""
            if export:
                i = re.sub(r"[^\w ]", "_", key.rsplit(".", 1)[0])
                lit = {"float": _num, "int": lambda x: str(round(x)), "bool": lambda x: str(x > 0.5).lower()}[p.kind]
                bounds = "" if p.kind == "bool" else f"min: {lit(p.lo)}, max: {lit(p.hi)}, "
                note = f" [[ name: \"{i} {p.name}\", {bounds}init: {lit(here[key])}{f', unit: {chr(34)}{p.unit}{chr(34)}' if p.unit else ''}, group: \"{i}\" ]]".replace("\\", "")
            ends.append(f"input value {type} p{at}{note};")
            return f"p{at}"

        for i in self.order:
            m, v = self.modules[i], var[i]
            nodes.append(f"node {v} = {ref[i]};")
            if m.trigger:
                wires.append(f"{'hit.trigger' if export else 'trigger'} -> {v}.trigger")
            if m.pitch:
                wires.append(f"{'hit.pitch' if export else 'pitch'} -> {v}.pitch")
            for port, edges in self.incoming[i].items():
                if port in m.inputs:
                    wires += [f"{var[e['from']]}.{e.get('output', self.modules[e['from']].outputs[0])} -> {v}.{port}" for _, e in edges]
            for name, p in m.params.items():
                key, edges = f"{i}.{name}", self.incoming[i].get(name, [])
                src = param(key)
                if not edges:
                    wires.append(f"{src} -> {v}.{name}")
                    continue
                mod = f"m{self.offset[key]}"
                nodes.append(f"node {mod} = modules::Mod ({_num(p.lo)}, {_num(p.hi)}, {str(p.log).lower()});")
                wires += [f"{src} -> {mod}.base", f"{mod}.out -> {v}.{name}"]
                for k, e in edges:
                    nodes.append(f"node s{k} = modules::Scale;")
                    wires += [f"{param(f'edge.{k}')} -> s{k}.amount",
                              f"{var[e['from']]}.{e.get('output', self.modules[e['from']].outputs[0])} -> s{k}.in", f"s{k}.out -> {mod}.in"]
        wires.append(f"{var[self.out]}.out -> out")
        if export:
            fixed.append(f"""/// Each note-on is a hit; {export.get('root', 60)} plays the patch at its own pitch.
processor NoteIn
{{
    input event std::midi::Message midi;
    output event float trigger;
    output value float pitch;
    float ratio = 1.0f;

    event midi (std::midi::Message m)
    {{
        if (m.isNoteOn())
        {{
            ratio = pow (2.0f, float (m.getNoteNumber() - {export.get('root', 60)}) / 12.0f);
            trigger <- m.getFloatVelocity();
        }}
    }}

    void main() {{ loop {{ pitch <- ratio; advance(); }} }}
}}""")
            nodes.insert(0, "node hit = NoteIn;")
            wires.insert(0, "midiIn -> hit.midi")
            ends.insert(0, "input event std::midi::Message midiIn;")
        else:
            ends[:0] = ["input event float trigger;", "input value float pitch;"]
        name = export["name"] if export else "Patch"
        body = "\n    ".join([*ends, "output stream float out;", "", *nodes, "", *(f"connection {w};" for w in wires)])
        return "\n\n".join([*parts, *fixed, f"graph {name} [[ main ]]\n{{\n    {body}\n}}\n"])

    @property
    def library(self):
        if self._library is None:
            self._library = self._build()
        return self._library

    def _build(self, precise=False):
        return Library(self.source(), self._endpoints(), precise)

    def _endpoints(self):
        return [(f"p{self.offset[k]}", p.size, p.kind) for k, p in self.spec.items()]

    def live(self):
        """WebAssembly that plays this patch in real time."""
        return live(self.source(), self._endpoints())

    # ---- parameters

    def locked(self, key):
        i, name = key.rsplit(".", 1)
        if i == "edge":
            return bool(self.patch["edges"][int(name)].get("lock"))
        p = self.spec[key]
        return name in self.nodes[i].get("lock", []) or p.kind != "float" or bool(p.needs and p.needs not in self.incoming[i])

    def current(self, key):
        i, name = key.rsplit(".", 1)
        p = self.spec[key]
        v = self.patch["edges"][int(name)].get("amount", 0.) if i == "edge" else self.nodes[i].get("params", {}).get(name, p.init)
        if (len(v) if isinstance(v, (list, tuple)) else None) != p.size:
            raise PatchError(f"{key}: expected {f'{p.size} numbers' if p.size else 'one number'}")
        a = np.asarray(v, float)
        if not np.isfinite(a).all():
            raise PatchError(f"{key}: not a finite number")
        a = a.clip(p.lo, p.hi)
        return a.tolist() if p.size else float(a)

    def initial(self):
        """{key: [1] or [1, size]} unconstrained parameters at the patch's values."""
        return {k: p.from_value(self.current(k))[None] for k, p in self.spec.items()}

    def flatten(self, u):
        """Unconstrained parameters -> the native library's [batch, size] matrix."""
        batch = len(next(iter(u.values())))
        return torch.cat([(p.to_value(u[k]) if p.kind == "float" else torch.full_like(u[k], round(self.current(k)))).reshape(batch, -1)
                          for k, p in self.spec.items()], 1)

    def values(self):
        return np.array([x for k in self.spec for x in np.atleast_1d(self.current(k))], np.float32)[None]

    def to_patch(self, u, index=0):
        """The patch with candidate `index`'s values written back in."""
        patch = copy.deepcopy(self.patch)
        nodes = {n["id"]: n for n in patch["nodes"]}
        for key, p in self.spec.items():
            if self.locked(key):
                continue
            i, name = key.rsplit(".", 1)
            v = [float(f"{x:.6g}") for x in p.to_value(u[key][index].detach()).reshape(-1).tolist()]
            v = v if p.size else v[0]
            if i == "edge":
                patch["edges"][int(name)]["amount"] = v
            else:
                nodes[i].setdefault("params", {})[name] = v
        return patch


def render_patch(patch, seconds, sr=44100, semitones=0., velocity=1., seed=1):
    g = Graph(patch)
    return torch.from_numpy(g.library.render(g.values(), int(seconds * sr), sr, velocity, 2 ** (semitones / 12), seed)[0])


def export_patch(patch, folder, name="Learned Hit", root=60):
    """Writes a standard Cmajor patch: open it in the Cmajor plugin, or feed it to
    `cmaj generate` to build a VST3, AU or CLAP."""
    import json
    ident = re.sub(r"\W+", "", name.title()) or "Patch"
    ident = ident if ident[0].isalpha() else f"P{ident}"
    source = Graph(patch).source({"name": ident, "root": root})
    generate(source)  # never write out something that does not compile
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{ident}.cmajor").write_text(source, encoding="utf-8")
    manifest = {"CmajorVersion": 1, "ID": f"dev.gradsynth.{ident.lower()}", "version": "1.0", "name": name,
                "description": "Percussion learned with gradsynth", "category": "generator", "manufacturer": "gradsynth",
                "isInstrument": True, "source": f"{ident}.cmajor"}
    (folder / f"{ident}.cmajorpatch").write_text(json.dumps(manifest, indent=2))
    return folder / f"{ident}.cmajorpatch"

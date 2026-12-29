"""Hosts VST3 and Audio Unit instruments, to use as sounds to learn from.

Plugins crash, hang and insist on owning the main thread, so each runs in its own
process and is driven by one JSON message per line.
"""
import base64
import contextlib
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

# Knobs no one wants randomised, including the 2000-odd MIDI CC stand-ins some hosts see.
DULL = re.compile(r"bypass|midi_?cc|^cc_?\d|program|^master|volume|^gain$|output|preset|polyphony|voices|pitch_?bend|tuning", re.I)


class PluginError(ValueError):
    pass


class Plugin:
    """Client side: a plugin living in a child process."""

    def __init__(self, path, name=None, timeout=90):
        path = Path(path).expanduser()
        if not path.exists():
            raise PluginError(f"no plugin at {path}")
        if path.suffix.lower() not in (".vst3", ".component"):
            raise PluginError("only .vst3 and .component (Audio Unit) plugins can be hosted; VST2 and CLAP cannot")
        self._lock, self._lines = threading.Lock(), queue.Queue()
        self._p = subprocess.Popen([sys.executable, "-m", "gradsynth.plugin"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   text=True, encoding="utf-8", cwd=Path(__file__).parent.parent)
        threading.Thread(target=self._read, daemon=True).start()
        self.path = str(path)
        self.info = self.call("load", timeout, path=str(path), name=name)

    def _read(self):
        for line in self._p.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def call(self, cmd, timeout=60, **args):
        with self._lock:
            try:
                self._p.stdin.write(json.dumps({"cmd": cmd, **args}) + "\n")
                self._p.stdin.flush()
                line = self._lines.get(timeout=timeout)
            except queue.Empty:
                self.close()
                raise PluginError(f"the plugin did not answer within {timeout} s, so it was stopped") from None
            except OSError:
                line = None
            if line is None:
                raise PluginError("the plugin crashed")
            r = json.loads(line)
            if "error" in r:
                raise PluginError(r["error"])
            return r["ok"]

    def close(self):
        with contextlib.suppress(Exception):
            self._p.kill()
            self._p.wait(5)

    def parameters(self):
        return self.call("parameters")

    def set(self, values):
        """values: {name: 0..1}"""
        return self.call("set", values=values)

    def edit(self):
        """Opens the plugin's own window; returns once it is closed."""
        return self.call("edit", timeout=24 * 3600)

    def state(self):
        return self.call("get_state")

    def restore(self, state):
        return self.call("set_state", state=state)

    def load_preset(self, path):
        return self.call("load_preset", path=str(path))

    def render(self, sr, seconds=2.5, note=60, velocity=1., gate=0.5):
        """One hit as a mono tensor at `sr`."""
        import numpy as np
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            f = os.path.join(tmp, "hit.npy")
            self.call("render", timeout=60 + 20 * seconds, file=f, sr=sr, seconds=seconds, note=note, velocity=velocity, gate=gate)
            return torch.from_numpy(np.load(f))


class _Host:
    """Server side, running in the child process."""

    def load(self, path, name=None):
        import pedalboard
        kw = {"plugin_name": name} if name else {}
        self.p = pedalboard.load_plugin(path, initialization_timeout=30.0, **kw)
        if not self.p.is_instrument:
            raise PluginError(f"{self.p.name} is an effect; an instrument is needed")
        self._settle()
        return {"name": self.p.name}

    def _settle(self, seconds=0.6):
        """Sample-based instruments load in the background; give them blocks and time."""
        for _ in range(3):
            self.p([], duration=0.2, sample_rate=44100, reset=False)
            time.sleep(seconds / 3)

    def parameters(self):
        out = []
        for k, p in self.p.parameters.items():
            try:
                out.append(dict(name=k, label=str(p.name), value=float(p.raw_value), text=str(p.string_value),
                                discrete=p.type is not float or p.num_steps < 100, dull=bool(DULL.search(k))))
            except Exception:
                continue  # a parameter that cannot describe itself is no use to us
        return out

    def set(self, values):
        ps = self.p.parameters
        for k, v in values.items():
            if k not in ps:
                raise PluginError(f"no parameter called {k!r}")
            ps[k].raw_value = min(max(float(v), 0.), 1.)

    def edit(self):
        self.p.show_editor()

    def get_state(self):
        return base64.b64encode(bytes(self.p.raw_state)).decode()

    def set_state(self, state):
        self.p.raw_state = base64.b64decode(state)
        self._settle()

    def load_preset(self, path):
        self.p.load_preset(path)
        self._settle()

    def render(self, file, sr, seconds, note, velocity, gate):
        import numpy as np
        v = min(max(round(velocity * 127), 1), 127)
        midi = [(bytes([0x90, note, v]), 0.0), (bytes([0x80, note, 0]), min(gate, seconds * 0.95))]
        x = self.p(midi, duration=seconds, sample_rate=float(sr), num_channels=2, buffer_size=512, reset=True)
        np.save(file, np.asarray(x, np.float32).mean(0))


def _serve():
    # Plugins print to stdout; keep the real one for our own messages.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    host = _Host()
    for line in sys.stdin:
        q = json.loads(line)
        try:
            r = {"ok": getattr(host, {"load", "parameters", "set", "edit", "get_state", "set_state", "load_preset", "render"}
                               .intersection({q.pop("cmd")}).pop())(**q)}
        except Exception as e:
            r = {"error": str(e) or type(e).__name__}
        out.write(json.dumps(r) + "\n")
        out.flush()
    os._exit(0)  # some plugins crash while being torn down


def find_plugins():
    """VST3 and AU instruments and effects in the usual places."""
    home = Path.home()
    places = {"darwin": ["/Library/Audio/Plug-Ins/VST3", home / "Library/Audio/Plug-Ins/VST3", "/Library/Audio/Plug-Ins/Components", home / "Library/Audio/Plug-Ins/Components"],
              "win32": [Path(os.environ.get("COMMONPROGRAMFILES", "C:/Program Files/Common Files")) / "VST3"]}.get(
        sys.platform, [home / ".vst3", "/usr/lib/vst3", "/usr/local/lib/vst3"])
    found = []
    for root in map(Path, places):
        for depth in ("*", "*/*", "*/*/*"):
            found += [str(f) for f in root.glob(depth) if f.suffix.lower() in (".vst3", ".component") and
                      not any(p.suffix.lower() == ".vst3" for p in f.parents)]
    return sorted(set(found), key=lambda f: Path(f).name.lower())


if __name__ == "__main__":
    _serve()

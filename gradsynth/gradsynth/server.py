"""Local web server behind the editor. Standard library only."""
import io
import json
import threading
import traceback
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

from . import dataset, plugin, presets
from .audio import read, write_wav
from .fit import Target, fit
from .graph import CUSTOM_TEMPLATE, Graph, PatchError, builtin, custom, export_patch, render_patch

UI = Path(__file__).with_name("ui.html")
MAX_BODY = 64 << 20
PLAY_SR = 44100


def wav_bytes(x, sr):
    f = io.BytesIO()
    write_wav(f, x, sr)
    return f.getvalue()


def describe(m):
    return dict(family=m.family, help=m.help, inputs=m.inputs, outputs=m.outputs, source=m.source,
                params={k: dict(default=p.init, lo=p.lo, hi=p.hi, log=p.log, mod=p.mod, size=p.size, kind=p.kind,
                                unit=p.unit, name=p.name) for k, p in m.params.items()})


def number(q, key, default, lo, hi, kind=float):
    v = kind(q.get(key, default))
    if not lo <= v <= hi:
        raise ValueError(f"{key} must be between {lo} and {hi}")
    return v


class Job:
    """One long task at a time; starting another cancels the current one."""

    def __init__(self):
        self.lock = threading.Lock()
        self.id, self.state, self.audio, self.sr = 0, {"status": "idle"}, [], PLAY_SR

    def start(self, kind, steps):
        """steps: generator of (state dict, list of audio or None)"""
        with self.lock:
            self.id += 1
            job = self.id
            self.state, self.audio = {"id": job, "kind": kind, "status": "running"}, []
        threading.Thread(target=self._run, args=(job, kind, steps), daemon=True).start()
        return {"id": job}

    def cancel(self):
        with self.lock:
            self.id += 1
            if self.state["status"] == "running":
                self.state = {**self.state, "status": "stopped"}

    def _run(self, job, kind, steps):
        state = {}
        try:
            for state, audio in steps:
                with self.lock:
                    if self.id != job:
                        break
                    if audio is not None:
                        self.audio = audio
                    self.state = {"id": job, "kind": kind, "status": "running", **state}
            else:
                with self.lock:
                    if self.id == job:
                        self.state = {**self.state, "status": "done"}
        except Exception as e:
            if not isinstance(e, ValueError):
                traceback.print_exc()
            with self.lock:
                if self.id == job:
                    self.state = {**self.state, "status": "error", "error": str(e) or type(e).__name__}
        finally:
            steps.close()  # lets a cancelled dataset save what it has


def fit_steps(patch, targets, sr, options, extra=None):
    history = []
    for r in fit(patch, targets, sr, **options):
        history.append([r.step, r.loss])
        yield dict(step=r.step, steps=r.steps, loss=r.loss, start_loss=r.start_loss, population=r.population,
                   patch=r.patch, history=list(history), targets=len(r.audio), **(extra or {})), r.audio


def learn_steps(folder, patch, sr, options):
    history, last = [], None
    for g, k, n, r in dataset.learn(folder, patch, sr, **options):
        history = [] if g != last else history
        last = g
        history.append([r.step, r.loss])
        yield dict(step=r.step, steps=r.steps, loss=r.loss, start_loss=r.start_loss, population=r.population,
                   patch=r.patch, history=list(history), targets=len(r.audio), group=g, index=k, count=n), r.audio
    if last is None:
        yield dict(message="Every group already has a patch."), None


def dataset_steps(plug, folder, options):
    for done, total, message in dataset.generate(plug, folder, **options):
        yield dict(step=done, steps=total, message=message), None


class App:
    def __init__(self, device, sr):
        self.device, self.sr, self.job, self.plugin = device, sr, Job(), None

    def options(self, q):
        return dict(steps=number(q, "steps", 200, 5, 5000, int), population=number(q, "population", 8, 1, 256, int),
                    max_seconds=number(q, "max_seconds", 2, 0.05, 12), warm=bool(q.get("warm", True)), device=str(self.device))

    def plug(self):
        if not self.plugin:
            raise ValueError("load a plugin first")
        return self.plugin

    # Each returns JSON-able data, or (bytes, content type).

    def get_info(self, q):
        return dict(nodes={k: describe(m) for k, m in builtin().items()}, presets={k: presets.get(k) for k in presets.PRESETS},
                    template=CUSTOM_TEMPLATE, device=str(self.device), sr=self.sr)

    def get_job(self, q):
        with self.job.lock:
            return self.job.state

    def get_job_audio(self, q):
        k = int(q.get("k", ["0"])[0])
        if not 0 <= k < len(self.job.audio):
            raise ValueError("no audio yet")
        return wav_bytes(self.job.audio[k], self.sr), "audio/wav"

    def post_render(self, q):
        x = render_patch(q["patch"], number(q, "seconds", 2, 0.01, 20), PLAY_SR, number(q, "semitones", 0, -60, 60), number(q, "velocity", 1, 0, 1))
        if not torch.isfinite(x).all():
            raise ValueError("the patch blew up (NaN or infinity). Check feedback and custom modules.")
        return wav_bytes(x, PLAY_SR), "audio/wav"

    def post_describe(self, q):
        return describe(custom(q["code"]))

    def post_source(self, q):
        return {"source": Graph(q["patch"]).source({"name": "Patch", "root": 60})}

    def post_live(self, q):
        """A JSON line naming the parameters in order, then the WebAssembly."""
        g = Graph(q["patch"])
        return json.dumps([[k, p.size] for k, p in g.spec.items()]).encode() + b"\n" + g.live(), "application/octet-stream"

    def post_export(self, q):
        with TemporaryDirectory() as tmp:
            export_patch(q["patch"], tmp, str(q.get("name") or "Learned Hit")[:60], number(q, "root", 60, 0, 127, int))
            f = io.BytesIO()
            with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
                for p in Path(tmp).iterdir():
                    z.write(p, p.name)
        return f.getvalue(), "application/zip"

    def post_fit(self, q, raw):
        t = q.get("target", {})
        if t.get("folder"):
            targets = dataset.targets(t["folder"], t["group"], self.sr)
        else:
            x = torch.from_numpy(np.frombuffer(raw, "<f4").copy())
            if not len(x):
                raise ValueError("no target sound")
            targets = [Target(x, number(t, "velocity", 1, 0.01, 1))]
        Graph(q["patch"])  # report wiring mistakes now, not from the job
        return self.job.start("fit", fit_steps(q["patch"], targets, self.sr, self.options(q)))

    def post_cancel(self, q):
        self.job.cancel()
        return {}

    def get_plugins(self, q):
        return plugin.find_plugins()

    def post_plugin_load(self, q):
        if self.plugin:
            self.plugin.close()
            self.plugin = None
        self.plugin = plugin.Plugin(q["path"], q.get("name") or None)
        return dict(name=self.plugin.info["name"], parameters=self.plugin.parameters())

    def post_plugin_set(self, q):
        self.plug().set(q["values"])
        return self.plug().parameters()

    def post_plugin_edit(self, q):
        self.plug().edit()
        return self.plug().parameters()

    def post_plugin_preset(self, q):
        self.plug().load_preset(q["path"])
        return self.plug().parameters()

    def post_plugin_render(self, q):
        x = self.plug().render(PLAY_SR, number(q, "seconds", 2.5, 0.05, 20), number(q, "note", 60, 0, 127, int), number(q, "velocity", 1, 0, 1))
        return wav_bytes(x, PLAY_SR), "audio/wav"

    def post_dataset_generate(self, q):
        folder = Path(q["folder"]).expanduser()
        if not q["folder"].strip():
            raise ValueError("choose a folder for the dataset")
        notes = [int(n) for n in q.get("notes", [60])]
        velocities = [float(v) for v in q.get("velocities", [1])]
        if not notes or not velocities or not all(0 <= n <= 127 for n in notes) or not all(0 < v <= 1 for v in velocities):
            raise ValueError("notes must be 0 to 127 and velocities 1 to 127")
        return self.job.start("dataset", dataset_steps(self.plug(), folder, dict(
            notes=notes, velocities=velocities, variations=number(q, "variations", 1, 1, 100000, int), vary=q.get("vary"),
            spread=number(q, "spread", 1, 0.01, 1), seconds=number(q, "seconds", 2.5, 0.05, 20))))

    def post_dataset_load(self, q):
        meta = dataset.load(q["folder"])
        groups, learned = {}, Path(q["folder"]).expanduser() / "patches"
        for i in meta["items"]:
            groups.setdefault(i["group"], []).append({k: i[k] for k in ("file", "note", "velocity")})
        out = []
        for g, items in groups.items():
            f = learned / f"{g}.json"
            out.append(dict(group=g, items=items, loss=json.loads(f.read_text())["learned"]["loss"] if f.exists() else None))
        return dict(name=meta.get("name", ""), groups=out)

    def _member(self, q):
        """A dataset file, only if the dataset itself lists it."""
        for i in dataset.load(q["folder"])["items"]:
            if i["file"] == q["file"]:
                return Path(q["folder"]).expanduser() / i["file"]
        raise ValueError("no such file in this dataset")

    def post_dataset_audio(self, q):
        return wav_bytes(read(self._member(q), PLAY_SR), PLAY_SR), "audio/wav"

    def post_dataset_patch(self, q):
        if q["group"] not in {i["group"] for i in dataset.load(q["folder"])["items"]}:
            raise ValueError("no such group")
        return json.loads((Path(q["folder"]).expanduser() / "patches" / f"{q['group']}.json").read_text())

    def post_dataset_learn(self, q):
        Graph(q["patch"])
        return self.job.start("learn", learn_steps(q["folder"], q["patch"], self.sr, self.options(q)))


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, body, kind="application/json", code=200):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def handle_api(self, method, *args):
            # This server compiles code and loads plugins, so other sites' pages must
            # not reach it: check for cross-origin posts and DNS rebinding.
            hosts = {f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")}
            origin = self.headers.get("Origin")
            if self.headers.get("Host") not in hosts or (origin is not None and origin.removeprefix("http://") not in hosts):
                return self.send({"error": "local requests only"}, code=403)
            url = urlparse(self.path)
            if method == "get" and url.path == "/":
                return self.send(UI.read_bytes(), "text/html; charset=utf-8")
            fn = getattr(app, f"{method}_{url.path.removeprefix('/api/').replace('/', '_')}", None) if url.path.startswith("/api/") else None
            if fn is None:
                return self.send({"error": "not found"}, code=404)
            try:
                r = fn(*(args or [parse_qs(url.query)]))
                return self.send(*r) if isinstance(r, tuple) else self.send(r)
            except KeyError as e:
                self.send({"error": f"missing {e}"}, code=400)
            except (ValueError, TypeError, OSError) as e:
                self.send({"error": str(e) or type(e).__name__}, code=400)
            except Exception as e:
                traceback.print_exc()
                self.send({"error": str(e) or type(e).__name__}, code=500)

        def do_GET(self):
            self.handle_api("get")

        def do_POST(self):
            size = int(self.headers.get("Content-Length", 0))
            if size > MAX_BODY:
                return self.send({"error": "request too large"}, code=413)
            body = self.rfile.read(size)
            try:
                if self.path == "/api/fit":  # a JSON line, then the target as raw float32
                    head, _, raw = body.partition(b"\n")
                    args = (json.loads(head), raw)
                else:
                    args = (json.loads(body or b"{}"),)
                if not isinstance(args[0], dict):
                    raise ValueError
            except ValueError:
                return self.send({"error": "expected a JSON object"}, code=400)
            self.handle_api("post", *args)
    return Handler


def serve(port, device, sr):
    print("Compiling modules...")
    builtin()
    app = App(device, sr)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    server.daemon_threads = True
    print(f"gradsynth on http://127.0.0.1:{server.server_port}  (loss on {device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if app.plugin:
            app.plugin.close()

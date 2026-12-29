"""Local web server behind the node editor. Standard library only."""
import io
import json
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from . import presets
from .audio import write_wav
from .fit import fit
from .graph import PatchError, render_patch
from .nodes import NODES

UI = Path(__file__).with_name("ui.html")
MAX_BODY = 64 << 20


def wav_bytes(x, sr):
    f = io.BytesIO()
    write_wav(f, x, sr)
    return f.getvalue()


def node_specs():
    return {t.name: dict(family=t.family, help=t.help, inputs=t.inputs,
                         params={k: dict(default=p.default, lo=p.lo, hi=p.hi, log=p.log, mod=p.mod,
                                         unit=p.unit, help=p.help) for k, p in t.params.items()})
            for t in NODES.values()}


class Job:
    """One fit at a time; starting another cancels the current one."""

    def __init__(self):
        self.lock = threading.Lock()
        self.id, self.state, self.audio = 0, {"status": "idle"}, None

    def start(self, patch, target, sr, device, options):
        with self.lock:
            self.id += 1
            job = self.id
            self.state, self.audio = {"id": job, "status": "running", "history": []}, None
        threading.Thread(target=self._run, args=(job, patch, target, sr, device, options), daemon=True).start()
        return job

    def cancel(self):
        with self.lock:
            self.id += 1
            if self.state["status"] == "running":
                self.state = {**self.state, "status": "stopped"}

    def _run(self, job, patch, target, sr, device, options):
        history = []
        try:
            for r in fit(patch, target, sr, device=device, **options):
                history.append([r.step, r.loss])
                with self.lock:
                    if self.id != job:
                        return
                    self.audio = r.audio
                    self.state = dict(id=job, status="done" if r.done else "running", step=r.step, steps=r.steps,
                                      loss=r.loss, start_loss=r.start_loss, population=r.population,
                                      patch=r.patch, history=list(history))
        except Exception as e:
            if not isinstance(e, ValueError):
                traceback.print_exc()
            with self.lock:
                if self.id == job:
                    self.state = {**self.state, "status": "error", "error": str(e) or type(e).__name__}


def make_handler(device, sr, job):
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

        def local(self):
            """Refuse other sites' pages (cross-origin posts, DNS rebinding)."""
            hosts = {f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")}
            origin = self.headers.get("Origin")
            if self.headers.get("Host") in hosts and (origin is None or origin.removeprefix("http://") in hosts):
                return True
            self.send({"error": "local requests only"}, code=403)
            return False

        def do_GET(self):
            if not self.local():
                return
            if self.path == "/":
                self.send(UI.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self.send(dict(nodes=node_specs(), presets={k: presets.get(k) for k in presets.PRESETS},
                               device=str(device), sr=sr))
            elif self.path == "/api/job":
                with job.lock:
                    state = job.state
                self.send(state)
            elif self.path == "/api/job/audio" and job.audio is not None:
                self.send(wav_bytes(job.audio, sr), "audio/wav")
            else:
                self.send({"error": "not found"}, code=404)

        def do_POST(self):
            if not self.local():
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if size > MAX_BODY:
                    return self.send({"error": "request too large"}, code=413)
                body = self.rfile.read(size)
                if self.path == "/api/render":
                    q = json.loads(body)
                    seconds = min(float(q.get("seconds", 2)), 20)
                    x = render_patch(q["patch"], seconds, 44100, 2 ** (float(q.get("semitones", 0)) / 12), device)
                    self.send(wav_bytes(x, 44100), "audio/wav")
                elif self.path == "/api/fit":
                    # Body: JSON header line, then the target as raw float32 at `sr`.
                    head, _, raw = body.partition(b"\n")
                    q = json.loads(head)
                    target = torch.from_numpy(np.frombuffer(raw, "<f4").copy())
                    if not len(target):
                        raise ValueError("no target sound")
                    options = dict(steps=min(max(int(q.get("steps", 400)), 10), 5000),
                                   population=min(max(int(q.get("population", 16)), 1), 512),
                                   max_seconds=min(float(q.get("max_seconds", 2)), 10),
                                   warm=bool(q.get("warm", True)), spread=float(q.get("spread", 0.7)))
                    self.send({"id": job.start(q["patch"], target, sr, device, options)})
                elif self.path == "/api/cancel":
                    job.cancel()
                    self.send({})
                else:
                    self.send({"error": "not found"}, code=404)
            except (PatchError, ValueError, KeyError, TypeError) as e:
                self.send({"error": str(e) or type(e).__name__}, code=400)
    return Handler


def serve(port, device, sr):
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(device, sr, Job()))
    print(f"gradsynth on http://127.0.0.1:{server.server_port}  (device: {device})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

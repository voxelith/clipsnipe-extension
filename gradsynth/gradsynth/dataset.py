"""Folders of hits: made by querying a plugin, or any folder of audio files.

A generated dataset holds float WAVs and a manifest.json:
    {"plugin", "sr", "root", "state", "items": [{"file", "group", "note", "velocity", "params"}]}
Items in one group are the same sound at different velocities and notes, so they are
learned together as one patch.
"""
import json
import random
import re
from pathlib import Path

import numpy as np

from .audio import read
from .fit import Target, fit

AUDIO = {".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg"}


def _write(path, x, sr):
    from pedalboard.io import AudioFile
    with AudioFile(str(path), "w", sr, 1, bit_depth=32) as f:  # float, so loud plugins do not clip
        f.write(np.asarray(x, np.float32)[None])


def generate(plugin, folder, notes=(60,), velocities=(1., 0.6, 0.3), variations=1, vary=None, spread=1.,
             seconds=2.5, sr=44100, root=None, seed=0):
    """Queries a plugin over notes x velocities x random parameter settings.

    vary: parameter names to randomise; None picks every continuous one that looks
    musical. spread: 1 = anywhere in range, less = near the current setting.
    Variation 0 is always the plugin as it stands. Yields (done, total, message).
    """
    folder = Path(folder)
    if (folder / "manifest.json").exists():
        raise ValueError(f"{folder} already holds a dataset; choose another folder")
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    start = {p["name"]: p["value"] for p in plugin.parameters()}
    names = list(vary) if vary is not None else [p["name"] for p in plugin.parameters() if not p["dull"] and not p["discrete"]]
    unknown = set(names) - set(start)
    if unknown:
        raise ValueError(f"no such plugin parameters: {', '.join(sorted(unknown))}")
    if variations > 1 and not names:
        raise ValueError("this plugin has no parameters to vary; use its presets or its own window instead")
    root = notes[0] if root is None else root
    meta = dict(plugin=plugin.path, name=plugin.info["name"], sr=sr, root=root, state=plugin.state(), varied=names if variations > 1 else [], items=[])
    total, done, silent = variations * len(notes) * len(velocities), 0, 0
    try:
        for v in range(variations):
            params = {n: start[n] for n in names}
            if v:
                params = {n: min(max(start[n] + spread * (rng.random() - (start[n] if spread >= 1 else 0.5)), 0.), 1.) for n in names}
                plugin.set(params)
            for note in notes:
                for vel in velocities:
                    x = plugin.render(sr, seconds, note, vel)
                    done += 1
                    if float(x.abs().max()) < 1e-4:
                        silent += 1
                    else:
                        file = f"{v:04d}_n{note}_v{round(vel * 127)}.wav"
                        _write(folder / file, x, sr)
                        meta["items"].append(dict(file=file, group=f"{v:04d}", note=note, velocity=vel, params=params if variations > 1 else {}))
                    yield done, total, f"{len(meta['items'])} hits" + (f", {silent} silent ones skipped" if silent else "")
    finally:
        plugin.set({n: start[n] for n in names})
        (folder / "manifest.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def load(folder):
    """{"root", "items"} for a generated dataset or a plain folder of audio files.
    Plain files take their velocity from names like `boom_v90.wav`."""
    folder = Path(folder).expanduser()
    if (folder / "manifest.json").exists():
        return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if not folder.is_dir():
        raise ValueError(f"no folder at {folder}")
    items = []
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() in AUDIO:
            m = re.search(r"[_\- ]v(?:el)?(\d{1,3})(?=\D|$)", f.stem, re.I)
            vel = min(max(int(m[1]), 1), 127) / 127 if m else 1.
            items.append(dict(file=f.name, group=(f.stem[:m.start()] + f.stem[m.end():]) if m else f.stem, note=60, velocity=vel, params={}))
    if not items:
        raise ValueError(f"no audio files in {folder}")
    return dict(root=60, items=items)


def targets(folder, group, sr, meta=None):
    meta = meta or load(folder)
    root = meta.get("root", 60)
    return [Target(read(Path(folder).expanduser() / i["file"], sr), i["velocity"], i["note"] - root, i["file"])
            for i in meta["items"] if i["group"] == group]


def learn(folder, patch, sr=44100, resume=True, **options):
    """Fits one patch per group, saved in <folder>/patches. Yields (group, index, count, Progress).

    The result pairs plugin settings with synth settings, group by group.
    """
    folder = Path(folder).expanduser()
    meta = load(folder)
    out = folder / "patches"
    out.mkdir(exist_ok=True)
    groups = list(dict.fromkeys(i["group"] for i in meta["items"]))
    for k, g in enumerate(groups):
        file = out / f"{g}.json"
        if resume and file.exists():
            continue
        for r in fit(patch, targets(folder, g, sr, meta), sr, **options):
            yield g, k, len(groups), r
        params = next(i["params"] for i in meta["items"] if i["group"] == g)
        file.write_text(json.dumps({**r.patch, "learned": dict(group=g, loss=r.loss, start_loss=r.start_loss, plugin_params=params)}, indent=1), encoding="utf-8")

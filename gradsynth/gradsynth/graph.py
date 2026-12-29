"""Turns a JSON patch into a differentiable function of its parameters.

Patch: {"span": seconds,
        "nodes": [{"id", "type", "x", "y", "params": {name: value}, "lock": [names]}],
        "edges": [{"from": id, "to": id, "port": name, "amount": float}]}

A port is either a node input or a parameter marked `mod`; `amount` only
applies to the latter, and is learned like any other parameter.
"""
import copy

import torch

from .nodes import NODES, OPTIONAL, P, Ctx



def amount_spec(p):
    """Modulation depth: octaves for log parameters, fraction of range for linear."""
    r = 6. if p.log else 1.
    return P(0., -r, r, phase=p.phase)


class PatchError(ValueError):
    pass


class Graph:
    def __init__(self, patch):
        self.patch = copy.deepcopy(patch)
        self.nodes = {}
        for n in self.patch["nodes"]:
            if n["type"] not in NODES:
                raise PatchError(f"unknown node type {n['type']!r}")
            if n["id"] in self.nodes:
                raise PatchError(f"duplicate node id {n['id']!r}")
            unknown = set(n.get("params", {})) - set(NODES[n["type"]].params)
            if unknown:
                raise PatchError(f"{n['id']}: unknown parameters {sorted(unknown)}")
            self.nodes[n["id"]] = n
        self.spec = {}     # key -> P, for every parameter reachable from Out
        self.incoming = {i: {} for i in self.nodes}
        for k, e in enumerate(self.patch.get("edges", [])):
            for end in (e["from"], e["to"]):
                if end not in self.nodes:
                    raise PatchError(f"edge refers to missing node {end!r}")
            t = NODES[self.nodes[e["to"]]["type"]]
            if e["port"] not in t.inputs and not (e["port"] in t.params and t.params[e["port"]].mod):
                raise PatchError(f"{t.name} has no input {e['port']!r}")
            self.incoming[e["to"]].setdefault(e["port"], []).append((k, e))
        outs = [i for i, n in self.nodes.items() if n["type"] == "Out"]
        if len(outs) != 1:
            raise PatchError("a patch needs exactly one Out node")
        self.out = outs[0]
        self.order = self._sort()
        for i in self.order:
            t = NODES[self.nodes[i]["type"]]
            for port in t.inputs:
                if port not in self.incoming[i] and (t.name, port) not in OPTIONAL:
                    raise PatchError(f"{i} ({t.name}): input {port!r} is not connected")
            for name, p in t.params.items():
                self.spec[f"{i}.{name}"] = p
            for port, edges in self.incoming[i].items():
                if port in t.params:
                    for k, _ in edges:
                        self.spec[f"edge.{k}"] = amount_spec(t.params[port])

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

    def of_type(self, name):
        return [i for i in self.order if self.nodes[i]["type"] == name]

    def locked(self, key):
        i, name = key.rsplit(".", 1)
        if i == "edge":
            return bool(self.patch["edges"][int(name)].get("lock"))
        return name in self.nodes[i].get("lock", [])

    def initial(self, device="cpu"):
        """Unconstrained parameters {key: [1, *shape]} taken from the patch."""
        u = {}
        for key, p in self.spec.items():
            i, name = key.rsplit(".", 1)
            v = self.patch["edges"][int(name)].get("amount", 0.) if i == "edge" \
                else self.nodes[i].get("params", {}).get(name, p.default)
            v = torch.as_tensor(v, dtype=torch.float32)
            if v.shape != torch.Size(p.shape):
                raise PatchError(f"{key}: expected shape {p.shape}, got {tuple(v.shape)}")
            u[key] = p.from_value(v)[None].to(device)
        return u

    def render(self, u, n, sr, transpose=1.0, seed=None):
        """Audio [B, n]. Differentiable with respect to every tensor in u."""
        first = next(iter(u.values()))
        gen = None
        if seed is not None:
            gen = torch.Generator(first.device)
            gen.manual_seed(seed)
        c = Ctx(sr, n, first.shape[0], first.device, self.patch.get("span", n / sr), transpose, gen)
        done = {}
        for i in self.order:
            t = NODES[self.nodes[i]["type"]]
            p = {}
            for name, spec in t.params.items():
                v = spec.to_value(u[f"{i}.{name}"])
                if not spec.shape:
                    v = v[:, None]
                for k, e in self.incoming[i].get(name, []):
                    amt = amount_spec(spec).to_value(u[f"edge.{k}"])[:, None]
                    v = spec.modulate(v, amt, done[e["from"]])
                p[name] = v
            inputs = {}
            for port in t.inputs:
                edges = self.incoming[i].get(port, [])
                inputs[port] = sum(done[e["from"]] for _, e in edges) if edges else None
            done[i] = t.fn(c, p, inputs)
        return done[self.out].expand(c.batch, n)

    def to_patch(self, u, index=0):
        """The patch with candidate `index`'s values written back in."""
        patch = copy.deepcopy(self.patch)
        nodes = {n["id"]: n for n in patch["nodes"]}
        for key, p in self.spec.items():
            if self.locked(key):
                continue
            i, name = key.rsplit(".", 1)
            v = p.to_value(u[key][index].detach()).cpu()
            v = [[float(f"{x:.5g}") for x in r] for r in v.tolist()] if v.dim() == 2 else \
                [float(f"{x:.5g}") for x in v.tolist()] if v.dim() == 1 else float(f"{v.item():.5g}")
            if i == "edge":
                patch["edges"][int(name)]["amount"] = v
            else:
                nodes[i].setdefault("params", {})[name] = v
        return patch


def render_patch(patch, seconds, sr=44100, transpose=1.0, device="cpu", seed=0):
    g = Graph(patch)
    with torch.no_grad():
        return g.render(g.initial(device), int(seconds * sr), sr, transpose, seed)[0].cpu()

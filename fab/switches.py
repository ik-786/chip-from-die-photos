"""Simulates a circuit of transistors as switches with a resistance. A net has the voltage that the resistors give it; a net
that nothing drives keeps its charge."""

from __future__ import annotations

import numpy as np

CARRIES = {"n": 1.0, "p": 0.5}  # electrons are faster than holes
LONG = 0.2  # a transistor with a long gate carries less


class Switches:
    def __init__(self, transistors: list[tuple], inputs: list[str], vdd: str = "vdd", gnd: str = "gnd"):
        """transistors: (kind, gate, a, b, weak)"""
        self.fixed = {vdd: 1, gnd: 0}
        self.inputs = set(inputs)
        self.value = {n: 0 for t in transistors for n in t[1:4]} | dict.fromkeys(inputs, 0) | self.fixed
        solid = lambda n: n in self.fixed or n in self.inputs  # noqa: E731
        up = {}

        def root(n):
            while up.setdefault(n, n) != n:
                up[n] = up[up[n]]
                n = up[n]
            return n

        # nets that are connected through channels belong together
        for _, _, a, b, _ in transistors:
            if not solid(a) and not solid(b):
                up[root(a)] = root(b)
        groups, load = {}, {}
        for t in transistors:
            load[t[1]] = load.get(t[1], 0) + 1
            if not (solid(t[2]) and solid(t[3])):
                groups.setdefault(root(t[3] if solid(t[2]) else t[2]), []).append(t)
        self.groups, self.listens = [], {}
        for ts in groups.values():
            nets = sorted({n for t in ts for n in t[2:4] if not solid(n)})
            ends = [vdd, gnd, *sorted({n for t in ts for n in t[2:4] if n in self.inputs})]
            gates = sorted({t[1] for t in ts})
            place = {n: k for k, n in enumerate(nets)} | {n: len(nets) + k for k, n in enumerate(ends)}
            wires = [
                (gates.index(g), int(kind == "n"), place[a], place[b], CARRIES[kind] * (LONG if weak else 1.0))
                for kind, g, a, b, weak in ts
            ]
            for n in {*gates, *ends[2:]}:
                self.listens.setdefault(n, []).append(len(self.groups))
            self.groups.append((nets, ends, gates, wires, np.array([1.0 + 3 * load.get(n, 0) for n in nets]), {}))
        self.todo = set(range(len(self.groups)))
        self.set()

    @staticmethod
    def _settle(old: tuple, ends: tuple, gates: tuple, wires: list, load: np.ndarray) -> tuple:
        n, total = len(old), len(old) + len(ends)
        g = np.zeros((total, total))
        for k, kind, a, b, s in wires:
            if gates[k] == kind:
                g[a, b] += s
                g[b, a] += s
        # what is connected with a supply, and what is only connected with each other
        label = list(range(n))
        driven = (g[:n, n:] > 0).any(axis=1)
        for _ in range(n):
            for a, b in zip(*np.nonzero(g[:n, :n])):
                label[a] = label[b] = min(label[a], label[b])
        out = np.array(old, float)
        for k in set(label):
            mine = np.array([q for q in range(n) if label[q] == k])
            if driven[mine].any():
                m = np.diag(g[mine].sum(axis=1)) - g[np.ix_(mine, mine)]
                out[mine] = np.linalg.solve(m, g[mine][:, n:] @ np.array(ends, float))
            else:
                out[mine] = load[mine] @ out[mine] / load[mine].sum()
        return tuple(int(v) for v in out > 0.5)

    def set(self, **values: int) -> None:
        """Sets inputs and waits until nothing changes any more. All groups take the same time to answer."""
        v = self.value
        for n, x in values.items():
            if v[n] != x:
                v[n] = x
                self.todo.update(self.listens.get(n, ()))
        for _ in range(300):
            if not self.todo:
                return
            news = [(k, self._answer(k)) for k in sorted(self.todo)]
            self.todo = set()
            for k, got in news:
                self._take(k, got)
        self._one_by_one()  # two that wait for each other would go on for ever

    def _answer(self, k: int) -> tuple:
        v, (nets, ends, gates, wires, load, known) = self.value, self.groups[k]
        key = tuple([v[n] for n in nets]), tuple([v[n] for n in ends]), tuple([v[n] for n in gates])
        got = known.get(key)
        if got is None:
            got = known[key] = self._settle(*key, wires, load)
        return got

    def _take(self, k: int, got: tuple) -> None:
        for n, x in zip(self.groups[k][0], got):
            if self.value[n] != x:
                self.value[n] = x
                self.todo.update(self.listens.get(n, ()))

    def _one_by_one(self, most: int = 200) -> None:
        for _ in range(most):
            for k in sorted(self.todo):  # in turn, so that nobody has to wait for ever
                self.todo.discard(k)
                self._take(k, self._answer(k))
            if not self.todo:
                return
        raise RuntimeError("it does not come to rest")

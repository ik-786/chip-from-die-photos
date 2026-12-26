"""Dust may hide only what can be worked out. The completion of the reference solution is asked, without any photograph:
it has to find the true wires, and no other way may come close, also if two places are wrong at once. And some of the places
have to be hard: whoever takes the shortest way there gets another circuit."""

from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass
from pathlib import Path

from chip import PAD, Chip, turn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solution"))

import read_chip as reader

GAP = 1.6  # by which the right way has to be better than every other
FAR = 8.0  # how much more a way may cost that is looked at together with another place


def edge(a: tuple, b: tuple) -> tuple:
    (x0, y0), (x1, y1) = sorted((a, b))
    return x0, y0, int(y1 > y0)


class Wires:
    """What the completion wants to know about a layer."""

    def __init__(self, wires: set, wide: set, unsure: dict | None = None):
        self.wires, self.wide, self.unsure = wires, wide, unsure or {}


class Split:
    """What is connected with what when a few wires are gone. Only the nets that they belong to are put together again."""

    def __init__(self, joins: list[tuple]):
        self.whole, self.joins, self.gone, self.small = reader.Nets(), {}, set(), reader.Nets()
        for a, b in joins:
            self.whole.join(a, b)
        for a, b in joins:
            self.joins.setdefault(self.whole.find(a), []).append((a, b))

    def without(self, lost: set[tuple]) -> Split:
        out = object.__new__(Split)
        out.whole, out.joins, out.small = self.whole, self.joins, reader.Nets()
        out.gone = {self.whole.find(a) for a, _ in lost}
        for root in out.gone:
            for pair in self.joins[root]:
                if pair not in lost:
                    out.small.join(*pair)
        return out

    def find(self, q):
        root = self.whole.find(q)
        return self.small.find(q) if root in self.gone else root


@dataclass
class Place:
    k: int
    pairs: set  # points that were connected here
    nets: set  # the nets that come here, except for the supply
    ways: list  # (how much more than the true wires, new wires, contacts) for all that connects something else


class Judge:
    def __init__(self, chip: Chip):
        self.chip, self.contacts, self.vias = chip, set(chip.contacts), [set(v) for v in chip.vias]
        self.metals = []
        for k in range(chip.factory.metals):
            wires, wide = {edge(a, b) for a, b in chip.metal[k]}, set()
            for layer, x0, y0, x1, y1, _ in chip.wide:
                if layer == k and k:
                    wide |= {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
                elif layer == k:
                    wires |= {(x, y0, 0) for x in range(x0, x1)}
            if k:
                wide |= {(x + i, y + j) for x, y in chip.pads.values() for i in range(PAD) for j in range(PAD)}
            self.metals.append(Wires(wires, wide))
        self.kinds = {"VDD": "supply", "GND": "supply"} | chip.netlist.ports
        self._transistors()
        self.nets, self.ways, self.places = Split([*self._joins(True)]), Split([*self._joins(False)]), []

    def _transistors(self) -> None:
        """Nodes: ("d", cell, kind, column), ("g", cell, column, kind), (0, x, y) for the first metal."""
        self.transistors, self.joints = [], []
        for n, (kind, cx, cy, mir, down) in enumerate(self.chip.placed):
            c = self.chip.cells[kind]
            at = lambda x, y, c=c, cx=cx, cy=cy, mir=mir, down=down: turn(c, x, y, cx, cy, mir, down)  # noqa: E731
            gates = {}
            for t, g, lo, hi, _ in c.gates:
                gates.setdefault(t.kind, []).append((g, t, lo, hi))
            for q, a, b, *_ in c.diffusion:
                cut, left, regions = sorted((g, t) for g, t, *_ in gates[q] if a <= g <= b), a, []
                for k in range(len(cut) + 1):
                    end = cut[k][0] if k < len(cut) else b + 1
                    regions.append(("d", n, q, left))
                    self.joints += [
                        (regions[-1], (0, *at(x, y))) for _, x, y, what in c.contacts if what == q and left <= x < end
                    ]
                    left = end + 1
                self.transistors += [(q, ("g", n, g, q), regions[k], regions[k + 1], t.weak) for k, (g, t) in enumerate(cut)]
            for _, g, lo, hi in c.poly:
                line = ("p", n, g, lo)
                self.joints += [
                    (("g", n, g, q), line) for q in "pn" for z in gates.get(q, ()) if z[0] == g and lo <= z[2] and z[3] <= hi
                ]
                self.joints += [
                    (line, (0, *at(x, y))) for _, x, y, what in c.contacts if what == "poly" and x == g and lo <= y <= hi
                ]

    def _joins(self, silicon: bool):
        """All pairs of points that are connected directly."""
        for k, m in enumerate(self.metals):
            for e in m.wires:
                a, b = reader.ends_of(e)
                yield (k, *a), (k, *b)
            for x, y in m.wide:
                for q in ((x + 1, y), (x, y + 1)):
                    if q in m.wide:
                        yield (k, x, y), (k, *q)
        for k, at in enumerate(self.vias):
            for x, y in at:
                yield (k, x, y), (k + 1, x, y)
        for x, y in self.chip.pads.values():
            for k in range(1, len(self.metals) - 1):
                yield (k, x, y), (k + 1, x, y)
        if silicon:
            yield from self.joints

    def _patch(self, k: int, hidden: set, nets, ways, sense, reach: float = GAP + 0.1) -> reader.Patch:
        m = self.metals[k]
        known = Wires(m.wires - hidden, m.wide, dict.fromkeys(hidden, 1.0))
        below, above = self.contacts if k == 0 else self.vias[k - 1], self.vias[k] if k < len(self.vias) else set()
        supply = {nets.find((len(self.metals) - 1, *self.chip.pads[p])) for p in ("VDD", "GND")}
        todo, maybe = set(), {}
        for q in {q for e in hidden for q in reader.ends_of(e)} - m.wide:
            n = sum(e in known.wires for e, _ in reader.edges_at(q))
            if n == 0 and q in below ^ above or n == 1 and q not in below | above and nets.find((k, *q)) not in supply:
                todo.add(q)
                for t, at in ((k, below), (k + 1, above)):  # could one be mistaken about a contact or a via?
                    if q in at:
                        maybe[q, t, -1] = 4.0
                    elif t and t < len(self.metals) and self._metal_at(2 * t - 1 - k, q):
                        maybe[q, t, 1] = 3.0
        tie = lambda option, silicon: tuple((nets if silicon else ways).find((option[1] - d, *option[0])) for d in (1, 0))  # noqa: E731
        return reader.Patch(
            known,
            set(hidden),
            todo,
            below | above,
            maybe,
            tie,
            lambda q: ways.find((k, *q)),
            lambda q: nets.find((k, *q)),
            sense,
            supply,
            reach=reach,
            most=1500,
        )

    def _sense(self, nets) -> reader.Sense:
        pads = {}
        for name, (x, y) in self.chip.pads.items():
            pads.setdefault(nets.find((len(self.metals) - 1, x, y)), []).append((name, self.kinds[name]))
        transistors = [(kind, *map(nets.find, ends), weak) for kind, *ends, weak in self.transistors]
        return reader.Sense(transistors, pads, self.chip.factory.flipflop == "DFF_DYNAMIC")

    def towers(self, k: int) -> set:
        """Where a via that leads up from this layer has another one on top of it. In the layer above, the bright remains of the upper
        one cover the dark spot of the lower one, so this layer is the only one that shows it."""
        return self.vias[k] & self.vias[k + 1] if k + 1 < len(self.vias) else set()

    def _metal_at(self, k: int, q: tuple) -> bool:
        m = self.metals[k]
        return q in m.wide or any(e in m.wires for e, _ in reader.edges_at(q))

    @staticmethod
    def _joined(patch: reader.Patch, edges, accepted=()) -> frozenset:
        nets, parts = patch._nets(frozenset(edges), frozenset(accepted)), {}
        for n in patch.rim:
            parts.setdefault(nets.find(n), set()).add(n)
        return frozenset(frozenset(p) for p in parts.values())

    def ask(self, k: int, hidden: set) -> tuple[bool, bool]:
        """(can be worked out, the shortest way is wrong)"""
        m = self.metals[k]
        hidden = {e for e in hidden if not all(q in m.wide for q in reader.ends_of(e))}
        lost = m.wires & hidden
        if not lost:
            return False, False
        pairs = {tuple((k, *q) for q in reader.ends_of(e)) for e in lost}
        nets, ways = self.nets.without(pairs), self.ways.without(pairs)
        patch = self._patch(k, hidden, nets, ways, self._sense(nets))
        if not patch.solutions:
            return False, False
        patch.link()
        true = self._joined(patch, lost)
        best = {}
        for total, extra, accepted in patch.solutions:
            best.setdefault((self._joined(patch, extra, accepted), accepted), total)
        right = true, frozenset()
        if next(iter(best)) != right or any(total < best[right] + GAP for way, total in best.items() if way != right):
            return False, False
        plain = self._patch(k, hidden, nets, ways, None)
        return True, not plain.solutions or self._joined(plain, *plain.solutions[0][1:]) != true

    def beside(self, k: int, hidden: set) -> bool:
        """Is everything still clear when this is hidden too? Two wrong ways could make sense together, if each of them puts right
        what the other one breaks. If so, the place is kept in mind."""
        hidden = {e for e in hidden if not all(q in self.metals[k].wide for q in reader.ends_of(e))}
        lost = self.metals[k].wires & hidden
        if not lost:
            return True
        pairs = {tuple((k, *q) for q in reader.ends_of(e)) for e in lost}
        patch = self._patch(k, hidden, self.nets.without(pairs), self.ways.without(pairs), None, FAR)
        true, price = self._joined(patch, lost), patch.price(frozenset(lost), frozenset())
        ways = [
            (total - price, extra, accepted)
            for total, extra, accepted in patch.ways()
            if (self._joined(patch, extra, accepted), accepted) != (true, frozenset())
        ]
        whole = self.nets.whole
        supply = {whole.find((len(self.metals) - 1, *self.chip.pads[p])) for p in ("VDD", "GND")}
        new = Place(k, pairs, {whole.find((k, *q)) for q in patch.touching} - supply, ways)
        if any(self._together(new, old) for old in self.places if new.nets & old.nets):
            return False
        self.places.append(new)
        return True

    def _together(self, *places: Place) -> bool:
        """Is there a wrong way for all of these places that is as good as the true one?"""
        cheap = [c for c in itertools.product(*(p.ways for p in places)) if sum(way[0] for way in c) < GAP]
        if not cheap:
            return False
        nets = self.nets.without(set().union(*(p.pairs for p in places)))
        sense = self._sense(nets)
        for ways in cheap:
            joined, asked = reader.Nets(), set()
            for place, (_, extra, accepted) in zip(places, ways):
                for e in extra:
                    a, b = (nets.find((place.k, *q)) for q in reader.ends_of(e))
                    joined.join(a, b)
                for q, t, there in accepted:
                    if there > 0:
                        joined.join(nets.find((t - 1, *q)), nets.find((t, *q)))
                asked |= {nets.find(q) for pair in place.pairs for q in pair} | {
                    nets.find((place.k, *q)) for e in extra for q in reader.ends_of(e)
                }
            if sum(way[0] for way in ways) + sense.cost(asked, joined.find) < GAP:
                return True
        return False

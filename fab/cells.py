"""The cells of a chip: transistors, and a layout for them that nobody has drawn by hand.

A cell is two rows of transistors, p above n, with common vertical gates. The order of the gates is searched for so that
neighbours can share their diffusion; then the wires of the first metal are found on a grid. Another seed gives other
cells with the same circuits: every "factory" has its own library.

All lengths are in steps of the wiring grid. x: gates are at odd columns, contacts to the diffusion at even ones.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field

VDD, GND = "vdd", "gnd"


@dataclass(frozen=True)
class T:
    """A transistor. weak: a long gate, for a latch that has to be overpowered."""

    kind: str  # "p" or "n"
    gate: str
    a: str
    b: str
    weak: bool = False


def inv(a, y, weak=False):
    return [T("p", a, VDD, y, weak), T("n", a, GND, y, weak)]


def series(kind, gates, top, bottom, name):
    """Transistors one after the other between two nets."""
    nets = [top, *(f"{name}{k}" for k in range(len(gates) - 1)), bottom]
    return [T(kind, g, a, b) for g, a, b in zip(gates, nets, nets[1:])]


def tri(d, p, n, y, name):
    """An inverter that drives only if p is low and n is high."""
    return series("p", [d, p], VDD, y, name + "p") + series("n", [d, n], GND, y, name + "n")


def gate(a, b, p, n):
    """A transmission gate."""
    return [T("p", p, a, b), T("n", n, a, b)]


CLOCKS = inv("CK", "cb") + inv("cb", "ci")

CELLS = {
    "INV": inv("A", "Y"),
    "INV2": inv("A", "Y") * 2,
    "BUF": inv("A", "x") + inv("x", "Y") * 2,
    "CLKBUF": inv("A", "x") * 2 + inv("x", "Y") * 6,
    "NAND2": [T("p", "A", VDD, "Y"), T("p", "B", VDD, "Y")] + series("n", "AB", GND, "Y", "m"),
    "NAND3": [T("p", g, VDD, "Y") for g in "ABC"] + series("n", "ABC", GND, "Y", "m"),
    "NAND4": [T("p", g, VDD, "Y") for g in "ABCD"] + series("n", "ABCD", GND, "Y", "m"),
    "NOR2": [T("n", "A", GND, "Y"), T("n", "B", GND, "Y")] + series("p", "AB", VDD, "Y", "m"),
    "NOR3": [T("n", g, GND, "Y") for g in "ABC"] + series("p", "ABC", VDD, "Y", "m"),
    # !(A B + C)
    "AOI21": [T("p", "A", VDD, "m"), T("p", "B", VDD, "m"), T("p", "C", "m", "Y")] + series("n", "AB", GND, "Y", "k") + [T("n", "C", GND, "Y")],
    # !((A + B) C)
    "OAI21": [T("n", "A", GND, "m"), T("n", "B", GND, "m"), T("n", "C", "m", "Y")] + series("p", "AB", VDD, "Y", "k") + [T("p", "C", VDD, "Y")],
    "AOI22": [T("p", "A", VDD, "m"), T("p", "B", VDD, "m"), T("p", "C", "m", "Y"), T("p", "D", "m", "Y")] + series("n", "AB", GND, "Y", "k") + series("n", "CD", GND, "Y", "l"),
    "OAI22": [T("n", "A", GND, "m"), T("n", "B", GND, "m"), T("n", "C", "m", "Y"), T("n", "D", "m", "Y")] + series("p", "AB", VDD, "Y", "k") + series("p", "CD", VDD, "Y", "l"),
    # two inverters and two transmission gates
    "XOR2": inv("A", "an") + inv("B", "bn") + gate("an", "x", "bn", "B") + gate("A", "x", "B", "bn") + inv("x", "xn") + inv("xn", "Y"),
    "MUX2": inv("S", "sn") + gate("A", "x", "S", "sn") + gate("B", "x", "sn", "S") + inv("x", "xn") + inv("xn", "Y"),
    # flip-flops: held by clocked inverters, by weak inverters, by nothing but the charge of the wires
    "DFF_CLOCKED": CLOCKS + tri("D", "ci", "cb", "m", "i") + inv("m", "mn") + tri("mn", "cb", "ci", "m", "j") + gate("mn", "s", "cb", "ci")
                   + inv("s", "sn") + tri("sn", "ci", "cb", "s", "k") + inv("sn", "Q"),
    "DFF_WEAK": CLOCKS + inv("D", "dn") + gate("dn", "m", "ci", "cb") + inv("m", "mn") + inv("mn", "m", weak=True)
                + gate("mn", "s", "cb", "ci") + inv("s", "sn") + inv("sn", "s", weak=True) + inv("sn", "Q"),
    "DFF_DYNAMIC": [T("p", "D", VDD, "u"), T("p", "CK", "u", "a"), T("n", "D", GND, "a"),
                    T("p", "CK", VDD, "b"), T("n", "a", "b", "v"), T("n", "CK", "v", GND),
                    T("p", "b", VDD, "qn"), T("n", "CK", "qn", "w"), T("n", "b", "w", GND)] + inv("qn", "Q"),
}  # fmt: skip


@dataclass
class Layout:
    name: str
    width: int  # columns
    rows: int  # of the grid; 0 is ground, rows - 1 the supply
    gates: list[tuple]  # (transistor, column, first row, last row, columns that the gate is long)
    diffusion: list[tuple]  # (kind, first column, last column, first row, last row)
    poly: list[tuple]  # (net, column, first row, last row)
    contacts: list[tuple]  # (net, column, row, "p", "n" or "poly")
    metal: dict[str, set]  # net -> edges ((x, y), (x, y)) of the first metal
    nodes: dict[str, set] = field(default_factory=dict)  # net -> grid points of the first metal


def columns(cell: list[T], rng: random.Random, tries: int = 40) -> list[tuple]:
    """Orders the transistors in columns (p, n), so that few of them need a gap and few gates have to be cut."""
    ps, ns = [t for t in cell if t.kind == "p"], [t for t in cell if t.kind == "n"]
    best = None
    for _ in range(tries):
        # pairs with the same gate first, then whatever is left over
        left, pairs = ns[:], []
        for p in rng.sample(ps, len(ps)):
            same = [n for n in left if n.gate == p.gate and n.weak == p.weak]
            kin = [n for n in left if {n.a, n.b} & {p.a, p.b} - {VDD, GND} and n.weak == p.weak]
            both = [n for n in kin if n in same]
            pick = both or same or [n for n in left if {n.a, n.b} == {p.a, p.b}] or [n for n in kin if n.weak == p.weak]
            n = rng.choice(pick) if pick else None
            if n:
                left.remove(n)
            pairs.append((p, n))
        pairs += [(None, n) for n in left]
        state = [(p, n, rng.random() < 0.5, rng.random() < 0.5) for p, n in pairs]
        rng.shuffle(state)

        def cost(s):
            total, last, spans = 0.0, {}, {}
            for k, (p, n, fp, fn) in enumerate(s):
                gap = False
                for t, f, row in ((p, fp, "p"), (n, fn, "n")):
                    if t is None:
                        last[row] = None
                        continue
                    a, b = (t.b, t.a) if f else (t.a, t.b)
                    if k and last.get(row) not in (None, a):
                        gap = True
                    last[row] = b
                    for x in (a, b, t.gate):
                        if x not in (VDD, GND):
                            lo, hi = spans.get(x, (k, k))
                            spans[x] = min(lo, k), max(hi, k)
                total += 2.0 * gap + (0.8 if p and n and p.gate != n.gate else 0)
            return total + 0.25 * sum(hi - lo for lo, hi in spans.values())

        now, heat = cost(state), 2.0
        for step in range(300 * len(state)):
            heat = 2.0 * (1 - step / (300 * len(state))) + 0.02
            new, r = state[:], rng.random()
            i, j = rng.randrange(len(new)), rng.randrange(len(new))
            if r < 0.35:
                new[i], new[j] = new[j], new[i]
            elif r < 0.55:
                new.insert(j, new.pop(i))
            elif r < 0.65:
                lo, hi = sorted((i, j))
                new[lo : hi + 1] = [(p, n, not fp, not fn) for p, n, fp, fn in reversed(new[lo : hi + 1])]
            else:
                p, n, fp, fn = new[i]
                new[i] = (p, n, fp ^ (r < 0.9), fn ^ (r > 0.75))
            then = cost(new)
            if then <= now or rng.random() < math.exp((now - then) / heat):
                state, now = new, then
        if best is None or now < best[0]:
            best = now, state
    return best[1]


def layout(name: str, cell: list[T], rng: random.Random, rows: int = 11, wn: int = 3, wp: int = 3) -> Layout | None:
    """Columns, contacts and the wires of the first metal. None if the wires did not fit."""
    order = columns(cell, rng)
    pins = {x for t in cell for x in (t.gate, t.a, t.b) if x[0].isupper()}
    low, high = range(1, 1 + wn), range(rows - 1 - wp, rows - 1)  # rows of the diffusions
    middle = range(1 + wn, rows - 1 - wp)
    gates, diffusion, poly, regions, taps = [], [], [], [], []
    x, last, runs = 0, {"p": None, "n": None}, {"p": None, "n": None}
    for k, (p, n, fp, fn) in enumerate(order):
        ends = {}
        for t, f, kind in ((p, fp, "p"), (n, fn, "n")):
            ends[kind] = None if t is None else (t.b, t.a) if f else (t.a, t.b)
        if k and any(ends[q] and last[q] not in (None, ends[q][0]) for q in "pn"):
            x += 2
            for q in "pn":  # one of the rows may go on across the gap
                if last[q] is not None and ends[q] and last[q] != ends[q][0]:
                    diffusion.append((q, *runs[q]))
                    last[q] = None
        long = bool((p and p.weak) or (n and n.weak))
        g, right = (x + 2, x + 4) if long else (x + 1, x + 2)
        for t, q in ((p, "p"), (n, "n")):
            if t is None:
                if last[q] is not None:
                    diffusion.append((q, *runs[q]))
                    last[q] = None
                continue
            if last[q] is None:
                runs[q] = (x, right)
                regions.append((q, x, ends[q][0]))
            elif ends[q][0] == last[q] and regions and all(r[:2] != (q, x) for r in regions):  # the gap was crossed
                pass
            runs[q] = (runs[q][0], right)
            regions.append((q, right, ends[q][1]))
            last[q] = ends[q][1]
            r = high if q == "p" else low
            gates.append((t, g, r[0], r[-1], 3 if long else 1))
        if p and n and p.gate == n.gate:
            poly.append((p.gate, g, low[0], high[-1]))
            taps.append((p.gate, [(g, y) for y in middle]))
        else:
            if p:
                poly.append((p.gate, g, middle[-1], high[-1]))
                taps.append((p.gate, [(g, middle[-1])]))
            if n:
                poly.append((n.gate, g, low[0], middle[0]))
                taps.append((n.gate, [(g, middle[0])]))
        x = right
    for q in "pn":
        if last[q] is not None:
            diffusion.append((q, *runs[q]))
    diffusion = [(q, a, b, *((high[0], high[-1]) if q == "p" else (low[0], low[-1]))) for q, a, b in diffusion]
    width = x + 1
    # what has to be connected: groups of grid points, one of each group
    blocked, contacts, metal = set(), [], {VDD: set(), GND: set()}
    groups: dict[str, list] = {}
    for q, col, net in regions:
        r = high if q == "p" else low
        if net in (VDD, GND):
            a, b = ((col, rows - 1), (col, rows - 2)) if q == "p" else ((col, 0), (col, 1))
            metal[net].add((a, b))
            contacts.append((net, *b, q))
            blocked.add(b)
        else:
            groups.setdefault(net, []).append((q, [(col, y) for y in r]))
    for net, points in taps:
        groups.setdefault(net, []).append(("poly", points))
    groups = {net: g for net, g in groups.items() if len(g) > 1 or net in pins}
    wires = route(groups, pins, blocked, width, rows, rng)
    if wires is None:
        return None
    nodes = {}
    for net, (edges, touched) in wires.items():
        metal[net] = edges
        contacts += [(net, *point, kind) for kind, point in touched]
        nodes[net] = {q for e in edges for q in e} | {point for _, point in touched}
    return Layout(name, width, rows, gates, diffusion, poly, contacts, metal, nodes)


def route(groups, pins, blocked, width, rows, rng, rounds=60):
    """Every net gets a tree on the grid; two nets that want the same point pay more and more for it."""
    history, use, trees = {}, {}, {}
    inside = lambda q: 0 <= q[0] < width and 1 <= q[1] <= rows - 2 and q not in blocked  # noqa: E731
    names = sorted(groups)
    for turn in range(rounds):
        press = 0.5 * 1.35**turn
        rng.shuffle(names)
        for net in names:
            if net in trees and turn and all(use.get(q, 0) < 2 for q in trees[net][2]):
                continue
            if net in trees:
                for q in trees[net][2]:
                    use[q] -= 1
            price = lambda q: (1 + history.get(q, 0)) * (1 + press * use.get(q, 0))  # noqa: E731, B023
            todo = [(k, [q for q in points if inside(q)]) for k, points in groups[net]]
            if any(not points for _, points in todo):
                return None
            todo.sort(key=lambda g: len(g[1]))
            kind, points = todo.pop(0)
            tree, edges, touched = set(), set(), []
            start = {q: price(q) for q in points}
            first = kind
            goals = todo[:]
            free = net in pins  # a pin needs a point without a contact, for the via
            while goals or (free and not (tree - {p for _, p in touched})):
                heap = [(c, q) for q, c in (start.items() if not tree else ((q, 0.0) for q in tree))]
                dist, back = {q: c for c, q in heap}, {}
                heapq.heapify(heap)
                targets = {q: g for g in goals for q in g[1]}
                hit = None
                while heap:
                    d, q = heapq.heappop(heap)
                    if d > dist[q]:
                        continue
                    if targets and q in targets:
                        hit = q
                        break
                    if not targets and (q in back) and q not in tree:
                        hit = q
                        break
                    for s in ((q[0] + 1, q[1]), (q[0] - 1, q[1]), (q[0], q[1] + 1), (q[0], q[1] - 1)):
                        if inside(s) and s not in tree:
                            e = d + price(s)
                            if e < dist.get(s, 1e18):
                                dist[s], back[s] = e, q
                                heapq.heappush(heap, (e, s))
                if hit is None:
                    return None
                path = [hit]
                while path[-1] in back:
                    path.append(back[path[-1]])
                if not tree:
                    touched.append((first, path[-1]))
                edges |= {tuple(sorted(e)) for e in zip(path, path[1:])}
                tree |= set(path)
                if targets:
                    touched.append((targets[hit][0], hit))
                    goals.remove(targets[hit])
            trees[net] = edges, touched, tree
            for q in tree:
                use[q] = use.get(q, 0) + 1
        over = [q for q, n in use.items() if n > 1]
        if not over:
            return {net: t[:2] for net, t in trees.items()}
        for q in over:
            history[q] = history.get(q, 0) + 1.0
    return None


def draw(c: Layout) -> str:
    """The cell as text, to look at it."""
    grid = [[" "] * (4 * c.width) for _ in range(2 * c.rows)]
    for _net, e in c.metal.items():
        for (x0, y0), (x1, y1) in e:
            for x in range(4 * x0, 4 * x1 + 1):
                grid[2 * y0][x] = "-"
            if y1 > y0:
                grid[2 * y0 + 1][4 * x0] = "|"
            if y1 < y0:
                grid[2 * y1 + 1][4 * x0] = "|"
    for _net, x, y, kind in c.contacts:
        grid[2 * y][4 * x] = {"p": "P", "n": "N", "poly": "O"}[kind]
    return "\n".join("".join(r) for r in reversed(grid))

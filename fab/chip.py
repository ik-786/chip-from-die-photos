"""A chip: cells in rows, wires, pads. Everything lies on one grid; see shapes() for the sizes."""

from __future__ import annotations

import ctypes
import os
import random
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from cells import CELLS, GND, VDD, Layout, layout
from synth import FUNCTIONS, Netlist, synthesize

HERE = Path(__file__).resolve().parent
PAD, GAP, RING = 10, 4, 9  # size of a pad, gap between two pads (at least), distance of the pads from the cells


def library() -> ctypes.CDLL:
    so, src = HERE / "pr.so", HERE / "pr.c"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        tmp = so.with_suffix(f".{os.getpid()}.tmp")  # built beside it, so that nobody loads half a file
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-ffp-contract=off", str(src), "-o", str(tmp)], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    lib.place.restype = ctypes.c_int64
    return lib


@dataclass
class Factory:
    """What the chips of one maker have in common."""

    seed: int
    metals: int = 2
    rows: int = 11  # of the grid, per cell
    channel: int = 6  # rows of the grid between two rows of cells; 0: they share their supply wires
    wn: int = 3
    wp: int = 3
    flipflop: str = "DFF_CLOCKED"
    gates: tuple = tuple(FUNCTIONS)

    def cells(self) -> dict[str, Layout]:
        out = {}
        names = [*self.gates, "BUF", "CLKBUF"] + ([self.flipflop] if self.flipflop != "NAND" else [])
        for name in names:
            best = None
            for k in range(300):
                got = layout(name, CELLS[name], random.Random(f"{self.seed} {name} {k}"), self.rows, self.wn, self.wp)
                if got and (best is None or got.width < best.width):
                    best = got
                if best and k >= (8 if len(CELLS[name]) < 14 else 14):
                    break
            if best is None:
                raise RuntimeError(f"no layout for {name}")
            out[name] = best
        return out


@dataclass
class Chip:
    factory: Factory
    cells: dict[str, Layout]
    netlist: Netlist
    width: int = 0  # of the grid
    height: int = 0
    placed: list = field(default_factory=list)  # (cell, x, y, mirrored, upside down)
    pads: dict = field(default_factory=dict)  # name -> (x, y) of the lower left corner
    metal: list = field(default_factory=list)  # per layer: {((x, y), (x, y)): net}
    vias: list = field(default_factory=list)  # per layer: {(x, y): net}, to the next layer
    contacts: dict = field(default_factory=dict)  # (x, y) -> (net, kind)
    wide: list = field(default_factory=list)  # (layer, x0, y0, x1, y1, net): supply wires


def turn(c: Layout, x, y, x0, y0, mirrored, down):
    return x0 + (c.width - 1 - x if mirrored else x), y0 + (c.rows - 1 - y if down else y)


def make(verilog: str, top: str, f: Factory, seed: int, full: float = 0.72, clock: str = "clk", effort: int = 400) -> Chip:
    lib, cells = library(), f.cells()
    area = {k: cells[k].width + 1 for k in f.gates}
    netlist = synthesize(verilog, top, area, f.flipflop)
    netlist.cells = [("CLKBUF" if k == "BUF" and pins["A"] == clock else k, pins) for k, pins in netlist.cells]
    chip = Chip(f, cells, netlist)
    pitch = f.rows + f.channel if f.channel else f.rows - 1
    total = sum(cells[k].width + 1 for k, _ in netlist.cells) / full
    rows = max(2, round((total / pitch) ** 0.5 * (1.0 if f.channel else 1.0)))
    room = int(np.ceil(total / rows))
    room = max(room, max(c.width + 1 for c in cells.values()) + 2)
    # the pads: names around the chip, the supply in the middle of the left and of the right side
    signals = list(netlist.ports)
    random.Random(f"pads {seed}").shuffle(signals)
    core_w, core_h = room, rows * pitch + (0 if f.channel else 1)
    n = len(signals) + 2
    side = max(-(-n // 4), 1)
    need = side * (PAD + GAP) + GAP
    inner_w, inner_h = max(core_w + 2 * RING, need), max(core_h + 2 * RING, need)
    chip.width, chip.height = inner_w + 2 * PAD, inner_h + 2 * PAD
    x0, y0 = PAD + (inner_w - core_w) // 2, PAD + (inner_h - core_h) // 2
    slots = []
    for s in range(4):
        for k in range(side):
            at = PAD + int((k + 0.5) * (inner_w if s % 2 == 0 else inner_h) / side) - PAD // 2
            slots.append([(at, 0), (chip.width - PAD, at), (at, chip.height - PAD), (0, at)][s])
    left = [q for q in slots if q[0] == 0]
    right = [q for q in slots if q[0] == chip.width - PAD]
    chip.pads = {"VDD": left[len(left) // 2], "GND": right[len(right) // 2]}
    rest = [q for q in slots if q not in chip.pads.values()]
    random.Random(f"slots {seed}").shuffle(rest)
    chip.pads |= dict(zip(signals, rest))
    # placement
    ids = {}
    pin = []  # (cell or -1 - pad, net, dx, dy)
    for k, (kind, pins) in enumerate(netlist.cells):
        for p, net in pins.items():
            pts = np.array(sorted(cells[kind].nodes[p]))
            pin.append((k, ids.setdefault(net, len(ids)), int(pts[:, 0].mean()), int(pts[:, 1].mean())))
    fx, fy = [], []
    for name in signals:
        px, py = chip.pads[name]
        pin.append((-1 - len(fx), ids[name], 0, 0))
        fx.append(px + PAD // 2 - x0)
        fy.append(py + PAD // 2 - y0)
    arr = lambda v: (ctypes.c_int * len(v))(*v)  # noqa: E731
    m = len(netlist.cells)
    row, x = (ctypes.c_int * m)(), (ctypes.c_int * m)()
    cost = lib.place(m, len(ids), rows, pitch, room, len(pin), arr([cells[k].width + 1 for k, _ in netlist.cells]), arr([p[0] for p in pin]),
                     arr([p[1] for p in pin]), arr([p[2] for p in pin]), arr([p[3] for p in pin]), arr(fx), arr(fy), ctypes.c_uint64(seed),
                     ctypes.c_int64(effort * m), ctypes.c_double(60.0), ctypes.c_double(0.7), row, x)  # fmt: skip
    # the gaps that are left over are spread over the row
    used = [sum(cells[netlist.cells[k][0]].width + 1 for k in range(m) if row[k] == r) for r in range(rows)]
    order = [sorted((k for k in range(m) if row[k] == r), key=lambda k: x[k]) for r in range(rows)]
    rng = random.Random(f"gaps {seed}")
    for r in range(rows):
        extra = sorted(rng.randrange(0, room - used[r] + 1) for _ in order[r])
        for k, e in zip(order[r], extra):
            x[k] += e
    for k, (kind, _) in enumerate(netlist.cells):
        chip.placed.append((kind, x0 + x[k], y0 + row[k] * pitch, rng.random() < 0.5, bool(not f.channel and row[k] % 2)))
    wire(chip, lib, ids, x0, y0, room, rows, pitch)
    prune(chip)
    chip.cost = cost
    return chip


def wire(chip: Chip, lib, ids, x0, y0, room, rows, pitch):
    f, w, h, layers = chip.factory, chip.width, chip.height, chip.factory.metals
    owner = np.full((layers, h, w), -1, np.int32)
    novia = np.zeros((layers, h, w), np.uint8)
    chip.metal = [{} for _ in range(layers)]
    chip.vias = [{} for _ in range(layers - 1)]
    terms = {}
    for (kind, cx, cy, mir, down), (_, pins) in zip(chip.placed, chip.netlist.cells):
        c = chip.cells[kind]
        spot = lambda q, c=c, cx=cx, cy=cy, mir=mir, down=down: turn(c, *q, cx, cy, mir, down)  # noqa: E731
        k = len(terms)
        for net, edges in c.metal.items():
            name = net if net in (VDD, GND) else pins.get(net, f"{kind} {cx} {cy} {net}")
            for a, b in edges:
                chip.metal[0][tuple(sorted((spot(a), spot(b))))] = name
            for q in c.nodes.get(net, set()) | {q for e in edges for q in e}:
                u, v = spot(q)
                owner[0, v, u] = ids[pins[net]] if net in pins else -2
        for net, u, v, what in c.contacts:
            q = spot((u, v))
            chip.contacts[q] = (net if net in (VDD, GND) else pins.get(net, f"{kind} {cx} {cy} {net}"), what)
            novia[0, q[1], q[0]] = 1
        for p, net in pins.items():
            terms.setdefault(net, []).append([spot(q) for q in c.nodes[p]])
    # supply: a wire below and above every row of cells, together at the left and at the right
    a, b = x0 - 6, x0 + room + 3
    bars = {VDD: (a - 1, a + 1), GND: (b + 1, b + 3)}
    lines = {}
    for r in range(rows):
        for y, net in ((0, GND), (f.rows - 1, VDD)):
            down = not f.channel and r % 2
            lines[y0 + r * pitch + (f.rows - 1 - y if down else y)] = net
    top, low = max(lines), min(lines)
    for y, net in lines.items():
        u, v = (bars[VDD][0], x0 + room) if net == VDD else (x0 - 1, bars[GND][1])
        chip.wide.append((0, u, y, v, y, net))
        owner[0, y, u : v + 1] = -2
        novia[0, y, u : v + 1] = 1
        for q in range(bars[net][0], bars[net][1] + 1):
            chip.vias[0][(q, y)] = net
    for net, (u, v) in bars.items():
        px, py = chip.pads[net.upper()]
        mid = py + PAD // 2
        lo, hi = min(low, mid - 1), max(top, mid + 1)
        chip.wide += [(1, q, lo, q, hi, net) for q in range(u, v + 1)]
        owner[1, lo - 1 : hi + 2, u - 1 : v + 2] = -2  # wide metal wants more room
        novia[1, lo : hi + 1, u : v + 1] = 1
        novia[0, lo : hi + 1, u : v + 1] = 1
        s, e = (PAD - 1, u) if net == VDD else (v, w - PAD)
        for y in range(mid - 1, mid + 2):
            chip.wide.append((1, s, y, e, y, net))
            owner[1, y - 1 : y + 2, s : e + 1] = -2
    for name, (px, py) in chip.pads.items():
        net = ids.get(name, -2)
        owner[1:, max(py - 1, 0) : py + PAD + 1, max(px - 1, 0) : px + PAD + 1] = -2  # one way out, in the middle
        owner[1:, py : py + PAD, px : px + PAD] = net if net >= 0 else -2
        owner[0, py : py + PAD, px : px + PAD] = -2
        novia[:, py : py + PAD, px : px + PAD] = 1
        if net >= 0:
            mid = PAD // 2
            inner = (
                [(px + mid, PAD - 1)]
                if py == 0
                else [(px + mid, h - PAD)]
                if py == h - PAD
                else [(PAD - 1, py + mid)]
                if px == 0
                else [(w - PAD, py + mid)]
            )
            (u, v), (du, dv) = inner[0], ((0, 1) if py == 0 else (0, -1) if py == h - PAD else (1, 0) if px == 0 else (-1, 0))
            owner[1:, v + dv, u + du] = net
            terms.setdefault(name, []).append([(*q, layers - 1) for q in inner])
    nets = sorted(ids, key=ids.get)
    first, node, term = [0], [], [0]
    for net in nets:
        for t in terms[net]:
            node += [(q[2] if len(q) > 2 else 0) * w * h + q[1] * w + q[0] for q in t]
            first.append(len(node))
        term.append(len(first) - 1)
    step = [3, 5, 6, 3, 3, 6][: 2 * layers] if layers > 2 else [3, 6, 6, 3]
    most = 400000
    on, oa, ob = ((ctypes.c_int * most)() for _ in range(3))
    arr = lambda v: (ctypes.c_int * len(v))(*v)  # noqa: E731
    got = lib.route(w, h, layers, owner.ctypes.data_as(ctypes.c_void_p), novia.ctypes.data_as(ctypes.c_void_p), len(nets), arr(term), arr(first),
                    arr(node), arr(step), 7, 80, on, oa, ob, most)  # fmt: skip
    if got < 0:
        raise RuntimeError(f"wires: {got} " + (nets[-1000000 - got] if got <= -1000000 else ""))
    for k in range(got):
        net, (la, ya, xa), (lb, yb, xb) = nets[on[k]], *(np.unravel_index(q, (layers, h, w)) for q in (oa[k], ob[k]))
        a, b = (int(xa), int(ya)), (int(xb), int(yb))
        if la == lb:
            chip.metal[la][tuple(sorted((a, b)))] = net
        else:
            chip.vias[min(la, lb)][a] = net


def prune(chip: Chip) -> int:
    """Takes away what leads nowhere: afterwards a wire ends only at a contact, a via or a pad."""
    gone = 0
    for k, wires in enumerate(chip.metal):
        fixed = set(chip.contacts) if k == 0 else set()
        for v in chip.vias[max(k - 1, 0) : k + 1]:
            fixed |= set(v)
        for layer, x0, y0, x1, y1, _ in chip.wide:
            if layer == k:
                fixed |= {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
        if k:
            fixed |= {(x + i, y + j) for x, y in chip.pads.values() for i in range(PAD) for j in range(PAD)}
        ends = {}
        for e in wires:
            for q in e:
                ends.setdefault(q, set()).add(e)
        todo = [q for q, e in ends.items() if len(e) == 1 and q not in fixed]
        while todo:
            q = todo.pop()
            if q in fixed or len(ends[q]) != 1:
                continue
            e = ends[q].pop()
            del wires[e]
            gone += 1
            other = e[1] if e[0] == q else e[0]
            ends[other].discard(e)
            if len(ends[other]) == 1:
                todo.append(other)
    return gone

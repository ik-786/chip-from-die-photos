"""Would the outputs show it if something in the circuit were wrong? Every net of every chip is held high, and then low, and the
input signals of the case have to give another output. All faults are simulated at once: every bit of the numbers is another
faulty chip. A few gates are superfluous: whatever happens to them, no input can show it. Where many faults stay hidden, a long
run of random inputs tells the superfluous gates from bad inputs.

    python dev/check_inputs.py            # all chips
    python dev/check_inputs.py uart

Needs what dev/make_chips.py needs.
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "dev"), str(ROOT / "fab")]

import stimuli  # noqa: E402
import truth  # noqa: E402
from make_chips import CHIPS, layout  # noqa: E402
from synth import FUNCTIONS, Netlist, synthesize  # noqa: E402

BUFFERS = {"BUF": "A", "CLKBUF": "A", "INV2": "!A"}


def compiled(expr: str):
    e = re.sub(r"!\s*(\(|\w)", r"~\1", expr).replace("*", "&").replace("+", "|")
    return eval("lambda M, " + ", ".join(sorted(set(re.findall(r"[A-D S]", expr)) - {" "})) + f": ({e}) & M")  # noqa: S307


def undetected(n: Netlist, rows: list[dict[str, int]], widths: dict[str, int], graded_from: int = 2) -> list[str]:
    f = {k: compiled(v) for k, v in {**FUNCTIONS, **BUFFERS}.items()}
    drives = {}
    for kind, pins in n.cells:
        drives[pins["Q" if kind.startswith("DFF") else "Y"]] = kind, pins
    state = {q for q, (kind, _) in drives.items() if kind.startswith("DFF")}
    order, seen = [], set()

    def visit(net):
        stack = [(net, False)]
        while stack:
            x, done = stack.pop()
            if done:
                order.append(x)
                continue
            if x in seen or x not in drives or x in state:
                continue
            seen.add(x)
            stack.append((x, True))
            stack += [(p, False) for pin, p in drives[x][1].items() if pin != "Y"]

    for net in list(drives):
        visit(net)
    for q in state:
        visit(drives[q][1]["D"])
    faults = [(x, v) for x in sorted(drives) for v in (0, 1)]
    width = len(faults) + 1
    M = (1 << width) - 1
    low = {x: M for x in drives}
    high = {x: 0 for x in drives}
    for k, (x, v) in enumerate(faults):
        if v:
            high[x] |= 1 << (k + 1)
        else:
            low[x] &= ~(1 << (k + 1))
    v = {q: high[q] for q in state}
    outs = [p for p, d in n.ports.items() if d == "output"]
    found = 0
    for t, row in enumerate(rows):
        for name, x in row.items():
            for k in range(widths[name]):
                v[name if widths[name] == 1 else f"{name}{k}"] = M if x >> k & 1 else 0
        v["clk"] = 0
        for x in order:
            kind, pins = drives[x]
            v[x] = f[kind](M, *(v[pins[p]] for p in sorted(pins) if p != "Y")) & low[x] | high[x]
        if t >= graded_from:
            for o in outs:
                good = M if v[o] & 1 else 0
                found |= v[o] ^ good
        new = {q: v[drives[q][1]["D"]] & low[q] | high[q] for q in state}
        v.update(new)
    return [f"{x} stuck at {b}" for k, (x, b) in enumerate(faults) if not found >> (k + 1) & 1]


def longer(rows: list[dict[str, int]], widths: dict[str, int], cycles: int = 15000) -> list[dict[str, int]]:
    """The same inputs, and then random ones, with a reset or a start now and then."""
    r, rare = random.Random(1), {"rst": 0.01, "start": 0.2}
    draw = {
        k: (lambda k=k: int(r.random() < rare[k])) if k in rare else (lambda b=b: r.getrandbits(b)) for k, b in widths.items()
    }
    return rows + [{k: f() for k, f in draw.items() if k != "clk"} for _ in range(cycles)]


def main() -> int:
    bad = 0
    for name in sys.argv[1:] or CHIPS:
        chip, factory = layout(name, CHIPS[name]), CHIPS[name]
        rows = getattr(stimuli, name)(factory.seed)
        text = (ROOT / "fab" / "designs" / f"{name}.v").read_text()
        netlist = chip.netlist
        if factory.flipflop == "NAND":  # the same gates, but with one cell in place of six
            netlist = synthesize(text, name, {k: chip.cells[k].width + 1 for k in factory.gates}, "DFF_CLOCKED")
        widths = {p: bits for p, direction, bits in truth.ports(text, name) if direction == "input"}
        missed = [m for m in undetected(netlist, rows, widths) if not m.startswith("i_clk")]  # the clock is not simulated
        faults = 2 * len(netlist.cells) - 2
        print(
            f"{name:10s} {len(rows)} cycles show {faults - len(missed)} of {faults} faults{', not ' if missed else ''}{', '.join(missed[:4])}",
            flush=True,
        )
        if len(missed) > 0.05 * faults:
            useless = [m for m in undetected(netlist, longer(rows, widths), widths) if m in missed]
            print(
                f"{'':10s} random inputs for 15,000 more cycles do not show {len(useless)} of these {len(missed)} either",
                flush=True,
            )
            bad += len(missed) - len(useless) > 0.05 * faults
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())

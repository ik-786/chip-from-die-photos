"""Does the drawing of every chip do what its Verilog says? Two programs that know nothing of fab/ or of each other look at it:

- KLayout extracts the transistors from the rectangles of the drawing, and its netlist comparer (LVS) finds the same circuit as
  the one that was synthesised;
- the transistors that KLayout found are simulated as switches, and give the stored output, which comes from a simulation of the
  Verilog, in every cycle.

    python dev/check_layouts.py               # all chips
    python dev/check_layouts.py uart gcd      # some of them

Needs what dev/make_chips.py needs, and klayout.
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import klayout.db as kdb

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "dev"), str(ROOT / "fab"), str(ROOT / "tests")]

from cases import unpack  # noqa: E402
from cells import CELLS  # noqa: E402
from chip import PAD, Chip  # noqa: E402
from make_chips import CHIPS, EXAMPLES, HIDDEN, SHOWN, layout  # noqa: E402
from shapes import shapes  # noqa: E402
from switches import Switches  # noqa: E402

UNIT = 1000  # of the database, in a step of the grid
LONG, SHORT = 3.0, 1.0  # the two lengths of a gate, as the comparer gets them


def extract(chip: Chip) -> kdb.Netlist:
    """Transistors and nets, from nothing but rectangles and the names of the pads."""
    drawing = kdb.Layout()
    drawing.dbu = 1 / UNIT
    top, ids = drawing.create_cell("TOP"), {}
    box = lambda *q: kdb.Box(*(round(v * UNIT) for v in q))  # noqa: E731
    for n, (name, rectangles) in enumerate(shapes(chip).items()):
        ids[name] = drawing.layer(n, 0)
        for r in rectangles:
            top.shapes(ids[name]).insert(box(*r))
    names, pads = drawing.layer(98, 0), drawing.layer(99, 0)
    for name, (x, y) in chip.pads.items():
        top.shapes(pads).insert(box(x + 1, y + 1, x + PAD - 2, y + PAD - 2))
        top.shapes(names).insert(
            kdb.Text(name, kdb.Trans(round((x + PAD / 2 - 0.5) * UNIT), round((y + PAD / 2 - 0.5) * UNIT)))
        )
    x = kdb.LayoutToNetlist(kdb.RecursiveShapeIterator(drawing, top, []))
    layer = {name: x.make_polygon_layer(i, name) for name, i in ids.items()}
    text, through = x.make_text_layer(names, "names"), x.make_polygon_layer(pads, "pads")
    ends = {}
    for q in "np":
        gate, ends[q] = layer[f"{q}diff"] & layer["poly"], layer[f"{q}diff"] - layer["poly"]
        x.register(gate, f"{q}gate")
        x.register(ends[q], f"{q}end")
        x.extract_devices(kdb.DeviceExtractorMOS3Transistor(f"{q.upper()}MOS"), {"SD": ends[q], "G": gate, "P": layer["poly"]})
    metals = [layer[f"metal{k}"] for k in range(1, chip.factory.metals + 1)]
    for part in (*ends.values(), layer["poly"], layer["contact"], through, *metals):
        x.connect(part)
    for part in (*ends.values(), layer["poly"], metals[0]):
        x.connect(layer["contact"], part)
    for k, (below, above) in enumerate(zip(metals, metals[1:]), 1):
        via = layer[f"via{k}"]
        x.connect(via)
        x.connect(below, via)
        x.connect(via, above)
        x.connect(through, above)
    x.connect(metals[-1], text)
    x.extract_netlist()
    return x.netlist().dup()


def synthesised(chip: Chip) -> kdb.Netlist:
    """The transistors of the cells that the synthesis has chosen."""
    netlist, kinds, nets, top = kdb.Netlist(), {}, {}, kdb.Circuit()
    for q in "np":
        kinds[q] = kdb.DeviceClassMOS3Transistor()
        kinds[q].name = f"{q.upper()}MOS"
        netlist.add(kinds[q])
    top.name = "TOP"
    netlist.add(top)
    for i, (cell, pins) in enumerate(chip.netlist.cells):
        for t in CELLS[cell]:
            device = top.create_device(kinds[t.kind])
            for terminal, end in (("S", t.a), ("D", t.b), ("G", t.gate)):
                name = pins[end] if end in pins else {"vdd": "VDD", "gnd": "GND"}.get(end) or f"{i}.{end}"
                if name not in nets:
                    nets[name] = top.create_net(name)
                device.connect_terminal(terminal, nets[name])
            device.set_parameter("L", LONG if t.weak else SHORT)
            device.set_parameter("W", 1.0)
    return netlist


def simulate(circuit: kdb.Circuit, folder: Path) -> int:
    """How many outputs differ from the stored ones."""
    kinds = {p["pad"]: p["kind"] for p in csv.DictReader(open(folder / "pads.csv"))}
    ts = []
    for d in circuit.each_device():
        gate, a, b = (d.net_for_terminal(k).expanded_name() for k in ("G", "S", "D"))
        ts.append((d.device_class().name[0].lower(), gate, a, b, d.parameter("L") > (LONG + SHORT) / 2))
    s = Switches(ts, [p for p, kind in kinds.items() if kind == "input"], "VDD", "GND")
    wrong = 0
    for given, wanted in zip(csv.DictReader(open(folder / "inputs.csv")), csv.DictReader(open(folder / "expected.csv"))):
        s.set(clk=0, **{p: int(v) for p, v in given.items()})
        wrong += sum(v != "-" and s.value[p] != int(v) for p, v in wanted.items())
        s.set(clk=1)
    return wrong


def job(name: str) -> tuple[bool, str]:
    t = time.time()
    chip = layout(name, CHIPS[name])
    drawn, wanted = extract(chip), synthesised(chip)
    circuit = drawn.circuit_by_name("TOP")
    for d in circuit.each_device():
        d.set_parameter("L", LONG if d.parameter("L") > 1.0 else SHORT)
        d.set_parameter("W", 1.0)
    compare = kdb.NetlistComparer()
    compare.max_branch_complexity, compare.max_depth = 2000, 50
    equal = compare.compare(drawn, wanted)
    with tempfile.TemporaryDirectory(prefix="chip_") as tmp:
        folder = Path(tmp)
        if name in SHOWN:
            folder = EXAMPLES / SHOWN[name]
        else:
            unpack(HIDDEN / name, folder, everything=True)
        wrong = simulate(circuit, folder)
    count = sum(1 for _ in circuit.each_device()), sum(1 for _ in circuit.each_net())
    what = f"{count[0]} transistors, {count[1]} nets, {'the same circuit' if equal else 'ANOTHER CIRCUIT'}, {wrong or 'no'} wrong outputs"
    return equal and not wrong, f"{name:10s} {what}  ({time.time() - t:.0f} s)"


def main() -> int:
    names, bad = sys.argv[1:] or [*CHIPS], 0
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for ok, line in pool.map(job, names):
            print(line, flush=True)
            bad += not ok
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())

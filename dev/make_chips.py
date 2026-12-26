"""Makes the chips of the task: from the Verilog in fab/designs to the photographs.

    python dev/make_chips.py                  # all chips: the examples and the hidden ones
    python dev/make_chips.py uart gcd         # some of them
    python dev/make_chips.py --check uart     # makes them again and compares them with what is stored

Needs yowasp-yosys, numpy, Pillow and gcc. A chip takes two to five minutes.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import random
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "fab"), str(ROOT / "tests")]

from case import write  # noqa: E402
from chip import Chip, Factory, make  # noqa: E402
from photos import Look  # noqa: E402

EXAMPLES = ROOT / "environment" / "app" / "examples"
HIDDEN = ROOT / "tests" / "chips"
CACHE = ROOT / "results" / "layouts"  # layouts that have been made already

CLOCKED, WEAK, DYNAMIC = "DFF_CLOCKED", "DFF_WEAK", "DFF_DYNAMIC"
# Three makers of chips for the examples, fifteen others for the test. Metals, rows of a cell, rows between cells, widths of
# the transistors, flip-flops; the seed also draws the cells of the library.
CHIPS = {
    "counter": Factory(101, flipflop=CLOCKED),
    "uart": Factory(102, metals=3, channel=0, flipflop=WEAK),
    "lock": Factory(103, flipflop=DYNAMIC, channel=7),
    "traffic": Factory(201, flipflop=WEAK, channel=7),
    "dice": Factory(202, flipflop="NAND"),
    "crc": Factory(203, metals=3, channel=0, flipflop=CLOCKED),
    "gcd": Factory(204, flipflop=WEAK, rows=12, wp=4),
    "morse": Factory(205, metals=3, channel=0, flipflop=DYNAMIC),
    "elevator": Factory(206, metals=3, channel=0, rows=12, wp=4, flipflop=CLOCKED),
    "stopwatch": Factory(207, flipflop=DYNAMIC),
    "nim": Factory(208, metals=3, channel=0, flipflop="NAND"),
    "servo": Factory(209, metals=3, channel=0, rows=12, wp=4, flipflop=WEAK),
    "cipher": Factory(210, flipflop=DYNAMIC, channel=7),
    "root": Factory(211, metals=3, channel=0, flipflop=WEAK),
    "sine": Factory(212, flipflop=CLOCKED, channel=7),
    "sorter": Factory(213, metals=3, channel=0, rows=12, wp=4, flipflop=DYNAMIC),
    "multiply": Factory(214, metals=3, channel=0, flipflop=CLOCKED),
    "cpu": Factory(215, metals=3, channel=0, flipflop="NAND"),
}
SHOWN = {"counter": "example_1", "uart": "example_2", "lock": "example_3"}


def look(name: str) -> Look:
    """Every chip was under another microscope, and some have seen more dust than others."""
    r = random.Random(f"look {name}")
    near = round(r.uniform(0.7, 0.9), 2)
    return Look(
        pixels=round(r.uniform(7.6, 8.7), 2), noise=round(r.uniform(5.5, 8.0), 1), focus=(near, round(near + r.uniform(0.2, 0.4), 2)),
        bend=round(r.choice((-1, 1)) * r.uniform(0.002, 0.005), 4), dust=r.randint(8, 11), flakes=r.randint(2, 4), scratches=r.randint(1, 2), dirt=r.randint(1, 2),
    )  # fmt: skip


def layout(name: str, factory: Factory) -> Chip:
    """Layouts are kept, because they take longest. They depend on the design, the factory and the program."""
    text = (ROOT / "fab" / "designs" / f"{name}.v").read_text()
    code = "".join((ROOT / "fab" / f).read_text() for f in ("cells.py", "synth.py", "chip.py", "pr.c"))
    file = CACHE / f"{name}_{hashlib.sha256((text + repr(factory) + code).encode()).hexdigest()[:16]}.pkl"
    if file.exists():
        return pickle.loads(file.read_bytes())
    chip = make(text, name, factory, factory.seed)
    CACHE.mkdir(parents=True, exist_ok=True)
    file.write_bytes(pickle.dumps(chip))
    return chip


def produce(name: str, folder: Path, factory: Factory | None = None, camera: Look | None = None) -> dict:
    """The files of one case; returns what nobody is told."""
    factory = factory or CHIPS[name]
    text = (ROOT / "fab" / "designs" / f"{name}.v").read_text()
    return write(folder, name, text, layout(name, factory), camera or look(name), factory.seed)


def same(one: Path, two: Path) -> bool:
    files = [sorted(p.relative_to(d) for p in d.rglob("*") if p.is_file()) for d in (one, two)]
    return files[0] == files[1] and all((one / f).read_bytes() == (two / f).read_bytes() for f in files[0])


def job(name: str, check: bool) -> tuple[str, bool, float]:
    from cases import pack, unpack

    t = time.time()
    with tempfile.TemporaryDirectory(prefix="chip_") as tmp:
        folder, stored = Path(tmp) / name, Path(tmp) / "stored"
        produce(name, folder)
        shown = EXAMPLES / SHOWN[name] if name in SHOWN else None
        if check:
            if not shown:
                unpack(HIDDEN / name, stored, everything=True)
            return name, same(folder, shown or stored), time.time() - t
        if shown:
            shutil.rmtree(shown, ignore_errors=True)
            shutil.copytree(folder, shown)
        else:
            pack(folder, HIDDEN / name)
    return name, True, time.time() - t


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", metavar="NAME", choices=[*CHIPS, []])
    p.add_argument("--check", action="store_true")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    a = p.parse_args()
    bad = 0
    with ProcessPoolExecutor(a.jobs) as pool:
        for name, ok, seconds in pool.map(job, a.names or CHIPS, [a.check] * len(a.names or CHIPS)):
            print(f"{name:10s} {'ok' if ok else 'DIFFERENT'}  {seconds:.0f} s", flush=True)
            bad += not ok
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())

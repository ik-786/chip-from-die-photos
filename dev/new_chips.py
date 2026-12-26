"""Chips that nobody has seen: a design of the task, but from another maker (other cells, metals, flip-flops, another placement),
with other accidents, under another microscope.

    python dev/new_chips.py FOLDER FIRST [HOW_MANY]
    python scripts/run_local.py --score solution/read_chip.py FOLDER

The number decides everything. Needs what dev/make_chips.py needs, a chip takes two to six minutes.
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "dev"), str(ROOT / "fab"), str(ROOT / "tests")]

from cases import pack  # noqa: E402
from chip import Factory  # noqa: E402
from make_chips import CHIPS, look, produce  # noqa: E402


def draw(number: int) -> tuple[str, Factory]:
    r = random.Random(f"new chip {number}")
    design, metals, high = r.choice([*CHIPS]), r.choice((2, 3)), r.random() < 0.3
    flipflop = r.choice(("DFF_CLOCKED", "DFF_WEAK", "DFF_DYNAMIC", "NAND"))
    return design, Factory(
        1000 + number, metals, 12 if high else 11, 0 if metals == 3 else 7, wp=4 if high else 3, flipflop=flipflop
    )


def job(folder: Path, number: int) -> str:
    t = time.time()
    design, factory = draw(number)
    name = f"{design}_{number}"
    with tempfile.TemporaryDirectory(prefix="chip_") as tmp:
        try:
            produce(design, Path(tmp) / name, factory, look(name))
        except RuntimeError as e:  # no room for all wires
            return f"{name:15s} {e}"
        pack(Path(tmp) / name, folder / name)
    return f"{name:15s} {factory.metals} metals, {factory.flipflop}  {time.time() - t:.0f} s"


def main() -> None:
    folder, first = Path(sys.argv[1]), int(sys.argv[2])
    numbers = range(first, first + int((sys.argv[3:] or [1])[0]))
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for line in pool.map(job, [folder] * len(numbers), numbers):
            print(line, flush=True)


if __name__ == "__main__":
    main()

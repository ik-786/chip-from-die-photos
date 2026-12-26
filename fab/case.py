"""A case: the photos of one chip, its pads, and what is done with it."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import stimuli
import truth
from chip import PAD, Chip
from photos import Darkroom, Look
from PIL import Image
from riddles import Judge
from shapes import shapes

PIXEL = 0.1  # micrometres


def table(rows: list[list]) -> str:
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue()


def bits(rows: list[dict[str, int]], ports: list[tuple[str, int]]) -> tuple[list[str], list[list[int]]]:
    names = [n if w == 1 else f"{n}{k}" for n, w in ports for k in range(w)]
    return names, [[r.get(n, 0) >> k & 1 for n, w in ports for k in range(w)] for r in rows]


def write(folder: Path, name: str, verilog: str, chip: Chip, look: Look, seed: int, quality: int = 75, reset: int = 2) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "photos").mkdir(exist_ok=True)
    ports = truth.ports(verilog, name)
    rows = getattr(stimuli, name)(seed)
    names, values = bits(rows, [(n, w) for n, d, w in ports if d == "input" and n != "clk"])
    (folder / "inputs.csv").write_text(table([names, *values]))
    names, values = bits(truth.simulate(verilog, name, rows), [(n, w) for n, d, w in ports if d == "output"])
    values[:reset] = [["-"] * len(names) for _ in range(reset)]
    (folder / "expected.csv").write_text(table([names, *values]))
    kind, step_um = {"VDD": "supply", "GND": "supply"} | chip.netlist.ports, look.pixels * PIXEL
    (folder / "pads.csv").write_text(
        table(
            [
                ["pad", "kind", "x_um", "y_um"],
                *(
                    [p, kind[p], round((x + PAD / 2) * step_um, 1), round((y + PAD / 2) * step_um, 1)]
                    for p, (x, y) in sorted(chip.pads.items())
                ),
            ]
        )
    )
    d = Darkroom(shapes(chip), chip.width, chip.height, chip.factory.metals, look, seed, Judge(chip))
    log = [["photo", "layer", "x_um", "y_um"]]
    for step in d.steps:
        for k, (x, y, picture) in enumerate(d.session(step)):
            file = f"{step}_{k:02d}.jpg"
            Image.fromarray(picture).save(folder / "photos" / file, quality=quality)
            log.append([file, step, round(x * step_um, 1), round(y * step_um, 1)])
    (folder / "photos.csv").write_text(table(log))
    return {"spots": d.spots, "taken": d.taken, "margin": d.margin, "truth": d.truth, "s": d.s, "hard": d.hard}

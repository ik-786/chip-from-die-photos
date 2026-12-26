"""The masks of a chip: rectangles in units of the grid."""

from __future__ import annotations

from chip import PAD, Chip, turn

WIRE, PADS, RAIL, POLY, HOLE, OVER = (
    0.23,
    0.31,
    0.36,
    0.22,
    0.20,
    0.42,
)  # half widths; OVER: poly over the edge of the diffusion


def shapes(chip: Chip) -> dict[str, list[tuple]]:
    """layer -> [(x0, y0, x1, y1)]; layers: ndiff, pdiff, poly, contact, metal1, via1, metal2, ..."""
    f = chip.factory
    out = {
        k: []
        for k in (
            "well",
            "ndiff",
            "pdiff",
            "poly",
            "contact",
            *(f"metal{k + 1}" for k in range(f.metals)),
            *(f"via{k + 1}" for k in range(f.metals - 1)),
        )
    }
    box = lambda x0, y0, x1, y1, r, s=None: (
        min(x0, x1) - r,
        min(y0, y1) - (r if s is None else s),
        max(x0, x1) + r,
        max(y0, y1) + (r if s is None else s),
    )  # noqa: E731
    for kind, cx, cy, mir, down in chip.placed:
        c = chip.cells[kind]
        at = lambda x, y, c=c, cx=cx, cy=cy, mir=mir, down=down: turn(c, x, y, cx, cy, mir, down)  # noqa: E731
        for q, a, b, lo, hi in c.diffusion:
            out[f"{q}diff"].append(box(*at(a, lo), *at(b, hi), 0.42))
        for _t, g, lo, hi, long in c.gates:
            out["poly"].append(box(*at(g, lo), *at(g, hi), POLY if long == 1 else 1.1, 0.42 + OVER))
        for _net, g, lo, hi in c.poly:
            out["poly"].append(box(*at(g, lo), *at(g, hi), POLY, POLY))
        for _net, x, y, what in c.contacts:
            if what == "poly":
                out["poly"].append(box(*at(x, y), *at(x, y), PADS + 0.04))
        a, b = at(-1, c.rows - 1 - f.wp - 1), at(c.width, c.rows - 1)
        out["well"].append((min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])))
    for x, y in chip.contacts:
        out["contact"].append(box(x, y, x, y, HOLE))
        out["metal1"].append(box(x, y, x, y, PADS))
    for k, wires in enumerate(chip.metal):
        for (x0, y0), (x1, y1) in wires:
            out[f"metal{k + 1}"].append(box(x0, y0, x1, y1, WIRE))
    for k, vias in enumerate(chip.vias):
        for x, y in vias:
            out[f"via{k + 1}"].append(box(x, y, x, y, HOLE))
            for m in (k + 1, k + 2):
                out[f"metal{m}"].append(box(x, y, x, y, PADS))
    for k, x0, y0, x1, y1, _net in chip.wide:
        out[f"metal{k + 1}"].append(box(x0, y0, x1, y1, RAIL if k == 0 else 0.5))
    for _name, (x, y) in chip.pads.items():
        for m in range(1, f.metals):
            out[f"metal{m + 1}"].append((x - 0.5, y - 0.5, x + PAD - 0.5, y + PAD - 0.5))
    return out

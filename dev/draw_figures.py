"""Draws the pictures of the README from what the reference finds in the photographs of the first example.

    python dev/draw_figures.py            # docs/chip.gif and docs/hidden.png

Needs numpy, scipy, OpenCV, Pillow and ffmpeg.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "solution"))
import read_chip as r  # noqa: E402

CASE = ROOT / "environment" / "app" / "examples" / "example_1"
W, H, LEFT, SIDE = 860, 540, 20, 500  # of the film; the chip is a square of SIDE pixels
GROUND, INK, SOFT = (13, 17, 23), (230, 237, 243), (139, 148, 158)
ONE, ZERO, FOUND = (255, 183, 51), (47, 84, 128), (255, 92, 138)
METALS = [(86, 182, 194), (224, 145, 86), (152, 195, 121)]
SHARP = 3  # bits behind the comma for the lines


def font(size: int, bold: bool = False):
    for file in (
        f"/usr/share/fonts/opentype/inter/Inter-{'SemiBold' if bold else 'Regular'}.otf",
        f"DejaVuSans{'-Bold' if bold else ''}.ttf",
    ):
        try:
            return ImageFont.truetype(file, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


BIG, TEXT, SMALL = font(26, True), font(16), font(13)


class Film:
    def __init__(self, folder: Path):
        self.folder, self.pictures = folder, r.Pictures(folder)
        self.layout = r.Layout(self.pictures)
        self.layout_wires = [set(m.wires) for m in self.layout.metals]
        self.hidden = [
            set(e for (j, *_), (extra, _) in self.layout.answers.items() if j == k for e in extra)
            for k in range(len(self.layout.metals))
        ]
        self.chip = r.Switches(
            self.layout.circuit(),
            {n: int(n == r.HIGH) for n, k in self.pictures.kind.items() if k == "supply"},
            [n for n, k in self.pictures.kind.items() if k == "input"],
        )
        pads = np.array(list(self.pictures.pad_at.values()))
        self.corner = pads.min(axis=0) - 7
        self.scale = SIDE / (np.ptp(pads, axis=0) + 14).max()
        self.frames: list[np.ndarray] = []
        self.words: tuple[str, list[str]] = "", []

    def at(self, x: float, y: float) -> tuple[int, int]:
        """The place of a point of the grid in the square, as OpenCV wants it."""
        return tuple(int(round(v * 2**SHARP)) for v in ((x - self.corner[0]) * self.scale, (y - self.corner[1]) * self.scale))

    def layer(self, name: str) -> np.ndarray:
        """A layer as it is put together, in the square."""
        m = self.pictures.m[name]
        q = r.FINE / self.scale
        move = np.array([[q, 0, self.corner[0] * r.FINE], [0, q, self.corner[1] * r.FINE]])
        m = cv2.warpAffine(
            cv2.GaussianBlur(m, (0, 0), 0.45 * q), move, (SIDE, SIDE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        )
        lo, hi = np.percentile(m[m > 0], [2, 99.7])
        grey = np.clip((m - lo) / (hi - lo), 0, 1)[..., None]
        return (grey * np.array([238, 236, 228]) + (1 - grey) * np.array(GROUND)).astype(np.uint8)

    def table(self, name: str):
        """The photographs one after the other, where the table says that they were taken."""
        rows = [p for p in csv.DictReader(open(self.folder / "photos.csv")) if p["layer"] == name]
        square = np.full((SIDE, SIDE, 3), GROUND, np.uint8)
        for p in rows:
            photo = cv2.imread(str(self.folder / "photos" / p["photo"]), cv2.IMREAD_GRAYSCALE)
            step = self.pictures.step
            x, y = (
                float(p["x_um"]) / r.PIXEL / step - self.pictures.off[0],
                -float(p["y_um"]) / r.PIXEL / step - self.pictures.off[1],
            )
            x, y = x - self.pictures.frame[0], y - self.pictures.frame[1]
            q = self.scale / step
            small = cv2.resize(photo, None, fx=q, fy=q, interpolation=cv2.INTER_AREA)
            small = cv2.copyMakeBorder(small, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=255)
            u, v = (int((c - k) * self.scale - n / 2) for c, k, n in zip((x, y), self.corner, small.shape[::-1]))
            a, b, c, d = max(u, 0), max(v, 0), min(u + small.shape[1], SIDE), min(v + small.shape[0], SIDE)
            square[b:d, a:c] = small[b - v : d - v, a - u : c - u, None]
            yield square.copy()

    def lines(self, square: np.ndarray, edges, colour, width: int = 2) -> None:
        for e in edges:
            a, b = r.ends_of(e)
            cv2.line(square, self.at(*a), self.at(*b), colour, width, cv2.LINE_AA, SHARP)

    def show(self, square: np.ndarray, times: int = 1, lamps=None) -> None:
        frame = np.full((H, W, 3), GROUND, np.uint8)
        frame[LEFT : LEFT + SIDE, LEFT : LEFT + SIDE] = square
        image = Image.fromarray(frame)
        d, x = ImageDraw.Draw(image), LEFT + SIDE + 28
        title, lines = self.words
        d.text((x, LEFT + 4), title, INK, BIG)
        for n, line in enumerate(lines):
            d.text((x, LEFT + 48 + 24 * n), line, SOFT, TEXT)
        if lamps:
            lamps(d, x)
        self.frames += [np.asarray(image)] * times

    def wires(self, colours: list, dim: float = 1.0) -> np.ndarray:
        """All layers of metal on the silicon, the wires in the given colours: one colour, or one for every net."""
        square = (self.back * dim).astype(np.uint8)
        for k, m in enumerate(self.layout.metals):
            if callable(colours[k]):
                groups: dict = {}
                for e in m.wires:
                    groups.setdefault(colours[k](k, r.ends_of(e)[0]), []).append(e)
                for colour, edges in sorted(groups.items()):
                    self.lines(square, edges, colour)
            else:
                self.lines(square, m.wires, colours[k])
        return square


def film(f: Film, out: Path) -> None:
    layers = [*f.pictures.layers]
    count = {k: sum(p["layer"] == k for p in csv.DictReader(open(f.folder / "photos.csv"))) for k in layers}
    f.words = (
        "Photographs",
        [
            f"{sum(count.values())} of them, {len(layers)} layers.",
            "Crooked, overlapping,",
            "dust on the chip,",
            "dirt on the camera.",
        ],
    )
    for square in f.table(layers[0]):
        f.show(square)
    f.show(square, 8)
    flat = {k: f.layer(k) for k in layers}
    names = {"metal3": "Metal 3", "metal2": "Metal 2", "metal1": "Metal 1", "poly": "Gates", "diffusion": "Silicon"}
    notes = {
        "metal2": ["Put together on one grid.", "Whoever is one step off", "gets another circuit."],
        "metal1": [
            "Etched away: the next layer.",
            "Wires half a step wide,",
            "contacts in them, and",
            "specks on top of them.",
        ],
        "poly": ["The gates of the transistors", "and the holes of the", "contacts."],
        "diffusion": ["Where a gate was, there is a", "gap. Dark: n, darker: p."],
    }
    last = square
    for k in layers:
        f.words = names[k], notes.get(k, [])
        for x in range(0, SIDE + 1, SIDE // 8):
            square = last.copy()
            square[:, :x] = flat[k][:, :x]
            square[:, max(x - 2, 0) : x] = ONE
            f.show(square)
        f.show(flat[k], 9)
        last = flat[k]
    wires, places = sum(map(len, f.layout_wires)), sum(bool(extra) for extra, _ in f.layout.answers.values())
    f.back = (flat["diffusion"] * 0.30 + flat["poly"] * 0.12).astype(np.uint8)
    f.words = (
        "The circuit",
        [
            f"{len(f.layout.transistors)} transistors,",
            f"{wires:,} pieces of wire,".replace(",", " ", 1),
            f"{places} hidden places (pink)",
            "completed so that the",
            "circuit makes sense.",
        ],
    )
    square = f.wires(METALS)
    for x in range(0, SIDE + 1, SIDE // 8):
        half = last.copy()
        half[:, :x] = square[:, :x]
        f.show(half)
    for edges in f.hidden:
        f.lines(square, edges, FOUND, 5)
    f.show(square, 16)
    f.words = "What does it do?", ["Every net high or low,", "cycle after cycle."]
    nets = f.layout._join_all(f.layout.at[0], f.layout.at[1:])
    names = {n: ps[0][0] for n, ps in f.layout._pads(nets).items()}
    value = lambda k, q: f.chip.value.get(names.get(nets.find((k, *q))) or str(nets.find((k, *q))), 0)  # noqa: E731
    colour = lambda k, q: ONE if value(k, q) else ZERO  # noqa: E731
    outputs = [p for p, kind in f.pictures.kind.items() if kind == "output"]
    rows = list(csv.DictReader(open(f.folder / "inputs.csv")))[:26]
    for n, row in enumerate(rows, 1):
        f.chip.set({r.CLOCK: 0} | {p: int(v) for p, v in row.items()})
        square = f.wires([colour] * len(f.layout.metals), 0.7)
        level = {**{p: int(v) for p, v in row.items()}, **{p: f.chip.value[p] for p in outputs}}

        def lamps(d, x, n=n, level=level):
            d.text((x, LEFT + 118), f"cycle {n}", INK, TEXT)
            for column, (head, pads) in enumerate((("inputs", [*rows[0]]), ("outputs", outputs))):
                d.text((x + 150 * column, LEFT + 152), head, SOFT, SMALL)
                for j, p in enumerate(pads):
                    y = LEFT + 178 + 26 * j
                    d.ellipse((x + 150 * column, y, x + 150 * column + 14, y + 14), ONE if level[p] else ZERO)
                    d.text((x + 150 * column + 24, y - 3), p, INK, TEXT)

        f.show(square, 3, lamps)
        f.chip.set({r.CLOCK: 1})
    f.show(square, 6, lamps)
    out.parent.mkdir(exist_ok=True)
    look = "split[a][b];[a]palettegen=max_colors=80:stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
    run = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            "9",
            "-i",
            "-",
            "-vf",
            look,
            "-loop",
            "0",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    for frame in f.frames:
        run.stdin.write(frame.tobytes())
    run.stdin.close()
    run.wait()


def hidden(f: Film, out: Path) -> None:
    """A place where the simplest wires give another circuit than the right ones."""
    lay, found = f.layout, []
    for key, (extra, accepted) in lay.answers.items():
        patch = lay.patches[key]
        cheap = min(patch.solutions, key=lambda s: patch.price(*s[1:]))[1:]
        if key[0] == 0 and extra and patch.parts(*cheap)[0] != patch.parts(extra, accepted)[0]:
            found.append((patch.price(extra, accepted) - patch.price(*cheap), sorted(extra), key, cheap[0]))
    _, extra, (k, region, _), cheap = max(found)
    m, zoom, side = lay.metals[k], 34, 12
    points = np.array([q for e in region for q in r.ends_of(e)])
    x, y = (int(round(v)) - side // 2 for v in points.mean(axis=0))
    photo = f.pictures.m[f"metal{k + 1}"][y * r.FINE : (y + side) * r.FINE, x * r.FINE : (x + side) * r.FINE]
    photo = np.clip(photo / np.percentile(f.pictures.m[f"metal{k + 1}"], 99.5) * 235, 0, 255).astype(np.uint8)
    photo = cv2.cvtColor(cv2.resize(photo, (side * zoom, side * zoom), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2RGB)
    at = lambda q: (int((q[0] - x) * zoom), int((q[1] - y) * zoom))  # noqa: E731
    colours, panels = [(86, 182, 194), (224, 145, 86)], [photo]
    held = lay.at[k] | lay.at[k + 1]
    left = min(q for e in cheap for q in r.ends_of(e) if q in held)  # the net of this contact is orange, the other one blue
    for new in (cheap, extra):
        panel, nets = (photo * 0.35).astype(np.uint8), r.Nets()
        wires = [
            e
            for e in (m.wires - set(extra)) | set(new)
            if all(-1 <= q[0] - x <= side + 1 and -1 <= q[1] - y <= side + 1 for q in r.ends_of(e))
        ]
        for e in wires:
            nets.join(*r.ends_of(e))
        touched = {nets.find(q) for e in {*cheap, *extra} for q in r.ends_of(e)}
        for e in sorted(wires):
            a, b = r.ends_of(e)
            net = nets.find(a)
            colour = colours[net == nets.find(left)] if net in touched else (92, 99, 112)
            cv2.line(panel, at(a), at(b), colour, 9 if e in new else 5, cv2.LINE_AA)
        for q in held:
            if 0 < q[0] - x < side and 0 < q[1] - y < side:
                cv2.circle(panel, at(q), 7, (240, 240, 240), -1, cv2.LINE_AA)
                cv2.circle(panel, at(q), 7, GROUND, 1, cv2.LINE_AA)
        panels.append(panel)
    size, gap = side * zoom, 24
    image = Image.new("RGB", (3 * size + 4 * gap, size + 84), GROUND)
    d = ImageDraw.Draw(image)
    for n, (panel, title) in enumerate(
        zip(
            panels,
            (
                "The photograph: a flake hides some wires",
                "The simplest wires: this circuit makes no sense",
                "The simplest wires that do make sense",
            ),
        )
    ):
        image.paste(Image.fromarray(panel), (gap + n * (size + gap), 56))
        d.text((gap + n * (size + gap), 20), title, INK, TEXT)
    image.save(out)


if __name__ == "__main__":
    f = Film(CASE)
    hidden(f, ROOT / "docs" / "hidden.png")
    if "--still" not in sys.argv:
        film(f, ROOT / "docs" / "chip.gif")

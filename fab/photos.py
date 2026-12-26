"""Pictures of a chip under the microscope, after every step of taking it apart."""

from __future__ import annotations

import ctypes
import math
import os
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FINE = 2  # pixels of the master picture per pixel of a photo


def library() -> ctypes.CDLL:
    so, src = HERE / "photo.so", HERE / "photo.c"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        tmp = so.with_suffix(f".{os.getpid()}.tmp")  # built beside it, so that nobody loads half a file
        subprocess.run(["gcc", "-O2", "-ffp-contract=off", "-shared", "-fPIC", str(src), "-o", str(tmp)], check=True)
        os.replace(tmp, so)
    return ctypes.CDLL(str(so))


LIB = library()
F, D, U = ctypes.c_float, ctypes.c_double, ctypes.c_uint64
ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731


def kernel(sigma: float) -> np.ndarray:
    n = max(1, int(3 * sigma + 0.999))
    k = [math.exp(-0.5 * (i / sigma) ** 2) for i in range(n + 1)]
    total = k[0] + 2 * sum(k[1:])
    return np.array([round(x / total, 7) for x in k], np.float32)


def blur(m: np.ndarray, sigma: float) -> np.ndarray:
    m = m.copy()
    if sigma > 0:
        k = kernel(sigma)
        LIB.blur(ptr(m), m.shape[1], m.shape[0], ptr(k), len(k) - 1)
    return m


@dataclass
class Look:
    """How good the pictures are."""

    pixels: float = 8.0  # per step of the grid
    size: tuple = (640, 480)  # of a photo
    overlap: float = 0.12
    noise: float = 9.0
    focus: tuple = (0.7, 1.1)  # sigma of the blur, from and to
    stage: float = 8.0  # pixels by which the table misses its goal
    turned: float = 0.8  # degrees, from one session to the next
    zoom: float = 0.004
    bend: float = 0.004
    dust: int = 9  # specks per layer, on the chip
    hard: int = 6  # so many of the specks on the first metal hide a place where the shortest way is wrong
    flakes: int = 3  # of the metal that should have been etched off
    scratches: int = 1
    dirt: int = 1  # specks on the camera: at the same place in every photo of a layer
    faded: int = 1  # places where the acid has eaten into the wires


class Darkroom:
    def __init__(self, masks: dict[str, list], width: int, height: int, metals: int, look: Look, seed: int, judge=None):
        self.look, self.seed, self.metals, self.judge = look, seed, metals, judge
        s = look.pixels * FINE
        self.margin = int(3 * look.pixels) * FINE
        self.w, self.h, self.s = int(width * s) + 2 * self.margin, int(height * s) + 2 * self.margin, s
        self.height = height
        self.masks = {k: self._mask(v) for k, v in masks.items()}
        self.steps = [f"metal{k}" for k in range(metals, 0, -1)] + ["poly", "diffusion"]
        self.spots = self._accidents(masks)
        self.truth = {}  # where the photos were really taken

    def _accidents(self, masks) -> dict[str, list[tuple]]:
        """What is in the way: (kind, x, y, size, seed) for a speck, ("scratch", [(x, y)], size) for a scratch, in pixels of the
        master picture. Never at the same place in two layers, because the chip is cleaned after every step. What a speck
        hides of the wires can be worked out, but not always by the shortest way: the judge says so."""
        rng, out = random.Random(f"{self.seed} accidents"), {k: [] for k in self.steps}
        self.taken, self.hard = [], dict.fromkeys(self.steps, 0)
        px = lambda x, y: ((x + 0.5) * self.s + self.margin, (self.height - 0.5 - y) * self.s + self.margin)  # noqa: E731
        apart = lambda x, y, size: all((x - u) ** 2 + (y - v) ** 2 > (2 * (size + r) + 1.5) ** 2 for u, v, r in self.taken)  # noqa: E731
        for step in self.steps:
            things = masks[step] if step in masks else masks["ndiff"] + masks["pdiff"]
            if step == "metal1":
                things = things + masks["contact"] * 2
            for _ in range(self.look.scratches):
                for _ in range(300):
                    line, size = self._line(rng)
                    points = [
                        ((u - self.margin) / self.s - 0.5, self.height - 0.5 - (v - self.margin) / self.s)
                        for u, v in line[:: int(self.s) // 2]
                    ]
                    if (
                        len(line) > 12 * self.s
                        and all(apart(x, y, 0.2) for x, y in points)
                        and self._fair(step, [(*q, size * 1.25, 1.0) for q in line], 0)
                    ):
                        out[step].append(("scratch", line, size))
                        self.taken += [(x, y, 0.2) for x, y in points]
                        break
            wanted = [("dust", rng.uniform(0.7, 1.5)) for _ in range(self.look.dust)]
            wanted += [("flake", rng.uniform(0.6, 1.3)) for _ in range(self.look.flakes if step != self.steps[0] else 0)]
            rng.shuffle(wanted)
            for n, (kind, size) in enumerate(wanted):
                hard = self.look.hard * (step == "metal1") > n
                for turn in range(600):
                    x0, y0, x1, y1 = rng.choice(things)
                    x, y = rng.uniform(x0, x1) + rng.uniform(-0.5, 0.5), rng.uniform(y0, y1) + rng.uniform(-0.5, 0.5)
                    seed = rng.getrandbits(40)
                    if apart(x, y, size) and self._fair(
                        step, self._parts(*px(x, y), size * self.s, seed), 2 if hard and turn < 400 else 1
                    ):
                        self.taken.append((x, y, size))
                        out[step].append((kind, *px(x, y), size * self.s, seed))
                        break
        return out

    def _line(self, rng: random.Random) -> tuple[list, float]:
        """A line that is not quite straight, as many small round spots."""
        x, y = rng.uniform(0.15, 0.85) * self.w, rng.uniform(0.15, 0.85) * self.h
        turn = math.radians(
            rng.uniform(5, 85) + 90 * rng.randrange(4)
        )  # along the wires nobody could tell it from the gap between two
        n = max(abs(math.cos(turn)), abs(math.sin(turn)))
        ux, uy, size, line = round(math.cos(turn) / n, 6), round(math.sin(turn) / n, 6), rng.uniform(0.10, 0.16) * self.s, []
        for _ in range(int(rng.uniform(15, 40) * self.s)):
            x, y = x + ux, y + uy
            r = int(size) + 1
            if not (r < int(x) < self.w - r - 1 and r < int(y) < self.h - r - 1):
                break
            line.append((x, y))
        return line, size

    def _fair(self, step: str, parts: list[tuple], least: int) -> bool:
        """Can the wires below be worked out? least = 1: something has to be hidden, 2: and the shortest way has to be wrong."""
        if self.judge is None or not step.startswith("metal"):
            return True
        spots = np.array([q[:3] for q in parts])
        if least == 0:
            spots = spots[:: max(1, int(self.s) // 8)]
        k = int(step[5:]) - 1
        towers = np.array(sorted(self.judge.towers(k)), float).reshape(-1, 2)
        u, v = (towers[:, 0] + 0.5) * self.s + self.margin, (self.height - 0.5 - towers[:, 1]) * self.s + self.margin
        if (np.hypot(u[:, None] - spots[None, :, 0], v[:, None] - spots[None, :, 1]) < spots[None, :, 2] + 0.35 * self.s).any():
            return False
        lo, hi = (spots[:, :2] - spots[:, 2:]).min(axis=0), (spots[:, :2] + spots[:, 2:]).max(axis=0)
        col = np.arange(int((lo[0] - self.margin) / self.s) - 2, int((hi[0] - self.margin) / self.s) + 2)
        row = self.height - 1 - np.arange(int((lo[1] - self.margin) / self.s) - 2, int((hi[1] - self.margin) / self.s) + 2)
        x, y = (a.ravel() for a in np.meshgrid(col, row))
        sets = []
        # what is hidden for sure, and what may be
        for grown, limit in ((0.0, 0.16), (0.3, 0.02), (0.5, 0.0))[: 2 + (least > 0)]:
            found = set()
            for axis in (0, 1):
                worst = np.zeros(len(x))
                for t in (0.375, 0.5, 0.625):
                    u = (x + 0.5 + t * (axis == 0)) * self.s + self.margin
                    v = (self.height - 0.5 - y - t * (axis == 1)) * self.s + self.margin
                    d = ((u[:, None] - spots[None, :, 0]) ** 2 + (v[:, None] - spots[None, :, 1]) ** 2) / (
                        spots[None, :, 2] + grown * self.s
                    ) ** 2
                    worst += ((np.maximum(1 - d, 0) ** 2).sum(axis=1) > limit) / 3
                found |= {(int(a), int(b), axis) for a, b, w in zip(x, y, worst) if w > (0.5 if grown == 0 else 0.1)}
            sets.append(found)
        answers = [self.judge.ask(k, q) for q in sets]
        if least == 0:
            return all(ok or not q & self.judge.metals[k].wires for (ok, _), q in zip(answers, sets)) and self.judge.beside(
                k, sets[-1]
            )
        hard = answers[0][1]
        if all(ok for ok, _ in answers) and (hard or least == 1) and self.judge.beside(k, sets[-1]):
            self.hard[step] += hard
            return True
        return False

    @staticmethod
    def _parts(x: float, y: float, size: float, seed: int) -> list[tuple]:
        """An irregular spot: a few round ones that run into each other."""
        rng = random.Random(seed)
        return [(x, y, size)] + [
            (x + rng.uniform(-0.8, 0.8) * size, y + rng.uniform(-0.8, 0.8) * size, size * rng.uniform(0.4, 0.8))
            for _ in range(5)
        ]

    def _speck(
        self, v: np.ndarray, x: float, y: float, size: float, seed: int, value: float, depth: float, soft: float
    ) -> None:
        r = int(2.2 * size) + 2
        a, b = max(int(x) - r, 0), max(int(y) - r, 0)
        c, d = min(int(x) + r, v.shape[1]), min(int(y) + r, v.shape[0])
        if c <= a or d <= b:
            return
        gx, gy = np.arange(a, c, dtype=np.float32)[None], np.arange(b, d, dtype=np.float32)[:, None]
        f = np.zeros((d - b, c - a), np.float32)
        for u, w, q in self._parts(x, y, size, seed):
            t = 1 - ((gx - np.float32(round(u, 2))) ** 2 + (gy - np.float32(round(w, 2))) ** 2) * np.float32(
                round(1 / (q * q), 7)
            )
            t = np.maximum(t, 0)
            f += t * t
        cover = np.clip((f - np.float32(0.12)) * np.float32(soft), 0, 1) * np.float32(depth)
        part = v[b:d, a:c]
        rim = cover * (1 - cover) * np.float32(0.5)
        part[...] = part * (1 - cover) + np.float32(value) * cover + rim * np.float32(value < 0.3)

    def _damage(self, v: np.ndarray, step: str) -> np.ndarray:
        for kind, *where in self.spots[step]:
            if kind == "scratch":
                line, size = where
                r = int(size) + 1
                q = np.arange(-r, r + 1, dtype=np.float32)
                near = np.clip(1.5 - (q[None] ** 2 + q[:, None] ** 2) * np.float32(round(1 / size**2, 6)), 0, 1)
                for x, y in line:
                    part = v[int(y) - r : int(y) + r + 1, int(x) - r : int(x) + r + 1]
                    np.minimum(part, part * (1 - near) + np.float32(0.16) * near, out=part)
                continue
            x, y, size, seed = where
            rng = random.Random(seed + 1)
            value = rng.uniform(0.04, 0.14) if kind == "dust" else rng.uniform(0.62, 0.80)
            self._speck(v, x, y, size, seed, round(value, 4), round(rng.uniform(0.9, 1.0), 3), 12.0)
        return v

    def _mask(self, rects) -> np.ndarray:
        """y goes up on the chip and down in a picture."""
        m = np.zeros((self.h, self.w), np.float32)
        if rects:
            r = np.array(rects, float)
            q = (
                np.stack([r[:, 0] + 0.5, self.height - 0.5 - r[:, 3], r[:, 2] + 0.5, self.height - 0.5 - r[:, 1]], axis=1)
                * self.s
                + self.margin
            )
            q = np.ascontiguousarray(np.round(q, 3))
            LIB.fill(ptr(m), self.w, self.h, ptr(q), len(q))
        return blur(m, 0.055 * self.s)  # corners are never sharp

    def _grain(self, name: str, sigma: float) -> np.ndarray:
        m = np.zeros((self.h, self.w), np.float32)
        LIB.grain(ptr(m), self.w, self.h, U(random.Random(f"{self.seed} {name}").getrandbits(63)))
        return blur(m, sigma) * np.float32(round(2 * math.sqrt(math.pi) * sigma, 6))

    def _eaten(self, step: str) -> np.ndarray:
        m, rng = np.ones((self.h, self.w), np.float32), random.Random(f"{self.seed} {step} faded")
        for _ in range(self.look.faded):
            self._speck(m, rng.uniform(0.2, 0.8) * self.w, rng.uniform(0.2, 0.8) * self.h, rng.uniform(4, 9) * self.s, rng.getrandbits(40),
                        round(rng.uniform(0.45, 0.65), 3), 1.0, 0.7)  # fmt: skip
        return m

    def master(self, step: str) -> np.ndarray:
        """Brightness of every point, 0 to 1. step: "metal3", "metal2", "metal1", "poly" or "diffusion"."""
        M = self.masks
        edge = lambda m: np.abs(blur(m, 0.10 * self.s) - blur(m, 0.05 * self.s))  # noqa: E731
        if step.startswith("metal"):
            k = int(step[5:])
            m = M[step] * self._eaten(step)
            under = M[f"metal{k - 1}"] if k > 1 else np.maximum(M["poly"], 0.6 * np.maximum(M["ndiff"], M["pdiff"]))
            hole = M[f"via{k - 1}"] if k > 1 else M["contact"]
            v = 0.27 + 0.05 * blur(under, 0.12 * self.s) + 0.012 * self._grain(step, 3.0)
            top = 0.70 + 0.035 * self._grain(step + "m", 1.6) - 0.42 * blur(hole, 0.05 * self.s)
            v = v * (1 - m) + top * m - 0.55 * edge(m)
            if k < self.metals:  # what is left of the vias to the metal above
                v = v + (0.93 - v) * blur(M[f"via{k}"], 0.03 * self.s)
        elif step == "poly":
            d = np.maximum(M["ndiff"], M["pdiff"])
            v = 0.40 + 0.012 * self._grain(step, 3.0) + 0.02 * M["well"]
            v = v - 0.10 * d - 0.25 * edge(d)
            m = M["poly"]
            v = v * (1 - m) + (0.66 + 0.02 * self._grain("p", 1.6)) * m - 0.5 * edge(m)
            v = v + (0.08 - v) * M["contact"]
        else:
            gate = M["poly"]
            v = 0.62 + 0.012 * self._grain(step, 3.0) - 0.05 * M["well"]
            n, p = M["ndiff"] * (1 - gate), M["pdiff"] * (1 - gate)
            v = v * (1 - n) + 0.45 * n
            v = v * (1 - p) + 0.25 * p
            v = v - 0.3 * edge(np.maximum(M["ndiff"], M["pdiff"])) - 0.10 * M["contact"]
        return self._damage(v.astype(np.float32), step)

    def session(self, step: str) -> list[tuple[float, float, np.ndarray]]:
        """All photos of one layer: (x, y, picture), where x and y are where the table was told to go."""
        rng, look = random.Random(f"{self.seed} {step}"), self.look
        v = self.master(step)
        tw, th = look.size
        angle = math.radians(rng.uniform(-1, 1) * look.turned)
        z = FINE * (1 + rng.uniform(-1, 1) * look.zoom)
        ux, uy = round(math.cos(angle) * z, 9), round(math.sin(angle) * z, 9)
        dx, dy = tw * (1 - look.overlap) * FINE, th * (1 - look.overlap) * FINE
        nx, ny = math.ceil((self.w - tw * FINE) / dx) + 1, math.ceil((self.h - th * FINE) / dy) + 1
        gx, gy = rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)
        glass = np.ones((th, tw), np.float32)  # what sticks to the camera
        for _ in range(look.dirt):
            self._speck(glass, rng.uniform(0.1, 0.9) * tw, rng.uniform(0.1, 0.9) * th, rng.uniform(5, 9), rng.getrandbits(40),
                        round(rng.uniform(0.35, 0.6), 3), 1.0, 2.0)  # fmt: skip
        out = []
        for row in range(ny):
            for col in range(nx):
                cx = self.w / 2 + (col - (nx - 1) / 2) * dx + rng.uniform(-1, 1) * look.stage * FINE
                cy = self.h / 2 + (row - (ny - 1) / 2) * dy + rng.uniform(-1, 1) * look.stage * FINE
                a, b = np.zeros((th, tw), np.float32), np.zeros((th, tw), np.uint8)
                LIB.tile(
                    ptr(v),
                    self.w,
                    self.h,
                    ptr(a),
                    tw,
                    th,
                    D(round(cx, 6)),
                    D(round(cy, 6)),
                    D(ux),
                    D(uy),
                    D(-uy),
                    D(ux),
                    D(look.bend),
                )
                a = np.where(a < 0, np.float32(0.12), a)
                a = blur(a, round(rng.uniform(*look.focus), 3)) * glass
                LIB.expose(ptr(a), ptr(b), tw, th, D(round(rng.uniform(215, 245), 3)), D(round(rng.uniform(0, 12), 3)), D(round(gx, 5)), D(round(gy, 5)),
                           D(0.10), D(look.noise), U(rng.getrandbits(63)))  # fmt: skip
                # where the table was meant to be, in steps of the grid from the lower left corner of the chip
                gx0 = (self.w / 2 + (col - (nx - 1) / 2) * dx - self.margin) / self.s
                gy0 = self.height - (self.h / 2 + (row - (ny - 1) / 2) * dy - self.margin) / self.s
                out.append((gx0, gy0, b))
                self.truth.setdefault(step, []).append(
                    ((cx - self.margin) / self.s - 0.5, (cy - self.margin) / self.s - 0.5, angle, FINE / z * self.look.pixels)
                )
        return out

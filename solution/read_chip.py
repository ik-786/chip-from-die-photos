"""From photographs of the layers of a chip to what it does.

python read_chip.py CASE OUTPUT.csv
"""

from __future__ import annotations

import csv
import heapq
import itertools
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage, optimize
from scipy.sparse.csgraph import connected_components

PIXEL = 0.1  # micrometres, give or take half a percent
BLACK = 6  # that is how bright a camera sees nothing at all, more or less
FAR = 2  # the table misses its goal by a step of the grid at most, so two photos can be two steps apart


# ---- the photos: where was the camera? ---------------------------------------------------------------------------------
# All wires lie on one square grid. In every photo the grid shows as two waves; their phase tells to a fraction of a pixel
# where the photo was taken, except for whole steps of the grid.


class Session:
    """The photos of one layer. They share the angle of the camera, the magnification and the lens."""

    def __init__(self, folder: Path, layer: str, rows: list[dict]):
        self.layer = layer
        self.photos = [np.asarray(Image.open(folder / "photos" / r["photo"]).convert("L"), np.float32) for r in rows]
        self.x = np.array([float(r["x_um"]) for r in rows]) / PIXEL
        self.y = np.array([float(r["y_um"]) for r in rows]) / PIXEL
        h, w = self.photos[0].shape
        self.shape = h, w
        v, u = np.mgrid[:h, :w]
        self.u, self.v = u - (w - 1) / 2, v - (h - 1) / 2
        self.r2 = (self.u**2 + self.v**2) / ((w - 1) ** 2 / 4 + (h - 1) ** 2 / 4)
        self.flat = self._dirt()
        self.sharp = []
        for p in self.photos:
            q = (p - BLACK) / self.flat + BLACK
            low = ndimage.uniform_filter(q, 25)
            q = (q - low) / np.maximum(low, 8)
            self.sharp.append(np.clip(q, -1.2, 1.2) - np.clip(q, -1.2, 1.2).mean())

    def _dirt(self) -> np.ndarray:
        """What sticks to the camera is dark at the same place in every photo: how much of the light gets through."""
        h, w = self.shape
        around = lambda m: cv2.resize(ndimage.median_filter(m[::4, ::4], 25), (w, h), interpolation=cv2.INTER_NEAREST)  # noqa: E731
        ratio = np.sort([(p - BLACK) / np.maximum(around(p) - BLACK, 5) for p in self.photos], axis=0)
        k = len(ratio) // 4
        m = ratio[k : len(ratio) - k].mean(axis=0)
        m /= around(m)
        # not the rows of the chip, which may be at the same height in most photos: dirt is dark in all of them
        most = ratio[round(0.9 * (len(ratio) - 1))]
        label, n = ndimage.label(ndimage.gaussian_filter(most / around(most), 1.7) < 0.72)
        keep = np.append(0, ndimage.sum(np.ones_like(m), label, range(1, n + 1))) > 30
        soft = ndimage.gaussian_filter(m, 0.8)
        soft += soft - ndimage.gaussian_filter(soft, 0.8)  # what the filter has taken from a small spot
        return np.where(ndimage.binary_dilation(keep[label], iterations=4), np.clip(soft, 0.2, 1.0), 1.0).astype(np.float32)

    # -- the two waves of the grid

    def grid(self, pitch: tuple = (6, 11)) -> None:
        """Pitch (in pixels, from and to), angle and lens: whatever makes the waves of all photos strongest together."""
        h, w = self.shape
        window = np.hanning(h)[:, None] * np.hanning(w)[None]
        power = sum(np.abs(np.fft.rfft2(q * window, (1024, 1024))) ** 2 for q in self.sharp)
        # a square grid: a peak and another one of the same length at a right angle
        best = None
        for a in np.arange(1024 / pitch[1], 1024 / pitch[0], 0.5):
            for turn in np.arange(-0.03, 0.0301, 0.004):
                x, y = a * np.cos(turn), a * np.sin(turn)
                one = power[int(round(y)) % 1024, int(round(x))]
                two = power[int(round(x)) % 1024, int(round(-y))] if y <= 0 else power[int(round(-x)) % 1024, int(round(y))]
                score = np.log(one) + np.log(two)
                if best is None or score > best[0]:
                    best = score, x / 1024, y / 1024
        _, x, y = best
        self.block = 16
        self._demodulate(np.hypot(x, y))
        found = optimize.minimize(
            lambda t: -self._strength(t[0] / 1000, t[1] / 1000, t[2] / 1000), [x * 1000, y * 1000, 0.0], method="Nelder-Mead",
            options=dict(initial_simplex=[[x * 1000 + a, y * 1000 + b, c] for a, b, c in ((0, 0, 0), (0.4, 0, 0), (0, 0.6, 0), (0, 0, 4))], xatol=1e-3, fatol=1e-6, maxiter=400),
        )  # fmt: skip
        self.fx, self.fy, self.bend = found.x / 1000

    def _demodulate(self, f: float) -> None:
        """The waves, with the wave of a grid that is not turned taken out: what is left changes slowly, a block has one value."""
        b, (h, w) = self.block, self.shape
        self.f, n, m = f, h // b, w // b
        mean = lambda a: a[: n * b, : m * b].reshape(n, b, m, b).mean(axis=(1, 3))  # noqa: E731
        ex, ey = (
            np.exp(-2j * np.pi * f * self.u[0]).astype(np.complex64),
            np.exp(-2j * np.pi * f * self.v[:, 0]).astype(np.complex64),
        )
        self.along = np.array([mean(q * ex[None]) for q in self.sharp]), np.array([mean(q * ey[:, None]) for q in self.sharp])
        self.bu, self.bv, self.br = mean(self.u), mean(self.v), mean(self.r2)

    def _phases(self, fx: float, fy: float, bend: float) -> tuple[np.ndarray, np.ndarray]:
        s = 1 + bend * self.br
        one = np.exp(-2j * np.pi * ((fx * self.bu + fy * self.bv) * s - self.f * self.bu))
        two = np.exp(-2j * np.pi * ((-fy * self.bu + fx * self.bv) * s - self.f * self.bv))
        return (self.along[0] * one).sum(axis=(1, 2)), (self.along[1] * two).sum(axis=(1, 2))

    def _strength(self, fx: float, fy: float, bend: float) -> float:
        a, b = self._phases(fx, fy, bend)
        return float(np.log((np.abs(a) ** 2).sum()) + np.log((np.abs(b) ** 2).sum()))

    def settle(self, bend: float) -> float:
        """Pitch and angle for a given lens. Returns the strength."""
        found = optimize.minimize(
            lambda t: -self._strength(t[0] / 1000, t[1] / 1000, bend), [self.fx * 1000, self.fy * 1000], method="Nelder-Mead",
            options=dict(initial_simplex=[[self.fx * 1000 + a, self.fy * 1000 + b] for a, b in ((0, 0), (0.2, 0), (0, 0.3))], xatol=1e-4, fatol=1e-7, maxiter=200),
        )  # fmt: skip
        self.fx, self.fy, self.bend = *(found.x / 1000), bend
        a, b = self._phases(self.fx, self.fy, bend)
        self.px, self.py = -np.angle(a) / (2 * np.pi), -np.angle(b) / (2 * np.pi)
        self.sure = np.abs(a), np.abs(b)
        return -found.fun

    # -- a photo in the coordinates of the grid: x to the right, y down

    def where(self, k: int, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel (column, row) of photo k at a place on the grid."""
        x, y = x - self.ox[k], y - self.oy[k]
        n = self.fx**2 + self.fy**2
        u, v = (self.fx * x - self.fy * y) / n, (self.fy * x + self.fx * y) / n
        h, w = self.shape
        s = 1 - self.bend * (u**2 + v**2) / ((w - 1) ** 2 / 4 + (h - 1) ** 2 / 4)
        return u * s + (w - 1) / 2, v * s + (h - 1) / 2

    def sample(self, k: int, x0: float, y0: float, nx: int, ny: int, fine: int, what: list | None = None) -> np.ndarray:
        """nx by ny steps of the grid from (x0, y0) on, `fine` samples per step; nan outside of the photo."""
        gx, gy = x0 + np.arange(nx * fine) / fine, y0 + np.arange(ny * fine) / fine
        c, r = (np.broadcast_to(q, (ny * fine, nx * fine)).astype(np.float32) for q in self.where(k, gx[None, :], gy[:, None]))
        return cv2.remap(
            (what or self.photos)[k], c, r, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan")
        )

    def place(self, step: float, off: np.ndarray) -> None:
        """Where the table says, more or less; what is still open are whole steps of the grid. step and off: see Pictures."""
        self.table = np.stack([self.x, -self.y], axis=1) / step - off  # where the middle of the photo should be
        # the middle of photo k has the grid coordinate -px (+ whole steps)
        self.ox = np.round(self.table[:, 0] + self.px) - self.px
        self.oy = np.round(self.table[:, 1] + self.py) - self.py
        self.agree()

    def agree(self) -> None:
        """Neighbours have to agree where they overlap, and the table is not far off."""
        n, pitch = len(self.photos), 1 / np.hypot(self.fx, self.fy)
        h, w = self.shape
        links = {}
        for a in range(n):
            for b in range(a + 1, n):
                wide, high = (w - abs(self.x[a] - self.x[b])) / pitch, (h - abs(self.y[a] - self.y[b])) / pitch
                if wide > 5 and high > 5 and wide * high > 150:
                    links[a, b] = self._compare(a, b)

        def total(shift) -> float:
            agree = 0.0
            for (a, b), score in links.items():
                dx, dy = shift[b] - shift[a] + FAR
                agree += score[dy, dx] if 0 <= dx <= 2 * FAR and 0 <= dy <= 2 * FAR else -0.5
            off = np.abs(missed + shift)
            return agree - 0.005 * (off**2).sum() - 2 * np.maximum(off - 1.2, 0).sum()

        missed = np.stack([self.ox, self.oy], axis=1) - self.table

        # the best links first, as a tree
        shift, group, tree = np.zeros((n, 2), int), list(range(n)), []
        for (a, b), score in sorted(links.items(), key=lambda q: -q[1].max()):
            if group[a] != group[b]:
                dy, dx = np.unravel_index(score.argmax(), score.shape)
                mine = [k for k in range(n) if group[k] == group[b]]
                shift[mine] += shift[a] + (dx - FAR, dy - FAR) - shift[b]
                tree.append((a, b))
                for k in mine:
                    group[k] = group[a]
        shift += max(itertools.product(range(-4, 5), repeat=2), key=lambda step: total(shift + step))
        # then every photo tries to move, alone, with its neighbours in a row or a column, or with whatever hangs on one link
        parts = [[k] for k in range(n)]
        for one, other in ((self.x, self.y), (self.y, self.x)):
            for level in np.unique(other):
                line = sorted(np.flatnonzero(other == level).tolist(), key=lambda k: one[k])  # noqa: B023
                parts += [line[i:j] for i in range(len(line)) for j in range(i + 2, len(line) + 1)]
        for cut in tree:
            side = {cut[1]}
            while more := {k for link in tree if link != cut and side & set(link) for k in link} - side:
                side |= more
            parts.append(sorted(side))
        now, again = total(shift), True
        while again:
            again = False
            for part in parts:
                for step in itertools.product(range(-2, 3), repeat=2):
                    other = shift.copy()
                    other[part] += step
                    if (value := total(other)) > now + 1e-6:
                        shift, now, again = other, value, True
        self.links = [(float(score.max()), a, b) for (a, b), score in links.items()]
        self.ox, self.oy = self.ox + shift[:, 0], self.oy + shift[:, 1]

    def ask_neighbours(self) -> None:
        """Where a photo has hardly any line in one direction the wave says little, but the photos next to it show the same."""
        for axis, (o, sure) in enumerate(((self.ox, self.sure[0]), (self.oy, self.sure[1]))):
            for k in np.flatnonzero(sure < 0.3 * np.median(sure)):
                near = [b if a == k else a for score, a, b in self.links if k in (a, b) and score > 0.2]
                steps, total = np.arange(-1, 1.01, 0.125), np.zeros(17)
                for other in near:
                    x, y, nx, ny = self._common(k, other)
                    if min(nx, ny) < 3:
                        continue
                    one = self.sample(other, x, y, nx, ny, 4, self.sharp)
                    for i, d in enumerate(steps):
                        two = self.sample(k, x - d * (axis == 0), y - d * (axis == 1), nx, ny, 4, self.sharp)
                        ok = np.isfinite(one) & np.isfinite(two)
                        s, t = one[ok] - one[ok].mean(), two[ok] - two[ok].mean()
                        total[i] += (s * t).sum() / np.sqrt((s**2).sum() * (t**2).sum() + 1e-9)
                best = int(np.clip(total.argmax(), 1, 15))
                if total[best] > total[8] + 0.02 * len(near):
                    a, b, c = total[best - 1 : best + 2]
                    o[k] += steps[best] + 0.125 * np.clip((a - c) / (2 * (a - 2 * b + c) - 1e-9), -0.5, 0.5)

    def _compare(self, a: int, b: int) -> np.ndarray:
        """How well do the two agree when b is moved against a by some whole steps: [2 + down, 2 + right]"""
        h, w = self.shape
        pitch = 1 / np.hypot(self.fx, self.fy)
        fine = 4
        x0 = int(max(self.ox[a], self.ox[b]) - w / 2 / pitch) + 1
        x1 = int(min(self.ox[a], self.ox[b]) + w / 2 / pitch) - 1
        y0 = int(max(self.oy[a], self.oy[b]) - h / 2 / pitch) + 1
        y1 = int(min(self.oy[a], self.oy[b]) + h / 2 / pitch) - 1
        one = self.sample(a, x0 - FAR, y0 - FAR, x1 - x0 + 2 * FAR, y1 - y0 + 2 * FAR, fine, self.sharp)
        two = self.sample(b, x0, y0, x1 - x0, y1 - y0, fine, self.sharp)
        out = np.zeros((2 * FAR + 1, 2 * FAR + 1))
        for dy, dx in itertools.product(range(2 * FAR + 1), repeat=2):
            p = one[dy * fine : dy * fine + two.shape[0], dx * fine : dx * fine + two.shape[1]]
            ok = np.isfinite(p) & np.isfinite(two)
            if ok.sum() > 300:
                s, t = p[ok] - p[ok].mean(), two[ok] - two[ok].mean()
                out[dy, dx] = float((s * t).sum() / np.sqrt((s**2).sum() * (t**2).sum() + 1e-9)) * min(
                    1.0, ok.sum() / (0.5 * two.size)
                )
        return out

    def settle_on_contacts(self) -> None:
        """Vertical lines tell little about the height of a photo. The holes of the contacts lie on points of the grid."""
        for _ in range(2):
            off, weight = np.zeros((len(self.photos), 2)), np.zeros(len(self.photos))
            for k in range(len(self.photos)):
                r = int(max(self.shape) / 2 * np.hypot(self.fx, self.fy)) + 1
                x0, y0 = int(self.ox[k]) - r, int(self.oy[k]) - r
                m = np.nan_to_num(self.sample(k, x0, y0, 2 * r, 2 * r, FINE, self.light), nan=0.0)
                q = ndimage.gaussian_filter(m, 5.0) - ndimage.gaussian_filter(m, 1.5)
                y, x = np.nonzero(_dots(m, -1) & _chip(m))
                if len(y) < 5:
                    continue
                peak = lambda a, b, c: np.clip((a - c) / (2 * (a - 2 * b + c) - 1e-9), -1, 1)  # noqa: E731
                u, v = (
                    (x + peak(q[y, x - 1], q[y, x], q[y, x + 1])) / FINE,
                    (y + peak(q[y - 1, x], q[y, x], q[y + 1, x])) / FINE,
                )
                for axis, a in enumerate((u, v)):
                    middle = np.angle(np.exp(2j * np.pi * a).mean()) / (2 * np.pi)
                    d = a - middle - np.round(a - middle)
                    off[k, axis] = middle + np.median(d[np.abs(d) < 0.25])
                weight[k] = len(y)
            off[weight == 0] = [np.average(off[weight > 0, axis], weights=weight[weight > 0]) for axis in (0, 1)]
            self.ox, self.oy = self.ox - off[:, 0], self.oy - off[:, 1]

    # -- the same light everywhere

    def even(self) -> None:
        """The light is stronger on one side and falls off towards the corners, in the same way in all photos of a session;
        and every photo has its own brightness. All of that shows where two photos overlap: they see the same chip."""
        q = [(p - BLACK) / self.flat + BLACK for p in self.photos]
        n, block, fine = len(q), 6, 2
        rows, right = [], []
        for score, a, b, *_ in self.links:
            if score < 0.3:
                continue
            x, y, nx, ny = self._common(a, b)
            nx, ny = nx // (block // fine) * (block // fine), ny // (block // fine) * (block // fine)
            if min(nx, ny) < 3:
                continue
            seen = [
                self.sample(k, x, y, nx, ny, fine, q)
                .reshape(ny * fine // block, block, nx * fine // block, block)
                .mean(axis=(1, 3))
                for k in (a, b)
            ]
            gx, gy = (
                x + (np.arange(seen[0].shape[1]) + 0.5) * block / fine,
                y + (np.arange(seen[0].shape[0]) + 0.5) * block / fine,
            )
            ok = np.isfinite(seen[0]) & np.isfinite(seen[1])
            terms = [self._terms(*np.broadcast_arrays(*self.where(k, gx[None, :], gy[:, None]))) for k in (a, b)]
            row = np.zeros((int(ok.sum()), n + 3))
            row[:, a], row[:, b] = 1, -1
            row[:, n:] = (terms[0] - terms[1])[ok]
            rows.append(row)
            right.append(np.log(seen[0][ok] / seen[1][ok]))
        rows, right = np.concatenate(rows), np.concatenate(right)
        weight = np.ones(len(right))
        few = np.hstack([np.eye(n), np.zeros((n, 3))])  # the photos do not differ much
        for _ in range(8):
            t = np.concatenate([rows * weight[:, None], few])
            c = np.linalg.lstsq(t, np.concatenate([right * weight, np.zeros(n)]), rcond=None)[0]
            weight = 1 / np.maximum(np.abs(right - rows @ c), 0.03) ** 0.5
        light = np.exp(self._terms(self.u + (self.shape[1] - 1) / 2, self.v + (self.shape[0] - 1) / 2) @ c[n:])
        self.light = [(p / light / np.exp(g)).astype(np.float32) for p, g in zip(q, c)]
        self.falls = c[n:]

    def _terms(self, column: np.ndarray, row: np.ndarray) -> np.ndarray:
        h, w = self.shape
        a, b = column / ((w - 1) / 2) - 1, row / ((h - 1) / 2) - 1
        return np.stack([a, b, (a * a * (w - 1) ** 2 + b * b * (h - 1) ** 2) / ((w - 1) ** 2 + (h - 1) ** 2)], axis=-1)

    def _common(self, a: int, b: int) -> tuple[int, int, int, int]:
        h, w = self.shape
        s, t = w / 2 * np.hypot(self.fx, self.fy), h / 2 * np.hypot(self.fx, self.fy)
        x0, x1 = int(max(self.ox[a], self.ox[b]) - s) + 1, int(min(self.ox[a], self.ox[b]) + s) - 1
        y0, y1 = int(max(self.oy[a], self.oy[b]) - t) + 1, int(min(self.oy[a], self.oy[b]) + t) - 1
        return x0, y0, x1 - x0, y1 - y0

    def shift(self, expected: np.ndarray, x0: int, y0: int, but: np.ndarray) -> None:
        """Every photo goes to where it fits best to what the whole layer should look like. but: these points of the grid do not
        count, nor what is around them."""
        but = np.kron(ndimage.maximum_filter(but, 3), np.ones((FINE, FINE), bool))
        gx, gy = cv2.Sobel(expected, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(expected, cv2.CV_32F, 0, 1) / 8
        r = int(np.hypot(*self.shape) / 2 * np.hypot(self.fx, self.fy)) + 2
        far = expected.shape[1] // FINE - EDGE_OF_DIE, expected.shape[0] // FINE - EDGE_OF_DIE
        for k in range(len(self.photos)):
            a, b = max(int(self.ox[k]) - r - x0, EDGE_OF_DIE), max(int(self.oy[k]) - r - y0, EDGE_OF_DIE)
            c, d = min(int(self.ox[k]) + r - x0, far[0]), min(int(self.oy[k]) + r - y0, far[1])
            if c - a < 5 or d - b < 5:
                continue
            place = np.s_[b * FINE : d * FINE, a * FINE : c * FINE]
            left = self.sample(k, a + x0, b + y0, c - a, d - b, FINE, self.light) - expected[place]
            ok = np.isfinite(left) & (np.abs(left) < 0.35 * np.ptp(expected[place])) & (expected[place] > 0) & ~but[place]
            u, v, w = gx[place][ok], gy[place][ok], left[ok]
            m = np.array([[u @ u, u @ v], [u @ v, v @ v]]) + 1e-3 * (u @ u + v @ v + 1) * np.eye(2)
            dx, dy = np.clip(np.linalg.solve(m, [-(u @ w), -(v @ w)]) / FINE, -0.4, 0.4)
            self.ox[k], self.oy[k] = self.ox[k] - dx, self.oy[k] - dy

    def wipe(self, expected: np.ndarray, x0: int, y0: int) -> None:
        """The dirt on the camera once more, now that it is known what the photos should show there: expected is a picture of
        the whole layer. Dirt is what all photos have in common."""
        rows, columns = np.nonzero(ndimage.binary_dilation(self.flat < 1, iterations=4))
        u, v, bent = self.u[rows, columns], self.v[rows, columns], 1 + self.bend * self.r2[rows, columns]
        both, one = np.zeros(self.shape), np.zeros(self.shape)
        far = expected.shape[1] - EDGE_OF_DIE * FINE, expected.shape[0] - EDGE_OF_DIE * FINE
        for k, p in enumerate(self.light):
            x = ((self.fx * u + self.fy * v) * bent + self.ox[k] - x0) * FINE
            y = ((self.fx * v - self.fy * u) * bent + self.oy[k] - y0) * FINE
            goal = ndimage.map_coordinates(expected, [y, x], order=1)
            here = p[rows, columns]
            ok = (
                (x > EDGE_OF_DIE * FINE)
                & (y > EDGE_OF_DIE * FINE)
                & (x < far[0])
                & (y < far[1])
                & (goal > 20)
                & (np.abs(here - goal) < 0.6 * goal)
            )
            both[rows, columns] += np.where(ok, here * goal, 0)
            one[rows, columns] += np.where(ok, goal * goal, 0)
        doubt = 2500.0  # that much speaks for the first estimate
        both, one = ndimage.gaussian_filter(both, 1.0), ndimage.gaussian_filter(one, 1.0)
        self.light = [(p * (one + doubt) / (both + doubt)).astype(np.float32) for p in self.light]

    def mosaic(self, x0: int, y0: int, nx: int, ny: int, fine: int) -> np.ndarray:
        """All photos together; where two show the same place, the mean, with more weight for the middle of a photo."""
        total, weight = np.zeros((ny * fine, nx * fine), np.float32), np.full((ny * fine, nx * fine), 1e-6, np.float32)
        h, w = self.shape
        ramp = np.minimum(1, np.minimum(w / 2 - np.abs(self.u), h / 2 - np.abs(self.v)) / 30).astype(np.float32) + 0.02
        for k in range(len(self.photos)):
            r = int(np.hypot(h, w) / 2 * np.hypot(self.fx, self.fy)) + 2
            a, b = max(int(self.ox[k]) - r, x0), max(int(self.oy[k]) - r, y0)
            c, d = min(int(self.ox[k]) + r, x0 + nx), min(int(self.oy[k]) + r, y0 + ny)
            if c <= a or d <= b:
                continue
            v = self.sample(k, a, b, c - a, d - b, fine, self.light)
            z = self.sample(k, a, b, c - a, d - b, fine, [ramp] * len(self.photos))
            ok = np.isfinite(v)
            place = np.s_[(b - y0) * fine : (d - y0) * fine, (a - x0) * fine : (c - x0) * fine]
            total[place] += np.where(ok, v * z, 0)
            weight[place] += np.where(ok, z, 0)
        return np.where(weight > 1e-3, total / weight, np.nan)


# ---- all layers on one grid ----------------------------------------------------------------------------------------------

FINE = 8  # samples per step of the grid
PAD = 10  # so many points of the grid along the side of a pad
HIGH, CLOCK = "VDD", "clk"


def nodes(m: np.ndarray, size: int = 3) -> np.ndarray:
    """Brightness around every point of the grid."""
    return ndimage.uniform_filter(m, size, mode="nearest")[::FINE, ::FINE]


class Pictures:
    """Every layer as one picture; sample [FINE y, FINE x] lies on the point (x, y) of the grid, y down."""

    def __init__(self, folder: Path):
        rows = list(csv.DictReader(open(folder / "photos.csv")))
        self.layers = list(dict.fromkeys(r["layer"] for r in rows))
        self.pads = list(csv.DictReader(open(folder / "pads.csv")))
        s = self.sessions = {k: Session(folder, k, [r for r in rows if r["layer"] == k]) for k in self.layers}
        self.metals = [k for k in self.layers if k.startswith("metal")]
        s["metal1"].grid()  # it has lines everywhere, and in both directions
        pitch = 1 / np.hypot(s["metal1"].fx, s["metal1"].fy)
        for k in self.layers:
            if k != "metal1":
                s[k].grid((0.99 * pitch, 1.01 * pitch))
        # one microscope, one lens; the metals show it best
        bends = np.linspace(-0.012, 0.012, 9)
        score = [sum(s[k].settle(b) for k in self.metals) for b in bends]
        k = int(np.clip(np.argmax(score), 1, len(bends) - 2))
        a, b, _ = np.polyfit(bends[k - 1 : k + 2], score[k - 1 : k + 2], 2)
        self._ruler(pitch)
        for v in s.values():
            v.settle(-b / (2 * a))
            v.place(self.step, self.off)
            v.ask_neighbours()
            v.even()
        s["poly"].settle_on_contacts()
        s["poly"].agree()
        self._align()
        look = None
        for k in reversed(self.metals):
            look = Metal(self.m[k], look, quick=True)
            goal = look.expected().astype(np.float32)
            s[k].shift(goal, *self.frame[:2], look.broad)
            s[k].wipe(goal, *self.frame[:2])
            self.m[k] = np.nan_to_num(s[k].mosaic(*self.frame, FINE), nan=0.0)
            if k == "metal1":
                dimples = np.argwhere(look.dimple)
        rim = self._check("poly", lambda *at: self._holes(dimples, *at))
        goal = -_dark(self.m["poly"])
        self._check("diffusion", lambda *at: self._shades(goal, *at), rim)

    def _ruler(self, pitch: float) -> None:
        """How long is a step of the grid for the table (in pixels of 0.1 micrometres), and where does the table begin to count?
        The middle of every pad is in the middle of a square of the grid."""
        self.middle = np.array([(float(p["x_um"]), -float(p["y_um"])) for p in self.pads]) / PIXEL  # y down
        clear = lambda step: np.abs(np.exp(2j * np.pi * self.middle / step).mean(axis=0)).sum()  # noqa: E731
        self.step = max(pitch * np.arange(0.993, 1.00701, 0.0001), key=clear)
        self.off = np.angle(np.exp(2j * np.pi * (self.middle / self.step - 0.5)).mean(axis=0)) / (2 * np.pi) % 1

    def _align(self) -> None:
        """The layers lie on top of each other when vias meet wires, contacts meet wires and gates cut the diffusion."""
        s = self.sessions
        px, py = (self.middle / self.step - self.off).T
        x0, y0 = int(px.min()) - 14, int(py.min()) - 14
        nx, ny = int(np.ptp(px)) + 28, int(np.ptp(py)) + 28
        self.frame = x0, y0, nx, ny
        m = {k: np.nan_to_num(v.mosaic(x0, y0, nx, ny, FINE), nan=0.0) for k, v in s.items()}
        # the pads are the large bright squares of the uppermost metal
        big = ndimage.uniform_filter(m[self.layers[0]], 9 * FINE)
        best = max(
            (
                sum(ndimage.map_coordinates(big, [(py - y0 + dy) * FINE, (px - x0 + dx) * FINE], order=1, mode="constant")),
                dx,
                dy,
            )
            for dx in np.arange(-1, 1.1, 0.5)
            for dy in np.arange(-1, 1.1, 0.5)
        )
        self.pad_at = {p["pad"]: (x - x0 + best[1], y - y0 + best[2]) for p, x, y in zip(self.pads, px, py)}
        self.kind = {p["pad"]: p["kind"] for p in self.pads}
        self.m = m

    def _check(self, k: str, look, rim: dict | None = None) -> dict:
        """Every photo of a layer by itself: where does it fit best to the layer above it? look(photo, x, y): how well it fits when
        it is moved, or nothing if the photo shows too little. And the edge of the die is at the same place in all of them."""
        s, (x0, y0, nx, ny), shown = self.sessions[k], self.frame, []
        r = int(np.hypot(*s.shape) / 2 * np.hypot(s.fx, s.fy)) + 1
        for j in range(len(s.photos)):
            a, b = max(int(s.ox[j]) - r - x0, 2), max(int(s.oy[j]) - r - y0, 2)
            c, d = min(int(s.ox[j]) + r - x0, nx - 2), min(int(s.oy[j]) + r - y0, ny - 2)
            photo = np.nan_to_num(s.sample(j, a + x0, b + y0, c - a, d - b, FINE, s.light), nan=0.0)
            shown.append((look(photo, a, b), {q: at / FINE + (a, b)[q[0]] for q, at in _rim(photo).items()}))
        steps, parts = np.arange(-2, 2.1, 0.25), np.arange(-0.25, 0.26, 0.125)
        for _ in range(1 if rim else 2):  # nobody knows at first where the edge is
            ends, moved = {}, []
            for j, (fits, edge) in enumerate(shown):

                def score(dx, dy, fine):
                    off = np.abs([s.ox[j] + dx - s.table[j, 0], s.oy[j] + dy - s.table[j, 1]]).max()
                    beside = (
                        sum(min(abs(rim[q] - at - (dx, dy)[q[0]]), 2.0) for q, at in edge.items() if q in rim) if rim else 0.0
                    )
                    return (fits(dx, dy, fine) if fits else 0.0) - beside - 0.02 * (abs(dx) + abs(dy)) - max(0.0, off - 1.2)

                _, x, y = max((score(dx, dy, False), dx, dy) for dx in steps for dy in steps)
                _, dx, dy = max((score(x + u, y + v, True), x + u, y + v) for u in parts for v in parts)
                moved.append((dx, dy))
                for q, at in edge.items() if fits else ():
                    ends.setdefault(q, []).append(at + (dx, dy)[q[0]])
            rim = rim or {q: float(np.median(at)) for q, at in ends.items()}
        s.ox, s.oy = s.ox + [dx for dx, _ in moved], s.oy + [dy for _, dy in moved]
        self.m[k] = np.nan_to_num(s.mosaic(*self.frame, FINE), nan=0.0)
        return rim

    def _holes(self, dimples: np.ndarray, photo: np.ndarray, a: int, b: int):
        """Every contact is a hole in the poly, and a dimple in the metal above it."""
        on = _chip(photo)
        if on.sum() < 500:
            return None
        hole = ndimage.gaussian_filter(photo, 5.0) - ndimage.gaussian_filter(photo, 1.5)
        hole = np.where(on, np.clip(hole / (0.25 * np.median(photo[on])), -0.5, 1.0), 0)

        def look(dx, dy):
            v, u = np.round((dimples - (b + dy, a + dx)) * FINE).astype(int).T
            inside = (v >= 0) & (v < on.shape[0]) & (u >= 0) & (u < on.shape[1])
            inside[inside] = on[v[inside], u[inside]]
            return hole[v[inside], u[inside]], inside.sum()

        usual = look(0, 0)[1]
        return None if usual < 4 else lambda dx, dy, fine: (lambda found, n: found.sum() / max(n, usual))(*look(dx, dy))

    @staticmethod
    def _shades(goal: np.ndarray, photo: np.ndarray, a: int, b: int):
        """The diffusion is dark in both photos of the silicon."""
        mine, on = np.abs(_dark(photo)).astype(np.float32), _chip(photo).astype(np.float32)
        if (mine > 0).sum() < 500:
            return None
        half = lambda q: cv2.resize(q, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)  # noqa: E731
        sizes = {
            True: (mine, on, goal.astype(np.float32), FINE),
            False: (half(mine), half(on), half(goal.astype(np.float32)), FINE // 2),
        }

        def look(dx, dy, fine):
            mine, on, goal, step = sizes[fine]
            other = goal[int((b + dy) * step) :, int((a + dx) * step) :][: mine.shape[0], : mine.shape[1]]
            mine, on = (q[: other.shape[0], : other.shape[1]] for q in (mine, on))
            return float((mine * other).sum() / np.sqrt((mine * mine).sum() * (on * other * other).sum() + 1e-9))

        return look


def _rim(m: np.ndarray) -> dict:
    """Where the die ends, as far as this can be seen: (0: x, 1: y; first or last) -> position."""
    seen, dark = _beside(m)
    out = {}
    for axis, (bright, beside) in enumerate(((seen & ~dark, dark), ((seen & ~dark).T, dark.T))):
        rows, n = np.flatnonzero(bright.sum(axis=1) > 3 * FINE), bright.shape[1]
        ends = bright.argmax(axis=1), n - 1 - bright[:, ::-1].argmax(axis=1)
        for side, step in ((0, -3), (1, 3)):
            at = ends[side][rows]
            ok = (at + step >= 0) & (at + step < n)
            ok[ok] = beside[rows[ok], at[ok] + step]
            if ok.sum() > 4 * FINE:
                out[axis, side] = float(np.median(at[ok]))
    return out


def _beside(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What has been photographed at all, and where that is beside the die: large dark areas."""
    seen = m > 0
    dark = (~seen | (m < 0.55 * np.median(m[seen]))).astype(np.uint8)
    dark = cv2.morphologyEx(np.pad(dark, 3 * FINE, constant_values=1), cv2.MORPH_OPEN, np.ones((3 * FINE,) * 2, np.uint8))
    return seen, seen & (dark[3 * FINE : -3 * FINE, 3 * FINE : -3 * FINE] > 0)


def _dark(m: np.ndarray) -> np.ndarray:
    """What is darker than everything around it."""
    on = _chip(m)
    usual = float(np.median(m[on])) if on.any() else 1.0
    q = cv2.blur(np.where(on, m, usual).astype(np.float32), (3, 3)) / usual
    return np.clip(q - cv2.blur(q, (6 * FINE + 1, 6 * FINE + 1)), -0.3, -0.1) + 0.1


def _norm(m: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(m[m > 0], [30, 98])
    return np.clip((m - lo) / (hi - lo), 0, 1)


def _chip(m: np.ndarray) -> np.ndarray:
    """Away from the edge of the photo and from the edge of the die, where everything is dark."""
    dark = (m < 0.55 * np.median(m[m > 0])).astype(np.uint8)
    dark = cv2.morphologyEx(np.pad(dark, 3 * FINE, constant_values=1), cv2.MORPH_OPEN, np.ones((3 * FINE,) * 2, np.uint8))
    return cv2.dilate(dark, np.ones((4 * FINE + 1,) * 2, np.uint8))[3 * FINE : -3 * FINE, 3 * FINE : -3 * FINE] == 0


def _dots(m: np.ndarray, sign: int) -> np.ndarray:
    """Small spots that are brighter (darker) than everything around them."""
    q = sign * (ndimage.gaussian_filter(m, 1.5) - ndimage.gaussian_filter(m, 5.0))
    top = (q == ndimage.maximum_filter(q, 9)) & (m > 0)
    level = np.percentile(q[top], 99.5)
    return top & (q > 0.55 * level)


# ---- what can be seen --------------------------------------------------------------------------------------------------


def _blob(mask: np.ndarray, radius: float, grow: int = 0) -> np.ndarray:
    """Only what has room for a disc of this radius, and a little around it."""
    core = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5) > radius
    if not core.any():
        return np.zeros(mask.shape, bool)
    far = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
    return (far <= radius + 1) & mask if not grow else far <= radius + grow


def _wider(mask: np.ndarray, by: int) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * by + 1,) * 2)) > 0


def _scratches(v: np.ndarray, where: np.ndarray, speaks, slant: float) -> np.ndarray:
    """Long thin straight dark lines. v: a picture, where: samples that may lie on one, speaks: how much the brightness on a
    line and a little to both sides of it speaks for a scratch, as a logarithm, slant: how far it is from the directions of
    the wires at least."""
    out = np.zeros(where.shape, np.uint8)
    found = cv2.HoughLinesP(where.astype(np.uint8) * 255, 1, np.pi / 360, 24, minLineLength=4 * FINE, maxLineGap=10)
    found = found.reshape(-1, 4).astype(float) if found is not None else []
    far = 45 * FINE
    for x0, y0, x1, y1 in sorted(found, key=lambda q: -np.hypot(q[2] - q[0], q[3] - q[1])):
        if out[int((y0 + y1) / 2), int((x0 + x1) / 2)]:
            continue  # known
        a, b = np.array([x0, y0]), np.array([x1, y1])
        for wide in (1.5, 1.0, 0.5):
            n = np.hypot(*(b - a))
            side, t = np.array([-(b - a)[1], (b - a)[0]]) / n, np.arange(-far, n + far)[:, None] / n
            mid, best = int(far + n / 2), (0.0,)
            for p, q in itertools.product(wide * np.arange(-2, 3), repeat=2):  # a little to one side at both ends?
                line = (a + side * p) * (1 - t) + (b + side * q) * t
                one = speaks(*(ndimage.map_coordinates(v, (line + side * d).T[::-1], order=1) for d in (0, 5, -5)))
                left, right = np.cumsum(one[mid::-1]), np.cumsum(one[mid:])  # how far does it go in both directions?
                s, e = mid - int(left.argmax()), mid + int(right.argmax())
                best = max(best, (left.max() + right.max(), p, q, t[s, 0], t[e, 0], one[s : e + 1].mean()))
            if len(best) == 1 or (best[4] - best[3]) * n < 4 * FINE:
                break
            total, p, q, s, e, mean = best
            a, b = a + side * p, b + side * q
            a, b = a + (b - a) * s, a + (b - a) * e
        else:
            u = (b - a) / np.hypot(*(b - a))
            if total > 230 and mean > 1.4 and np.abs(u).min() > slant:
                cv2.line(out, *(tuple(int(round(c)) for c in q) for q in (a - u * 3, b + u * 3)), 1, 5)
    return out > 0


class Seen:
    """One layer on the grid: v is 0 where there is nothing and 1 on a wire or a gate."""

    def __init__(self, m: np.ndarray):
        self.m, self.empty = ndimage.uniform_filter(m, 3), m <= 0
        self.shape = m.shape[0] // FINE, m.shape[1] // FINE

    def _level(self, v: np.ndarray, nothing: np.ndarray, most: float = 0.4, size: int = 9) -> np.ndarray:
        """Takes away how bright nothing is around here."""
        ok = (nothing < most) & (nothing > -0.3) & ~self.empty[FINE // 2 :: FINE, FINE // 2 :: FINE]
        if size < 12:
            level = ndimage.median_filter(np.where(ok, nothing, 0), size)
        else:  # much of it is covered: the mean of what is not
            share = ndimage.uniform_filter(ok.astype(float), size)
            level = ndimage.uniform_filter(np.where(ok, nothing, 0), size) / np.maximum(share, 1e-3) * (share > 0.05)
        level = cv2.resize(ndimage.uniform_filter(level, 3).astype(np.float32), v.shape[::-1], interpolation=cv2.INTER_LINEAR)
        return np.where(self.empty, v, v - level)

    @property
    def hidden(self) -> np.ndarray:
        return self.dark | self.light | self.empty

    def at(self, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
        """Brightness of all points of the grid, or a little beside them."""
        a, b = int(round(dy * FINE)), int(round(dx * FINE))
        return np.roll(self.v, (-a, -b), (0, 1))[::FINE, ::FINE]

    def middles(self, q: np.ndarray, axis: int, places=(3, 4, 5)) -> np.ndarray:
        """Samples between every point and its neighbour to the right (axis 0) or below (axis 1)."""
        return np.stack(
            [(q[::FINE, k::FINE] if axis == 0 else q[k::FINE, ::FINE])[: self.shape[0], : self.shape[1]] for k in places]
        )

    def along(self, axis: int) -> tuple[np.ndarray, np.ndarray]:
        """Brightness in the middle of every edge, and how many of three samples are not hidden."""
        v, h = self.middles(self.v, axis), self.middles(self.hidden, axis)
        seen = (~h).sum(axis=0)
        return np.where(seen > 0, np.where(h, 0, v).sum(axis=0) / np.maximum(seen, 1), 0.0), seen

    def covered(self) -> np.ndarray:
        return self.hidden[::FINE, ::FINE]

    def blurred(self) -> np.ndarray:
        """Points of the grid where dust or a scratch is so near that a dimple or a hole cannot be told."""
        return ndimage.maximum_filter(self.hidden | self.scratched, 9)[::FINE, ::FINE]


class Poly(Seen):
    def __init__(self, m: np.ndarray):
        super().__init__(m)
        s = self.m
        field = float(np.median(s[s > 0]))
        here, half = s[FINE // 2 :: FINE, ::FINE], FINE // 2
        side = np.maximum(np.roll(s, half, 1), np.roll(s, -half, 1))[FINE // 2 :: FINE, ::FINE]
        line = np.percentile(
            here[(here - side) > 0.5 * np.percentile(here - side, 98)], 75
        )  # thin ones; large gates are brighter
        self.v = v = (s - field) / (line - field)
        self.dark, bright = _blob(v < -0.9, 3.0, 3), _blob(v > 0.8, 3.6)
        label, n = ndimage.label(bright)
        for k, (rows, columns) in enumerate(ndimage.find_objects(label)):
            h, w, middle = rows.stop - rows.start, columns.stop - columns.start, (columns.start + columns.stop - 1) / 2 / FINE
            if (
                h > 2.3 * FINE
                and 1.8 * FINE < w < 2.5 * FINE
                and abs(middle - round(middle)) < 0.2
                and (label[rows, columns] == k + 1).mean() > 0.8
            ):
                bright[rows, columns] &= label[rows, columns] != k + 1  # not a flake but a long gate: a rectangle on the grid
        self.light = _wider(bright, 3)
        thin = cv2.morphologyEx(v.astype(np.float32), cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8)) > 0.35
        thin &= (v < -0.45) & ~_wider(_blob(v < -0.55, 3.2, 2) | self.hidden, 2)
        # the diffusion is dark as well, but on both sides
        self.scratched = _scratches(
            v, thin, lambda here, *sides: np.interp(np.minimum(*sides) - here, [0.05, 0.2, 0.45], [-2.5, 0, 2.3]), 0.05
        )


class Diffusion(Seen):
    """Here v is large where it is dark: 0.72 for p, about 0.33 for n."""

    def __init__(self, m: np.ndarray):
        super().__init__(m)
        s = self.m
        field, dark = float(np.median(s[s > 0])), np.percentile(s[::FINE, ::FINE], 2)
        v = (field - s) / (field - dark)
        for _ in range(2):
            v = self._level(v, v[FINE // 2 :: FINE, FINE // 2 :: FINE], 0.15, 21)
            here = v[::FINE, ::FINE]
            v = v * (0.72 / float(np.median(here[(here > 0.55) & (here < 0.9)])))
        self.v = v
        self.dark, self.light = _blob(v > 0.85, 2.4, 3), _blob(v < -0.13, 2.4, 3)
        self.scratched = np.zeros_like(self.dark)


class Metal(Seen):
    """First a quick look: which edges of the grid are bright? Then the photo is predicted from the wires, the contacts below
    them and the vias on top. What the prediction leaves is noise, or dirt: dust and scratches are darker, flakes brighter
    than it. At last everything near dirt is asked again: does the photo fit better with this wire or without it? Dust can
    only make darker and a flake only brighter, so a bright spot under dust still proves a wire, and a dark one under a flake
    that there is none."""

    AROUND = (-1, 0, 1, 2)  # a square of the grid is influenced by the points so far from its upper left corner
    PARTS = {
        "point": (AROUND, AROUND),
        "right": (AROUND[:3], AROUND),
        "down": (AROUND, AROUND[:3]),
        "rail": (AROUND[:3], AROUND),
        "dimple": ((0, 1), (0, 1)),
        "dot": ((0, 1), (0, 1)),
        "both": ((0, 1), (0, 1)),
        "rail dot": ((0, 1), (0, 1)),  # vias are equally bright everywhere, so they stand out less on a brighter wire
    }
    CASES = ("", "dimple", "dot", "both")  # nothing, a contact or a via below, a via on top, both

    def __init__(self, m: np.ndarray, below: Metal | None, quick: bool = False):
        super().__init__(m)
        self._quick()
        first = self._first()
        self.rails = self._rails(first) if below is None else {}
        self._even(first, quick)
        self._fit(first, below)
        if not quick:
            self._ask(first)

    # -- the quick look

    def _quick(self) -> None:
        s, half = self.m, FINE // 2
        centre = s[half::FINE, half::FINE]
        lo = float(np.median(centre[centre > 0]))
        middle = np.concatenate([s[::FINE, half::FINE].ravel(), s[half::FINE, ::FINE].ravel()])
        hi = float(np.median(middle[middle > lo + 0.45 * (np.percentile(middle, 99.5) - lo)]))
        v, self.unit = (s - lo) / (hi - lo), hi - lo
        # no wire goes through the middles of the squares of the grid: that is how bright nothing is around here
        self.v = v = self._level(v, v[half::FINE, half::FINE])
        soft = cv2.blur(v.astype(np.float32), (5, 5))
        self.broad, spoiled = np.zeros(self.shape, bool), np.zeros(v.shape, bool)
        flake = v > 0.55
        label, n = ndimage.label(_wider(_blob(flake, 4.6), 2))
        for k, box in enumerate(ndimage.find_objects(label)):
            if max(q.stop - q.start for q in box) > 7 * FINE:  # a pad or a supply wire; the dimples in it are no holes
                around = tuple(slice(max(0, q.start - FINE), q.stop + FINE) for q in box)
                near = _wider(label[around] == k + 1, FINE)
                part = ndimage.binary_closing(np.pad(flake[around] & near, FINE), np.ones((7, 7), bool))
                part = ndimage.binary_opening(part, np.ones((9, 9), bool))
                part = ndimage.binary_erosion(part, np.ones((5, 5), bool))[FINE:-FINE, FINE:-FINE]
                grid = np.zeros_like(flake)
                grid[around] = part & near
                self.broad |= grid[::FINE, ::FINE][: self.shape[0], : self.shape[1]]
            else:
                spoiled[box] |= label[box] == k + 1
        # a dimple at the corner of a wide wire takes the corner away
        w, outer = self.broad, [self.at(dx, dy) for dx, dy in itertools.product((0.375, -0.375), repeat=2)]
        near = {(dx, dy): np.roll(w, (dy, dx), (0, 1)) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        lit = sum((q > 0.5).astype(int) for q in outer)
        self.broad = w | np.any(
            [near[dx, 0] & near[0, dy] & near[dx, dy] & (lit >= 2) for dx in (-1, 1) for dy in (-1, 1)], axis=0
        )
        # pads and supply wires are long; what sticks out of one is a flake that lies next to it
        long = [ndimage.binary_opening(self.broad, np.ones(size, bool)) for size in ((1, 7), (7, 1))]
        bumps = self.broad & ~(long[0] | long[1])
        self.broad &= ~bumps
        around = np.roll(np.kron(bumps, np.ones((FINE, FINE), bool)), (-FINE // 2, -FINE // 2), (0, 1))
        spoiled[: around.shape[0], : around.shape[1]] |= (
            _wider(around, 2) & _wider(flake, 2)[: around.shape[0], : around.shape[1]]
        )[: spoiled.shape[0], : spoiled.shape[1]]
        self.dark = _wider(_blob(soft < -0.20, 2.0, 3) | _blob(soft < -0.15, 3.7, 3), 1)
        self.light = _wider(spoiled, 3) | _wider(_wider(spoiled, 6) & (soft > 0.45), 2)
        self.scratched = np.zeros_like(self.dark)

    def _first(self) -> list[np.ndarray]:
        """Is there a wire from (x, y) to the right (0) and down (1)? 1 yes, 0 no, -1 hidden or doubtful."""
        both = []
        for axis in (0, 1):
            step = (lambda t: (t, 0)) if axis == 0 else (lambda t: (0, t))
            both.append((*self.along(axis), (self.at(*step(0.25)) + self.at(*step(0.75))) / 2))
        level = self._around(both)
        out = []
        for m, s, e in both:
            lit = (self.at() > 0.08) | self.blurred()  # a wire goes on to the next point of the grid; a landing pad does not
            yes = (m > 0.55 * level) & (m > 0.75 * e) & lit & np.roll(lit, -1, 1 - len(out))
            no = (m < 0.3 * level) & (m > -0.25)
            out.append(np.where((s >= 2) & (yes | no), yes.astype(int), -1))
        for axis, found in enumerate(out):
            # between a point inside a pad or a supply wire and one outside: a wire is brighter than the rim next to it
            step = (lambda along, across: (along, across)) if axis == 0 else (lambda along, across: (across, along))
            other = np.roll(self.broad, -1, 1 - axis)
            for outside, places in ((self.broad & ~other, (0.75, 0.625)), (other & ~self.broad, (0.25, 0.375))):
                more = [self.at(*step(q, 0.0)) - (self.at(*step(q, 0.5)) + self.at(*step(q, -0.5))) / 2 for q in places]  # noqa: B023
                found[outside & (found == 1) & (np.maximum(*more) < 0.3)] = 0
        return out

    @staticmethod
    def _around(both: list) -> np.ndarray:
        """How bright are the wires around here? Where the acid was too strong everything is fainter."""
        sure = [np.where((s >= 2) & (m > 0.38) & (m > 0.88 * e), 1.0, 0.0) for m, s, e in both]
        count = sum(ndimage.uniform_filter(w, 9) for w in sure)
        level = sum(ndimage.uniform_filter(m * w, 9) for (m, _, _), w in zip(both, sure)) / np.maximum(count, 1e-6)
        return np.where(count > 3 / 81, np.clip(level, 0.4, 1.0), 1.0)

    def _rails(self, first: list) -> dict:
        """The supply wires of the first metal are wider than the others, and straight from one end to the other: row -> ends."""
        ny, nx = self.shape
        middle, *sides = (
            np.mean([np.roll(self.v, -d, 0)[::FINE, k::FINE][:ny, :nx] for k in range(2, 7)], axis=0) for d in (0, 3, -3)
        )
        wide, out = np.minimum(*sides) / np.maximum(middle, 0.2), {}
        for y in range(ny):
            row = np.flatnonzero(first[0][y] == 1)
            if len(row) > 30 and np.median(wide[y, row]) > 0.33:
                out[y] = int(row[0]), int(row[-1]) + 1
        rows = sorted(out)
        for half in (rows[::2], rows[1::2]):  # those of one supply are equally long, whatever hides their ends
            for y in half:
                a, b = (int(np.median([out[r][k] for r in half])) for k in (0, 1))
                out[y] = a if 0 < out[y][0] - a < 5 else out[y][0], b if 0 < b - out[y][1] < 5 else out[y][1]
        return out

    # -- the prediction

    def _even(self, first: list, quick: bool) -> None:
        """Where the acid was too strong everything is fainter: how bright are the wires around here?"""
        ny, nx = self.shape
        bright, sure = np.stack([self.along(axis)[0] for axis in (0, 1)]), np.stack([a == 1 for a in first])
        for axis in (0, 1):
            sure[axis] &= ~(self.broad | np.roll(self.broad, -1, 1 - axis))
        sure[0][list(self.rails)] = False
        if quick:  # dirt on the camera shall not count: the median of what is around
            level = np.ones(self.shape)
            for y, x in itertools.product(range(1, ny, 3), range(1, nx, 3)):
                q = np.s_[:, max(0, y - 4) : y + 5, max(0, x - 4) : x + 5]
                q = bright[q][sure[q]]
                level[y - 1 : y + 2, x - 1 : x + 2] = np.median(q) if len(q) > 5 else 1.0
        else:
            count, total = (ndimage.gaussian_filter(q.sum(axis=0), 1.5, mode="constant") for q in (sure * 1.0, bright * sure))
            level = np.where(count > 0.02, total / np.maximum(count, 1e-6), 1.0)
        level = np.clip(level, 0.4, 1.15).astype(np.float32)
        self.faded, self.gain = ndimage.minimum_filter(level, 5) < 0.93, np.ones((2, *self.shape), np.float32)
        whole = cv2.resize(level, (nx * FINE, ny * FINE), interpolation=cv2.INTER_LINEAR)
        whole = np.roll(whole, (-FINE // 2, -FINE // 2), (0, 1))
        self.v, self.unit = self.v[: ny * FINE, : nx * FINE] / whole, self.unit * whole
        self.dark, self.light, self.scratched, self.empty = (
            q[: ny * FINE, : nx * FINE] for q in (self.dark, self.light, self.scratched, self.empty)
        )

    def _squares(self, v: np.ndarray) -> np.ndarray:
        ny, nx = self.shape
        return v.reshape(ny, FINE, nx, FINE).transpose(0, 2, 1, 3).reshape(ny, nx, FINE * FINE)

    def _picture(self, squares: np.ndarray) -> np.ndarray:
        ny, nx = self.shape
        return squares.reshape(ny, nx, FINE, FINE).transpose(0, 2, 1, 3).reshape(ny * FINE, nx * FINE)

    def _parts(self, dimple: np.ndarray, dot: np.ndarray) -> np.ndarray:
        """For every square of the grid: which points, wires, dimples and dots are around it."""
        ny, nx = self.shape
        point = self.on[0] | self.on[1] | dimple | dot
        point[:, 1:] |= self.on[0][:, :-1]
        point[1:] |= self.on[1][:-1]
        row = np.zeros(self.shape, bool)
        row[list(self.rails)] = True
        maps = {"point": point, "right": self.on[0], "down": self.on[1], "rail": self.on[0] & row, "dimple": dimple & ~dot}
        maps |= {"dot": dot & ~dimple & ~row, "both": dimple & dot, "rail dot": dot & ~dimple & row}
        out = [np.ones(self.shape, np.float32)]
        for part, (a, b) in self.PARTS.items():
            q = np.pad(maps[part].astype(np.float32), 2)
            out += [q[2 + dy : 2 + dy + ny, 2 + dx : 2 + dx + nx] for dx in a for dy in b]
        return np.stack(out, axis=-1)

    def _fit(self, first: list, below: Metal | None) -> None:
        """Least squares: how does every part change the brightness around it? What cannot be told apart, because in the upper
        metals nearly every wire ends at a via, is taken from the first metal."""
        self.on, self.row = [a == 1 for a in first], np.zeros(self.shape, int)
        self.row[list(self.rails)] = 1
        for y, (a, b) in self.rails.items():
            self.on[0][y, a:b] = True
        none = np.zeros(self.shape, bool)
        unsure = (first[0] < 0) | (first[1] < 0)
        spoiled = ndimage.maximum_filter(unsure | self._squares(self.hidden).any(axis=2) | self.broad, 5)
        good = ~spoiled
        good[:EDGE_OF_DIE] = good[-EDGE_OF_DIE:] = good[:, :EDGE_OF_DIE] = good[:, -EDGE_OF_DIE:] = False
        # how bright is a point, compared with the wires that meet there?
        total, count = np.zeros(self.shape), np.zeros(self.shape)
        for axis, on in enumerate(self.on):
            middle = self.along(axis)[0] * on
            total, count = total + middle, count + on
            total[(slice(1, None), slice(None))[:: 1 if axis else -1]] += middle[(slice(-1), slice(None))[:: 1 if axis else -1]]
            count[(slice(1, None), slice(None))[:: 1 if axis else -1]] += on[(slice(-1), slice(None))[:: 1 if axis else -1]]
        own = self.at() - np.where(count > 0, total / np.maximum(count, 1), 0.78)
        there = ((count > 0) | ((self.at() > 0.3) & ~unsure)) & ~self.broad
        squares = self._squares(self.v)
        for _ in range(3):
            self.dimple, self.dot = there & (own < -0.25), there & (own > np.where(self.row, 0.20, 0.25))
            if below is not None:
                self.dimple |= there & below.dot
            a, b = self._parts(self.dimple, self.dot)[good], squares[good]
            weight, known = (1.0, 0.0) if below is None else (50.0, below.known)
            for _ in range(2):
                c = np.linalg.solve(a.T @ a + weight * np.eye(a.shape[1]), a.T @ b + weight * known)
                if self.rails:  # few vias stand on a supply wire. They end at the same brightness, so there is less to add
                    parts = list(np.cumsum([1] + [len(u) * len(v) for u, v in self.PARTS.values()]))
                    dot, short = (slice(parts[k], parts[k + 1]) for k in ([*self.PARTS].index(p) for p in ("dot", "rail dot")))
                    c[short] = c[dot] * np.clip(1 - (np.median(self.at()[self.row > 0]) - 1) / c[dot].max(), 0.3, 1.0)
                ok = np.abs(b - a @ c).max(axis=1) < 0.4
                a, b = a[ok], b[ok]
            own = ndimage.uniform_filter(self.v - self._picture(self._parts(none, none) @ c), 3)[::FINE, ::FINE]
        self.rest = (self.v - self._picture(self._parts(self.dimple, self.dot) @ c)).astype(np.float32)
        self.known, self.template, k = c.copy(), {"": np.zeros((4 * FINE, 4 * FINE), np.float32)}, 1
        for part, (a, b) in self.PARTS.items():
            t = self.template[part] = np.zeros((4 * FINE, 4 * FINE), np.float32)  # the point is in the middle
            for dx, dy in itertools.product(a, b):
                t[(2 - dy) * FINE : (3 - dy) * FINE, (2 - dx) * FINE : (3 - dx) * FINE] = c[k].reshape(FINE, FINE)
                self.known[k] *= "rail" not in part
                k += 1

    def expected(self) -> np.ndarray:
        """What the whole layer should look like without any dirt."""
        return self.m[: self.v.shape[0], : self.v.shape[1]] - self.rest * self.unit

    # -- one wire more or less

    def _metal(self, x: int, y: int) -> int:
        """How many wires meet at a point."""
        return int(self.on[0][y, x]) + int(self.on[1][y, x]) + int(self.on[0][y, x - 1]) + int(self.on[1][y - 1, x])

    def _change(self, x: int, y: int, axis: int) -> np.ndarray:
        """What an edge adds to the picture, 3 steps in all directions from its first point."""
        out = np.zeros((6 * FINE, 6 * FINE), np.float32)
        out[FINE : 5 * FINE, FINE : 5 * FINE] = self.template["down" if axis else "right"] + (
            self.template["rail"] if axis == 0 and y in self.rails else 0
        )
        for dx, dy in ((0, 0), (1 - axis, axis)):
            p = y + dy, x + dx
            if self._metal(p[1], p[0]) == self.on[axis][y, x] and not (self.dimple[p] or self.dot[p] or self.broad[p]):
                out[(1 + dy) * FINE : (5 + dy) * FINE, (1 + dx) * FINE : (5 + dx) * FINE] += self.template["point"]
        return out

    @staticmethod
    def _cost(left: np.ndarray, dark: np.ndarray, light: np.ndarray, rim: np.ndarray | bool = False) -> np.ndarray:
        """How badly the photo is explained. Dust can only make darker, also around it, a flake only brighter."""
        some = np.where(light, 0.35, RIM * rim)  # nearly as bright as a wire; half transparent
        left = np.where(dark & (left < 0) | light & (left > 0), 0, np.where(left < 0, np.minimum(left + some, 0), left))
        return np.minimum(left * left, 0.25).sum(axis=(-2, -1)) / 0.1

    def _fainter(self, x: int, y: int, axis: int) -> tuple:
        """Where the acid has eaten into the wires, one of them may be fainter than expected, but not if all around are bright."""
        if not self.faded[y, x]:
            return (1.0,)
        around = self.bright[:, max(0, y - 1) : y + 2, max(0, x - 1) : x + 2].copy()
        around[axis, min(y, 1), min(x, 1)] = np.nan
        around = around[np.isfinite(around)]
        least = around.min() - 0.2 if len(around) > 1 else 0.4
        return (1.0, *(g for g in (0.85, 0.7, 0.55, 0.4) if g > least))

    def _useless(self) -> np.ndarray:
        """Where it means nothing that the photo is darker than it should be: under dust, and right on a flake, which has its
        own brightness, whatever is below it."""
        return self.dark | self.scratched | self.empty | self.light & (self.v > 0.7)

    def _wires(self, edges: list, turns: int = 3, end: int = -1) -> dict:
        """With this wire or without it? How much speaks for every one of these edges. end: how much of its ends to leave out,
        because other wires may meet it there."""
        speaks, a, dark, light = {}, 3 * FINE, self._useless(), self.light
        rim = _wider(self.dark | self.scratched, 3)
        for _ in range(turns):
            same = True
            for x, y, axis in edges:
                add, big = self._change(x, y, axis), np.s_[FINE * (y - 3) : FINE * (y + 3), FINE * (x - 3) : FINE * (x + 3)]
                box = np.s_[a - 4 : a + 5, a + end : a + FINE + 1 - end][:: 1 - 2 * axis]
                on, gain = self.on[axis][y, x], self.gain[axis, y, x]
                without = (self.rest[big] + gain * add if on else self.rest[big])[box]
                q = dark[big][box], light[big][box], rim[big][box]
                wire, g = min(
                    (float(self._cost(without - g * add[box], *q)) + 16 * (1 - g), g) for g in self._fainter(x, y, axis)
                )
                speaks[x, y, axis] = more = float(self._cost(without, *q)) - wire
                now = more > 5 or (x, y, axis) in self.certain  # what dust hides is not there as long as nothing speaks for it
                if now != on or on and g != gain:
                    self.rest[big] += on * gain * add - now * g * add
                    self.on[axis][y, x], self.gain[axis, y, x], same = now, g, False
            if same:
                break
        return speaks

    def looks(self) -> np.ndarray:
        """What does every point look like: like nothing special, with a dimple, a dot or both? The costs of all four cases."""
        around = lambda q: np.lib.stride_tricks.sliding_window_view(np.pad(q, 4), (9, 9))[::FINE, ::FINE]  # noqa: E731
        dark, light, bare = around(self._useless()), around(self.light), around(self.rest)
        part = {k: t[2 * FINE - 4 : 2 * FINE + 5, 2 * FINE - 4 : 2 * FINE + 5] for k, t in self.template.items()}
        wires = np.pad(self.on[0], 1)[1:-1, :-2] | np.pad(self.on[1], 1)[:-2, 1:-1] | self.on[0] | self.on[1] | self.broad
        alone = np.where(wires[..., None, None], 0, part["point"])  # a landing pad
        now = self.dimple + 2 * self.dot
        cases = np.stack([[part[case], part["rail dot" if case == "dot" else case]] for case in self.CASES])
        bare = bare + cases[now, self.row] + alone * (now > 0)[..., None, None]
        frame = np.ones((9, 9), bool)
        frame[1:-1, 1:-1] = False
        # a whole stretch of wire can be brighter or fainter than usual; a dimple or a dot is something in its middle only
        wire = np.where(frame & ~dark & ~light, around(self.v) - bare, 0)
        most = (wire * wire).sum(axis=(2, 3))
        bare -= (np.clip((wire * bare).sum(axis=(2, 3)) / (most + 1), -0.3, 0.3))[..., None, None] * (around(self.v) - bare)
        ground = np.median(bare[..., frame], axis=2)[..., None, None]  # what lies below shines through
        bare -= np.where(wires[..., None, None], 0, np.clip(ground, -0.15, 0.35))
        # on a pad or a wide wire: only what lies on it, compared with the rest of it
        area = np.roll(np.kron(self.broad, np.ones((FINE, FINE), bool)), (-FINE // 2, -FINE // 2), (0, 1))
        area = cv2.erode(area.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        here = np.where(around(area)[self.broad], around(self.v)[self.broad], np.nan)
        with np.errstate(all="ignore"):
            bare[self.broad] = np.nan_to_num(here - np.nanmedian(here, axis=(1, 2), keepdims=True))
        beside = np.zeros(bare.shape, bool)
        beside[self.broad] = ~around(area)[self.broad]
        return np.stack(
            [self._cost(np.where(beside, 0, bare - (cases[k][self.row] + alone if k else 0)), dark, light) for k in range(4)],
            axis=-1,
        )

    def _points(self, points: list) -> None:
        """Dimples and dots at these points."""
        looks = self.looks() + (0, 4, 4, 6)
        for x, y in points:
            best, now = int(looks[y, x].argmin()), self.dimple[y, x] + 2 * self.dot[y, x]
            if best != now:
                alone = 0 if self._metal(x, y) else self.template["point"]
                before, after = (
                    self.template["rail dot" if k == 2 and y in self.rails else self.CASES[k]] for k in (now, best)
                )
                change = before - after + alone * (int(now > 0) - int(best > 0))
                self.rest[FINE * (y - 2) : FINE * (y + 2), FINE * (x - 2) : FINE * (x + 2)] += change
                self.dimple[y, x], self.dot[y, x] = best & 1, best & 2

    def _dirt(self) -> None:
        """Dust, flakes and scratches: what the prediction leaves. Next to pads the quick look has to do."""
        apart = np.kron(ndimage.maximum_filter(self.broad, 3), np.ones((FINE, FINE), bool))
        apart = np.roll(apart, (-FINE // 2, -FINE // 2), (0, 1)) | self.empty
        edge = EDGE_OF_DIE * FINE
        apart[:edge] = apart[-edge:] = apart[:, :edge] = apart[:, -edge:] = True
        left = np.where(apart, 0, self.rest).astype(np.float32)
        soft, fine = cv2.blur(left, (5, 5)), cv2.blur(left, (3, 3))
        spot = lambda q, core: _wider(_blob(q[0], core, 3) | _blob(q[0], core, 8) & q[1], 1)  # noqa: E731
        dark, black = spot((soft < -0.20, fine < -0.12), 2.0), cv2.blur(self.v.astype(np.float32), (5, 5)) < -0.15
        label, _ = ndimage.label(dark)  # dust is darker than anything else; or else a wire was predicted that is not there
        self.dark = (np.bincount(label[black], minlength=label.max() + 1) > 12)[label] & dark | self.dark & apart
        self.light = spot((soft > 0.25, fine > 0.15), 2.6) | self.light & apart
        thin = cv2.morphologyEx(left, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8)) > 0.07
        thin &= (left < -0.10) & ~_wider(self.hidden, 3)
        self.scratched = _scratches(
            left, thin, lambda here, *_: np.interp(here, [-0.16, -0.10, -0.06, 0.0, 0.15], [3, 1.5, -0.5, -3, -1.5]), 0.05
        )
        self.dark |= _blob(
            black & (soft < -0.16) & ~apart & ~_wider(self.scratched, 2), 1.5, 3
        )  # a small speck that hides just the gap between two ends

    def _ask(self, first: list) -> None:
        """The edges that the quick look has left open, then everything that dirt touches."""
        ny, nx = self.shape
        inside, dirt = np.zeros(self.shape, bool), (self.dark, self.light)
        inside[EDGE_OF_DIE + 1 : -EDGE_OF_DIE - 2, EDGE_OF_DIE + 1 : -EDGE_OF_DIE - 2] = True
        free = [inside & ~self.broad & ~np.roll(self.broad, -1, 1 - axis) for axis in (0, 1)]
        middle = cv2.blur(self.v.astype(np.float32), (3, 3))[FINE // 2 :: FINE, FINE // 2 :: FINE]
        flake = ndimage.maximum_filter(middle > 0.7, 5)  # as bright as a wire in the middle of a square
        edges = lambda where: [(x, y, axis) for axis in (0, 1) for y, x in np.argwhere(where[axis] & free[axis]).tolist()]  # noqa: E731
        ends = lambda es: sorted(
            {q for x, y, axis in es for q in ((x, y), (x + 1 - axis, y + axis)) if not self.broad[q[1], q[0]]}
        )  # noqa: E731
        rail = np.zeros((2, ny, nx), bool)  # a supply wire has no gaps
        for y, (a, b) in self.rails.items():
            rail[0, y, a:b] = True
        # but a bright line with nothing on either side of it is a wire
        shifted = lambda axis, d: self.middles(np.roll(self.v, d, axis), axis)  # noqa: E731
        thin = [
            (shifted(axis, 0).min(axis=0) > 0.55) & (np.maximum(shifted(axis, 4), shifted(axis, -4)).max(axis=0) < 0.4)
            for axis in (0, 1)
        ]
        todo = edges([(a < 0) & (~flake | t) & ~r for a, t, r in zip(first, thin, rail)])
        self.dark, self.light = np.zeros((2, *self.v.shape), bool)
        self.bright = np.stack([np.where(a == 1, self.along(axis)[0], np.nan) for axis, a in enumerate(first)])
        self.certain = set(edges([(b < 0.85) & self.faded for b in self.bright]))  # how bright are they exactly?
        self._wires([*todo, *self.certain])
        self._points(ends(todo))
        self._wires(todo, 1)
        self.dark, self.light = dirt
        self._dirt()
        rest = cv2.blur(self.rest, (3, 3))  # a small flake between two wires looks like a wire, but it is too wide
        for axis, side in itertools.product((0, 1), (-FINE // 2, FINE // 2)):
            beside = self.middles(np.roll(rest, -side, axis), axis).mean(axis=0)
            for y, x in np.argwhere(self.on[axis] & free[axis] & (beside > 0.22)).tolist():
                y, x = y * FINE + side * (axis == 0), x * FINE + side * (axis == 1)
                square = (
                    slice(max(y - FINE // 2 * (axis == 0), 0), y + FINE // 2 + FINE // 2 * (axis == 1) + 1),
                    slice(max(x - FINE // 2 * (axis == 1), 0), x + FINE // 2 + FINE // 2 * (axis == 0) + 1),
                )
                self.light[square] |= cv2.dilate((rest[square] > 0.12).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        near = [self.middles(ndimage.maximum_filter(self.hidden | self.scratched, 7), axis, (4,))[0] for axis in (0, 1)]
        todo = list(
            dict.fromkeys(
                todo + edges([n & ~r for n, r in zip(near, rail)]) + edges([(a < 0) & ~r for a, r in zip(first, rail)])
            )
        )
        self._wires(todo)
        self._points(ends(todo))
        self._wires(todo)
        speaks = {(x, y, axis): SPEAKS if thin[axis][y, x] else more for (x, y, axis), more in self._wires(todo, 1, 2).items()}
        self.wires, self.unsure = set(), {}
        for axis, a in enumerate(self.on):
            self.wires |= {(x, y, axis) for y, x in np.argwhere(a & ~(self.broad & np.roll(self.broad, -1, 1 - axis))).tolist()}
        for axis, a in enumerate(first):  # next to a pad the quick look has to do
            for y, x in np.argwhere((a < 0) & ~free[axis] & near[axis] & ~rail[axis]).tolist():
                speaks.setdefault((x, y, axis), 0.0)
        for e, more in speaks.items():
            if more >= SPEAKS:
                self.wires.add(e)
            elif more > AGAINST:
                self.wires.discard(e)
                self.unsure[e] = 1 - 1.2 * more
        self.wide = {(x, y) for y, x in np.argwhere(self.broad).tolist()}

    def degree(self) -> dict:
        n = {}
        for e in self.wires:
            for q in ends_of(e):
                n[q] = n.get(q, 0) + 1
        return n


# ---- what cannot be seen -------------------------------------------------------------------------------------------------
# A wire ends only at a contact, a via or a pad, a contact or a via always has a wire, and no two ways lead from one place to
# another. Where something is hidden, wires end in nothing or a contact has none. Then wires are drawn on, as short and as
# straight as possible, until everything has an end again.


class Nets:
    """What is connected with what."""

    def __init__(self):
        self.up = {}

    def find(self, q):
        root = q
        while self.up.get(root, root) != root:
            root = self.up[root]
        while self.up.get(q, q) != root:
            self.up[q], q = root, self.up[q]
        return root

    def join(self, a, b) -> bool:
        a, b = self.find(a), self.find(b)
        self.up[a] = b
        return a != b


def edges_at(q: tuple) -> list[tuple]:
    """The four places for a wire at a point: (edge, other end). An edge is (x, y, axis), to the right (0) or down (1)."""
    x, y = q
    return [((x, y, 0), (x + 1, y)), ((x, y, 1), (x, y + 1)), ((x - 1, y, 0), (x - 1, y)), ((x, y - 1, 1), (x, y - 1))]


def ends_of(e: tuple) -> tuple:
    x, y, axis = e
    return (x, y), (x + 1 - axis, y + axis)


class Sense:
    """Does a circuit make sense? Every gate has to be driven, by p and by n transistors; no transistor ends in nothing; and
    nothing pulls a net up while something as strong pulls it down. Only what is near the nets in question is looked at, and
    nobody is blamed for what may be hidden somewhere else."""

    BITS = 128  # that many combinations of inputs at once
    ALONE = 0.6  # so much of the time may a net be left alone that keeps its charge
    MOST, LINKED = 30.0, 5.0  # what one gate can cost at most; and if there may be a hidden wire that nobody has asked for yet

    def __init__(self, transistors: list[tuple], pads: dict, charge: bool = False):
        """transistors: (kind, gate, end, other end, weak) with names of nets; pads: net -> [(pad, kind)]; charge: the
        flip-flops of this chip keep their state as a charge, so that nets are left alone half of the time"""
        self.ts, self.pads = transistors, pads
        self.gates, self.ends = {}, {}
        for k, (_, g, a, b, _) in enumerate(transistors):
            self.gates.setdefault(g, []).append(k)
            for n in {a, b}:
                self.ends.setdefault(n, []).append(k)
        self.nets = sorted({n for t in transistors for n in t[1:4]}, key=str)
        self.supply = {n: name for n, ps in pads.items() for name, kind in ps if kind == "supply"}
        self.source = {n for n, ps in pads.items() if any(kind != "output" for _, kind in ps)}
        self.charge, self.idle, self.looked = charge, {}, set()

    def _passes_on(self, nets) -> bool:
        """Goes on through a p and an n transistor side by side."""
        there = {"p": set(), "n": set()}
        for n in nets:
            for k in self.ends.get(n, ()):
                kind, _, a, b, _ = self.ts[k]
                there[kind].add(b if a == n else a)
        return bool((there["p"] & there["n"]) - set(self.supply))

    def _lacks(self, nets) -> float:
        """One net, perhaps of several pieces: does it miss something, whatever its neighbours do?"""
        pads = [kind for n in nets for _, kind in self.pads.get(n, ())]
        ends = [self.ts[k][0] for n in nets for k in self.ends.get(n, ())]
        loads = sum(len(self.gates.get(n, ())) for n in nets)
        if any(kind != "output" for kind in pads):
            return 0.0 if loads or ends else 3.0
        if loads or pads:
            return 4.0 * (("p" not in ends) + ("n" not in ends) + (not ends))
        if len(ends) < 2:
            return 6.0 - 2 * len(ends)
        return 3.0 if "p" in ends and "n" in ends and not self._passes_on(nets) else 0.0

    def broken(self, nets) -> bool:
        return self._lacks(nets) > 0

    def cost(self, asked: set, name, unknown=frozenset(), soft=frozenset()) -> float:
        """asked: the nets that end in the hidden place; name(net): which nets are one now; unknown: nets that end in another
        hidden place as well; soft: nets that touch a place where something may be hidden, though nobody has asked for it."""
        together = {}
        for n in sorted(asked, key=str):
            together.setdefault(name(n), []).append(n)
        self.looked.update(asked)
        total = 0.0
        for nets in together.values():
            pads = [p for n in nets for p in self.pads.get(n, ())]
            if len([p for p in pads if p[1] != "output"]) > 1 or len(pads) > 2:
                return 1e3
            high = next((name == HIGH for name, kind in pads if kind == "supply"), None)
            if high is not None:
                # p transistors end at the supply, n transistors at ground, and nothing else does
                wrong = any(self.ts[k][0] == ("n" if high else "p") for n in nets for k in self.ends.get(n, ()))
                total += 8 * wrong + 8 * (len(pads) > 1) + 2 * min(sum(len(self.gates.get(n, ())) for n in nets), 2)
            elif unknown.isdisjoint(nets):
                total += min(self._lacks(nets), self.MOST if soft.isdisjoint(nets) else self.LINKED)
        return total + (self._gates(together, name, unknown, soft) if total < 60 else 0)

    def _group(self, start, name, members) -> tuple[set, list]:
        """All nets that are connected with one through channels, and the transistors in between."""
        todo, nets, found = [start], {start}, set()
        while todo:
            for n in members(todo.pop()):
                for k in self.ends.get(n, ()):
                    if k not in found:
                        found.add(k)
                        for other in self.ts[k][2:4]:
                            r = name(other)
                            if r not in nets and self.source.isdisjoint(members(r)):
                                nets.add(r)
                                todo.append(r)
        return nets, sorted(found)

    def _gates(self, together: dict, name, unknown, soft) -> float:
        """The gates that drive the nets in question, those that listen to them, and what drives the inputs of all of these."""
        members = lambda r: together.get(r, (r,))  # noqa: E731
        has = lambda r, what: not what.isdisjoint(members(r))  # noqa: E731
        named = lambda k: (self.ts[k][0] == "p", *map(name, self.ts[k][1:4]), self.ts[k][4])  # noqa: E731
        groups, owner = [], {}

        def add(r) -> list:
            if r in owner or has(r, self.source):
                return []
            nets, ts = self._group(r, name, members)
            owner.update(dict.fromkeys(nets, len(groups)))
            groups.append((nets, [named(k) for k in ts]))
            return groups[-1][1]

        first = [t for r in together for t in add(r)]
        for t in [named(k) for r in together for n in members(r) for k in self.gates.get(n, ())[:12]]:
            first += [t] + add(t[2]) + add(t[3])
        for t in list(first):
            first += add(t[2]) + add(t[3])
        judged = len(groups)
        for t in first:
            add(t[1])
        self.looked.update(n for _, ts in groups for t in ts for r in t[1:4] for n in members(r))
        vague = [any(has(r, unknown) for r in nets) for nets, _ in groups]
        dim = [v or any(has(t[1], unknown) for t in ts) for v, (_, ts) in zip(vague, groups)]
        costs, sure = [0.0] * judged, []
        for i, (nets, ts) in enumerate(groups[:judged]):
            if vague[i]:
                continue
            ends = {r for t in ts for r in t[2:4]} - nets
            if all(has(r, self.supply.keys()) for r in ends) and any(
                n in self.gates or n in self.pads for r in nets for n in members(r)
            ):
                costs[i] += 8.0 * (2 - len({self.supply[n] for r in ends for n in members(r) if n in self.supply}))
            if not dim[i] and not any(dim[owner[t[1]]] for t in ts if t[1] in owner):
                sure.append(i)
        if sure:
            for i, c in self._try(groups, set(sure), members).items():
                costs[i] += c
        return sum(min(c, self.LINKED if any(has(r, soft) for r in groups[i][0]) else self.MOST) for i, c in enumerate(costs))

    def _try(self, groups: list, sure: set, members) -> dict:
        """Any inputs, many at once. What drives what is left open here gets random values."""
        full, rng, value = (1 << self.BITS) - 1, random.Random(1), {}
        for _, ts in groups:
            for r in (r for t in ts for r in t[1:4]):
                if r not in value:
                    supply = next((self.supply[n] for n in members(r) if n in self.supply), None)
                    value[r] = rng.getrandbits(self.BITS) if supply is None else full if supply == HIGH else 0
        heard = {r for r in value if any(n in self.gates for n in members(r))}
        fights, idle = {}, {}
        for _ in range(14):
            before = dict(value)
            for i, (nets, ts) in enumerate(groups):
                on = [(p, a, b, value[g] ^ full if p else value[g], weak) for p, g, a, b, weak in ts]

                def reach(high: bool, strong: bool):
                    """Where a level gets to: from the supplies and the inputs through the open transistors."""
                    at = {n: 0 if n in nets else value[n] if high else value[n] ^ full for t in on for n in t[1:3]}  # noqa: B023
                    # p transistors pull up, n transistors pull down; a long one gives way
                    wires = [t for t in on if not strong or t[0] == high and not t[4]]  # noqa: B023
                    again = True
                    while again:
                        again = False
                        for _, a, b, g, _ in wires:
                            both = (at[a] | at[b]) & g
                            if b in nets and both & ~at[b]:  # noqa: B023
                                at[b], again = at[b] | both, True
                            if a in nets and both & ~at[a]:  # noqa: B023
                                at[a], again = at[a] | both, True
                    return at

                up, down, up2, down2 = reach(True, True), reach(False, True), reach(True, False), reach(False, False)
                fights[i], idle[i] = 0, {}
                for n in nets & up.keys():
                    u, d = up[n], down[n]
                    u2, d2 = up2[n] & ~(u | d), down2[n] & ~(u | d)
                    value[n] = (value[n] | (u & ~d) | (u2 & ~d2)) & ~((d & ~u) | (d2 & ~u2)) & full
                    fights[i] = max(fights[i], (u & d).bit_count())
                    if n in heard:
                        idle[i][n] = (full & ~(up2[n] | down2[n] | u | d)).bit_count()
            if value == before:
                break
        self.idle, out = {}, {}
        for i in sure:
            self.idle |= idle[i]
            alone = sum(max(0, x - int(self.ALONE * self.BITS)) if self.charge else x for x in idle[i].values())
            out[i] = (
                (6.0 + 6.0 * fights[i] / self.BITS if fights[i] else 0.0)
                + min(16.0, 8.0 * alone / self.BITS)
                + self._wrong_way(*groups[i], value, heard)
            )
        return out

    def _wrong_way(self, nets: set, ts: list, value: dict, heard: set) -> float:
        """A p transistor passes a high level and an n transistor a low one. Nobody relies on the other way round."""
        full = (1 << self.BITS) - 1

        def spread(at: dict, kinds: tuple) -> dict:
            again = True
            while again:
                again = False
                for p, g, a, b, _ in ts:
                    both = (at[a] | at[b]) & (value[g] ^ full if p else value[g]) if p in kinds else 0
                    for n in (a, b):
                        if n in nets and both & ~at[n]:
                            at[n], again = at[n] | both, True
            return at

        ends = {n for t in ts for n in t[2:4]}
        ups = spread({n: 0 if n in nets else value[n] for n in ends}, (True,))
        downs = spread({n: 0 if n in nets else value[n] ^ full for n in ends}, (False,))
        any_way = spread({n: 0 if n in nets else full for n in ends}, (True, False))
        worst = max(((any_way[n] & ~(ups[n] | downs[n])).bit_count() for n in nets & heard & ends), default=0)
        return 8.0 + 4.0 * worst / self.BITS if worst else 0.0


RIM, AGAINST, SPEAKS = 0.3, -7.0, 12.0  # beyond these there is no doubt about a wire, whatever may hide a part of it
EDGE, CORNER, BRANCH, TAP, HAIRPIN, MARGIN = 0.25, 2.0, 2.0, 0.5, 2.0, 0.3  # TAP: a branch of a supply wire
SEEN = -0.4  # the price of an edge, from which on it has to be asked why it is not used


class Patch:
    """One place where something is hidden: the ways to complete it, the best first."""

    def __init__(self, metal: Metal, region: set, todo: set, held: set, maybe: dict, tie, way, net=None, sense=None, supply=(), unknown=frozenset(),
                 soft=frozenset(), free=(), reach: float = MARGIN, most: int = 30000):  # fmt: skip
        """region: the hidden edges. todo: wires that end in nothing, contacts without a wire. held: where a wire may end.
        maybe: another way out, and what it costs: (point, k, +1) there is a contact (a via) between k - 1 and k after all,
        (point, k, -1) there is none. tie: what such a contact connects. way: point -> wires that are connected, without what
        is hidden here; net: the same through the silicon as well. sense: the circuit without the hidden wires. unknown, soft:
        see there. free: such of `maybe` that nobody has asked for; whoever takes one has to bring a wire to it. reach: all
        solutions are wanted that are not worse than the best by more than that."""
        self.metal, self.region, self.todo, self.held, self.maybe, self.tie = metal, region, todo, held, maybe, tie
        self.options, self.free = {}, [*free][:4]
        for option in maybe:
            if option not in free:
                self.options.setdefault(option[0], []).append(option)
        self.way, self.net, self.sense, self.unknown, self.soft, self.reach = way, net or way, sense, unknown, soft, reach
        self.supply = set(supply) | (set(sense.supply) if sense else set())
        self.solutions, self.tried, self.judged = [], 0, {}
        self.fee = {e: EDGE * metal.unsure[e] for e in region}
        self.seen = sorted((e for e in region if self.fee[e] < SEEN), key=lambda e: (self.fee[e], e))[
            :5
        ]  # a wire, says the photo, but not loudly
        self.debt = -sum(c for c in self.fee.values() if c < 0)
        self.touching = self.ends(metal, region, todo, held)
        self.rim = {self.net(q) for q in self.touching}
        self._search(most)
        self.solutions.sort(key=lambda s: s[0])

    @staticmethod
    def ends(metal: Metal, region: set, todo: set, held: set) -> set:
        """The points of a hidden place where there is something."""
        points = {q for e in region for q in ends_of(e)} | set(todo)
        return {q for q in points if q in held or q in metal.wide or any(e in metal.wires for e, _ in edges_at(q))}

    def _open(self, extra: frozenset, accepted: frozenset) -> list:
        out, closed = [], {q for q, _, _ in accepted}
        for q in {*self.todo, *closed, *(q for e in extra for q in ends_of(e))} - self.metal.wide:
            n = sum(e in self.metal.wires or e in extra for e, _ in edges_at(q))
            if n < 2 and (q not in closed and (n == 0 or q not in self.held) or n == 0 and q not in self.todo):
                out.append(q)
        return sorted(out)

    def _nets(self, extra: frozenset, accepted: frozenset = frozenset(), of=None) -> Nets:
        nets, of = Nets(), of or self.net
        for e in extra:
            a, b = ends_of(e)
            nets.join(of(a), of(b))
        for option in accepted:
            if option[2] > 0 and (of is self.net or option[1]):
                nets.join(*self.tie(option, of is self.net))
        return nets

    def parts(self, extra: frozenset, accepted: frozenset) -> tuple:
        """What is connected with what in the end; the names of it."""
        nets, parts = self._nets(extra, accepted), {}
        more = {n for option in accepted if option[2] > 0 for n in self.tie(option, True)}
        for n in {self.net(q) for e in extra for q in ends_of(e)} | self.rim | more:
            parts.setdefault(nets.find(n), set()).add(n)
        return frozenset(map(frozenset, parts.values())), nets

    def _circuit(self, extra: frozenset, accepted: frozenset) -> float:
        if self.sense is None:
            return 0.0
        key, nets = self.parts(extra, accepted)
        if key not in self.judged:
            self.judged[key] = self.sense.cost(set().union(*key), nets.find, self.unknown, self.soft) if key else 0.0
        return self.judged[key]

    def _shape(self, extra: frozenset) -> float:
        """How unusual the wires look: corners, branches, and wires that turn round and go back."""
        at = lambda q: [(p[0] - q[0], p[1] - q[1]) for e, p in edges_at(q) if e in self.metal.wires or e in extra]  # noqa: E731
        nets = self._nets(extra)
        supply = {nets.find(n) for n in self.supply}
        total, turns = 0.0, set()
        for q in {q for e in extra for q in ends_of(e)} - self.metal.wide:
            legs = at(q)
            if len(legs) > 2:
                total += TAP if nets.find(self.net(q)) in supply else BRANCH
            elif len(legs) == 2 and (legs[0][0] + legs[1][0] or legs[0][1] + legs[1][1]):
                total += CORNER
                for u, v in (legs, legs[::-1]):
                    p, n = (q[0] + v[0], q[1] + v[1]), 1
                    while n < 6 and sorted(at(p)) == sorted([v, (-v[0], -v[1])]):
                        p, n = (p[0] + v[0], p[1] + v[1]), n + 1
                    if sorted(at(p)) == sorted([u, (-v[0], -v[1])]):
                        turns.add(tuple(sorted((p, q))))
        return total + HAIRPIN * len(turns)

    def price(self, extra: frozenset, accepted: frozenset) -> float:
        return self.debt + sum(self.fee[e] for e in extra) + sum(self.maybe.get(q, 3.0) for q in accepted) + self._shape(extra)

    def total(self, extra: frozenset, accepted: frozenset) -> float:
        return self.price(extra, accepted) + self._circuit(extra, accepted)

    def ways(self) -> list[tuple]:
        """One solution, the cheapest, for everything that can be connected here: (total, extra, accepted)"""
        out = {}
        for solution in self.solutions:
            out.setdefault((self.parts(*solution[1:])[0], frozenset(o for o in solution[2] if o[2] < 0)), solution)
        return list(out.values())

    @property
    def margin(self) -> float:
        """How much better the best is than whatever connects something else."""
        ways = self.ways()
        return -1.0 if not ways else self.reach if len(ways) < 2 else min(self.reach, ways[1][0] - ways[0][0])

    def _joint(self, q: tuple, e: tuple, extra: frozenset) -> float:
        """What it costs that a wire arrives at a point along an edge: see _shape."""
        there = [(f, f in extra) for f, _ in edges_at(q) if f != e and (f in self.metal.wires or f in extra)]
        if not there or q in self.metal.wide:
            return 0.0
        if len(there) == 1:
            return CORNER if there[0][0][2] != e[2] else 0.0
        branch = BRANCH if q in self.touching and self.net(q) not in self.supply else TAP
        if any(new for _, new in there):  # that has been paid for
            return branch - CORNER if len(there) == 2 and there[0][0][2] != there[1][0][2] else branch * (len(there) == 2)
        return branch

    def _search(self, most: int) -> None:
        queue, seen, best = [], {}, 1e9
        subsets = lambda things: itertools.chain.from_iterable(
            itertools.combinations(things, n) for n in range(len(things) + 1)
        )  # noqa: E731
        for shown in subsets(self.seen):
            cost, extra, ways = sum(-self.fee[e] for e in self.seen if e not in shown), frozenset(), Nets()
            for e in shown:
                a, b = ends_of(e)
                if not ways.join(self.way(a), self.way(b)) and self.net(a) not in self.supply:
                    break
                cost, extra = cost + self._joint(a, e, extra) + self._joint(b, e, extra), extra | {e}
            else:
                for taken in subsets(self.free):
                    self._push(queue, seen, cost + sum(self.maybe[o] for o in taken), extra, frozenset(taken))
        plain, unavoidable = 1e9, 1e9  # the cheapest wires; what the circuit costs at least, because of what is wrong elsewhere
        while queue and self.tried < most:
            guess, _, cost, state = heapq.heappop(queue)
            if (
                (len(self.judged) > 20 or not unavoidable)
                and guess + unavoidable > best + self.reach
                or guess > min(best + self.reach, plain + 14)
            ):
                break
            if len(self.judged) > 60 or len(self.solutions) > 300:
                break
            if cost > seen[state]:
                continue
            extra, accepted = state
            todo = self._open(extra, accepted)
            if not todo:
                circuit, price = self._circuit(extra, accepted), self.price(extra, accepted)
                best, plain, unavoidable = min(best, price + circuit), min(plain, price), min(unavoidable, circuit)
                self.solutions.append((price + circuit, extra, accepted))
                continue
            self.tried += 1
            ways = self._nets(extra, accepted, self.way)
            choices = []
            for q in todo:
                near = [(e, p) for e, p in edges_at(q) if e in self.region and e not in extra and e not in self.seen]
                if self.net(q) not in self.supply:  # only supply wires go round in circles
                    near = [(e, p) for e, p in near if ways.find(self.way(q)) != ways.find(self.way(p))]
                choices.append((len(near) + len(self.options.get(q, ())), q, near))
            _, q, near = min(choices)
            for e, p in near:
                more = extra | {e}
                self._push(
                    queue,
                    seen,
                    cost + max(self.fee[e], 0) + self._joint(q, e, extra) + self._joint(p, e, extra),
                    more,
                    accepted,
                )
            for option in self.options.get(q, ()):
                self._push(queue, seen, cost + self.maybe[option], extra, accepted | {option})

    def _push(self, queue: list, seen: dict, cost: float, extra: frozenset, accepted: frozenset) -> None:
        state = (extra, accepted)
        if cost < seen.get(state, 1e9) - 1e-9:
            seen[state] = cost
            left = len(self._open(extra, accepted))
            heapq.heappush(queue, (cost + 0.5 * EDGE * left, len(seen), cost, state))

    def link(self) -> None:
        """Adds hidden wires between points that look complete without them: only the circuit can tell that they are missing."""
        done = set()
        for _ in range(3):
            plain = sorted(self.solutions, key=lambda s: s[0] - self._circuit(*s[1:]))
            todo = [s for s in (*self.solutions[:1], *plain[:2]) if s[1:] not in done]
            if not todo:
                break
            for solution in todo:
                done.add(solution[1:])
                self._link(*solution)
            self.solutions.sort(key=lambda s: s[0])

    def _link(self, best: float, extra: frozenset, accepted: frozenset) -> None:
        key, nets = self.parts(extra, accepted)
        broken = {nets.find(next(iter(part))) for part in key if self.sense.broken(part)}
        if not broken:
            return
        ways = self._nets(extra, accepted, self.way)
        name = lambda q: ways.find(self.way(q))  # noqa: E731
        found = []
        for a in sorted(self.touching):
            queue, done = [(0.0, a, None, ())], set()
            while queue:
                cost, q, last, path = heapq.heappop(queue)
                if (q, last) in done:
                    continue
                done.add((q, last))
                if path and (q in self.touching or any(q in ends_of(e) for e in extra)):
                    if name(q) != name(a) and a < q and {nets.find(self.net(a)), nets.find(self.net(q))} & broken:
                        found.append((cost, frozenset(path)))
                    continue
                for e, p in edges_at(q):
                    if e in self.region and e not in extra and e not in path:
                        c = cost + max(self.fee[e], 0) + (CORNER if last is not None and last != e[2] else 0)
                        c += self._joint(a, e, extra) if not path else 0.0
                        if p in self.touching:
                            c += self._joint(p, e, extra)
                        if c < best:
                            heapq.heappush(queue, (c, p, e[2], (*path, e)))
        found.sort(key=lambda f: (f[0], sorted(f[1])))
        for _, path in found[:24]:
            self.solutions.append((self.total(extra | path, accepted), extra | path, accepted))


# ---- the layout ------------------------------------------------------------------------------------------------------------


class Layout:
    def __init__(self, pictures: Pictures):
        self.p, self.poly = pictures, Poly(pictures.m["poly"])
        self.corners = [tuple(int(round(c - (PAD - 1) / 2)) for c in at) for at in pictures.pad_at.values()]
        self.metals = []
        for k in reversed(pictures.layers):  # from below
            if k.startswith("metal"):
                self.metals.append(Metal(pictures.m[k], self.metals[-1] if self.metals else None))
        self.ny, self.nx = self.poly.shape
        self.silicon = Silicon(Diffusion(pictures.m["diffusion"]), self.poly)
        self._points()
        self._complete()

    def _points(self) -> None:
        """Contacts and vias. Each shows twice: as a hole or a dot in the layer below, as a dimple in the metal above. All of
        them at one point are decided together. The score is positive where there is one."""
        p, n = self.poly, len(self.metals)
        hole = p.at() - (p.at(0.375, 0) + p.at(-0.375, 0) + p.at(0, 0.375) + p.at(0, -0.375)) / 4
        # where it is bright on both sides as well there is a long gate or a flake, and nobody can see a hole
        unknown = p.blurred() | (np.minimum(p.at(0.375, 0), p.at(-0.375, 0)) > 0.5)
        off = np.minimum(hole, 0) / 0.09, np.maximum(hole + 0.55, 0) / 0.07
        cost = {(-1, 0, there): np.where(unknown, 0, np.minimum(off[there] ** 2, 14)) for there in (0, 1)}
        y, x = np.mgrid[: self.ny, : self.nx]
        inside = (x > 6) & (x < self.nx - 7) & (y > 6) & (y < self.ny - 7)
        for u, v in self.corners:
            inside &= (x < u) | (x >= u + PAD) | (y < v) | (y >= v + PAD)
        for k, m in enumerate(self.metals):
            looks = m.looks()
            for case, c in enumerate(np.moveaxis(looks - looks.min(axis=2, keepdims=True), 2, 0)):
                cost[k, case & 1, case >> 1] = np.minimum(0.4 * c, 14)
        best = {}
        for there in itertools.product((0, 1), repeat=n):  # a contact, a via to metal 2, a via to metal 3 ...
            if n > 1 and there[0] and there[1]:
                continue  # nobody puts a via on a contact
            total = cost[-1, 0, there[0]] + sum(cost[k, there[k], there[k + 1] if k + 1 < n else 0] for k in range(n))
            for k, one in enumerate(there):
                best[k, one] = np.minimum(best.get((k, one), 1e9), total)
        scores = [np.where(inside, np.clip((best[k, 0] - best[k, 1]) / 4 - 0.5, -9, 8), -9) for k in range(n)]
        self.contacts, self.vias = scores[0], scores[1:]

    # ---- transistors and what they are connected with

    def _devices(self) -> None:
        """Transistors as (kind, gate, end, other end, weak). Nodes: (0, x, y) for metal, ("d", row, column), ("g", row, column)."""
        si, self.transistors, self.lines, self.under = self.silicon, [], [], {}
        gate_at = {}
        for i, s in enumerate(si.strips):
            region, x, gates = {}, 0, []
            while x < self.nx:
                e = x
                while e < self.nx and s.state[e] == s.state[x]:
                    e += 1
                if s.state[x] == 1:
                    region |= dict.fromkeys(range(x, e), ("d", i, x))
                elif s.state[x] == 2:
                    gate_at[i, (x + e - 1) // 2] = ("g", i, (x + e - 1) // 2)
                    gates.append((x, e - 1))
                x = e
            for a, b in gates:
                self.transistors.append((s.kind, ("g", i, (a + b) // 2), region[a - 1], region[b + 1], b > a))
            self.under |= {(x, y): r for x, r in region.items() for y in range(s.first, s.last + 1)}
        poly = self.poly
        blind = ndimage.maximum_filter(poly.hidden | poly.scratched, 7)  # the rim of a speck is dark as well
        for a, b in si.pairs:
            i, j = si.strips.index(a), si.strips.index(b)
            for g in range(self.nx):
                upper, lower = gate_at.get((i, g)), gate_at.get((j, g))
                rows = range(a.last, b.first)
                if upper and lower:
                    # one line, or two that end near each other: then each has its contact, and there is nothing between these
                    cut, taps = b.first, sorted(y for y in rows if y > a.last and self.contacts[y, g] > 0)
                    for y, z in zip(taps, taps[1:]):
                        part = slice(y * FINE + 4, z * FINE - 3), slice(g * FINE - 1, g * FINE + 2)
                        seen = poly.v[part][~blind[part]]
                        if len(seen) > 9 and np.median(seen) < 0.3:
                            cut = y
                    if cut == b.first:
                        self.lines.append((upper, lower))
                    self.under |= {(g, y): upper if y <= cut else lower for y in rows if y > a.last}
                elif upper or lower:
                    self.under |= {(g, y): upper or lower for y in rows if y > a.last}

    def _join_all(self, contacts: set, vias: list[set], silicon: bool = True) -> Nets:
        """What is connected without the hidden places."""
        nets = Nets()
        for k, m in enumerate(self.metals):
            for e in m.wires:
                a, b = ends_of(e)
                nets.join((k, *a), (k, *b))
            for x, y in m.wide:
                for q in ((x + 1, y), (x, y + 1)):
                    if q in m.wide:
                        nets.join((k, x, y), (k, *q))
        for k, at in enumerate(vias):
            for x, y in at:
                nets.join((k, x, y), (k + 1, x, y))
        for x, y in self.p.pad_at.values():  # a pad goes through all upper metals
            for k in range(1, len(self.metals) - 1):
                nets.join((k, int(round(x)), int(round(y))), (k + 1, int(round(x)), int(round(y))))
        for q in contacts if silicon else ():
            if q in self.under:
                nets.join(self.under[q], (0, *q))
        for a, b in self.lines if silicon else ():
            nets.join(a, b)
        return nets

    # ---- the hidden places

    def _fill_wide(self) -> None:
        """The pads are where the table says. And dust on a pad or on a supply wire: it goes on below."""
        for m, (x, y) in itertools.product(self.metals[1:], self.corners):
            rim = set(itertools.product(range(x - 1, x + PAD + 1), range(y - 1, y + PAD + 1)))
            pad = set(itertools.product(range(x, x + PAD), range(y, y + PAD)))
            beyond = {(q[0] + dx, q[1] + dy) for q in m.wide - rim for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))}
            m.wide = m.wide - rim | (m.wide & rim & beyond) | pad
            m.wires -= {e for q in pad for e, p in edges_at(q) if p in pad}
        # a pad of a signal is not a supply wire: dust between it and a supply wire is not metal
        signal = [
            set(itertools.product(range(x - 1, x + PAD + 1), range(y - 1, y + PAD + 1)))
            for (x, y), name in zip(self.corners, self.p.pad_at)
            if self.p.kind.get(name) != "supply"
        ]
        apart = lambda a, b: any((a in s) != (b in s) for s in signal)  # noqa: E731
        for m in self.metals:
            hidden = {(x, y) for y, x in np.argwhere(m.covered() | m.blurred()).tolist()} - m.wide
            for _ in range(2):
                more = set()
                for x, y in hidden:
                    for dx, dy in ((1, 0), (0, 1)):
                        a = next((i for i in range(1, 9) if (x + i * dx, y + i * dy) not in hidden), None)
                        b = next((i for i in range(1, 9) if (x - i * dx, y - i * dy) not in hidden), None)
                        if a and b and (x + a * dx, y + a * dy) in m.wide and (x - b * dx, y - b * dy) in m.wide:
                            if not apart((x + a * dx, y + a * dy), (x - b * dx, y - b * dy)):
                                more.add((x, y))
                for x, y in more:  # what seemed to be a wire may be the rim
                    for e, _ in edges_at((x, y)):
                        if e in m.wires:
                            m.wires.discard(e)
                            m.unsure[e] = 1.0
                m.wide |= more
                hidden -= more

    def _pads(self, nets: Nets) -> dict:
        top, out = len(self.metals) - 1, {}
        for name, (x, y) in self.p.pad_at.items():
            out.setdefault(nets.find((top, int(round(x)), int(round(y)))), []).append((name, self.p.kind[name]))
        return out

    def _regions(self, k: int) -> list[set]:
        """Hidden edges that touch each other."""
        m, at = self.metals[k], {}
        inside = lambda q: EDGE_OF_DIE < q[0] < self.nx - EDGE_OF_DIE and EDGE_OF_DIE < q[1] < self.ny - EDGE_OF_DIE  # noqa: E731
        for e in m.unsure:
            a, b = ends_of(e)
            if inside(a) and inside(b) and not (a in m.wide and b in m.wide):
                at.setdefault(a, []).append(e)
                at.setdefault(b, []).append(e)
        out, done = [], set()
        for start in sorted(at):
            if start in done:
                continue
            queue, region = [start], set()
            done.add(start)
            while queue:
                for e in at.get(queue.pop(), ()):
                    region.add(e)
                    for q in ends_of(e):
                        if q not in done and q in at:
                            done.add(q)
                            queue.append(q)
            out.append(region)
        return out

    def _sense(self, nets: Nets) -> Sense:
        return Sense(
            [(kind, *map(nets.find, ends), weak) for kind, *ends, weak in self.transistors], self._pads(nets), self.charge
        )

    def _keeps_charge(self, nets: Nets) -> bool:
        """Is there a kind of gate that leaves its output alone half of the time, wherever it is used? Then it is meant to be so."""
        sense, kinds = self._sense(nets), {}
        for n in sorted(sense.gates.keys() - sense.pads.keys(), key=str):
            members, ts = sense._group(n, lambda q: q, lambda q: (q,))
            ts = [sense.ts[k] for k in ts]
            if {sense.supply.get(q) for t in ts for q in t[2:4]} < {"VDD", "GND"}:
                continue
            gates = [t[1] for t in ts]
            look = lambda q: sense.supply.get(q) or (len(sense.ends[q]), len(sense.gates.get(q, ())) > 0)  # noqa: E731
            form = tuple(
                sorted(str((kind, weak, gates.count(g), sorted((str(look(a)), str(look(b)))))) for kind, g, a, b, weak in ts)
            )
            sense.cost({n}, lambda q: q)
            if n in sense.idle:
                kinds.setdefault((form, str(look(n))), {})[min(map(str, members))] = sense.idle[n] > 0
        return any(len(alone) > 3 and sum(alone.values()) > 0.7 * len(alone) for alone in kinds.values())

    def _supply(self, nets: Nets) -> set:
        return {n for n, ps in self._pads(nets).items() if any(kind == "supply" for _, kind in ps)}

    def _tables(self, k: int) -> tuple[set, set]:
        """Where a wire of a layer may end: at what is below it and at what is above it, as the other layers see it now."""
        out = []
        for t in (k, k + 1):
            at = set(self.at[t]) if t < len(self.at) else set()
            at |= {q for q, s in self.doubts if s == t and self.given.get((q, s), True)}
            for key, (_, accepted) in self.answers.items():
                for q, s, sign in accepted if key[0] != k else ():
                    if s == t:
                        (at.add if sign > 0 else at.discard)(q)
            out.append(at)
        return tuple(out)

    def _open(self, k: int, supply: set, nets: Nets) -> set:
        """Where a wire of a layer ends in nothing (but a supply wire may end anywhere) or a contact has no wire."""
        m, degree, (below, above) = self.metals[k], self.metals[k].degree(), self._tables(k)
        doubtful = {q for q, t in self.doubts if t in (k, k + 1) and (q, t) not in self.given}
        lone = {q for q in (below ^ above) - doubtful if not degree.get(q) and q not in m.wide}
        ends = {q for q, n in degree.items() if n == 1 and q not in below and q not in above and q not in m.wide}
        return lone | {q for q in ends if nets.find((k, *q)) not in supply and not (k == 0 and q[1] in m.rails)}

    def _tie(self, option: tuple) -> tuple:
        """What a contact (0) or a via (1: between the first and the second metal) at a point connects."""
        q, k, _ = option
        return (self.under[q] if k == 0 else (k - 1, *q)), (k, *q)

    def _something(self, k: int, q: tuple) -> bool:
        """Is there metal at a point, or could there be some?"""
        m = self.metals[k]
        return q in m.wide or any(e in m.wires or e in m.unsure for e, _ in edges_at(q))

    def _places(self, nets: Nets) -> dict:
        """Where wires end in nothing or a contact has no wire. (layer, hidden edges, None) or (layer, nothing, the point) ->
        open ends, and what else could be the matter: a contact that nobody has seen, or one that is none; and its price."""
        out, supply = {}, self._supply(nets)
        for k in range(len(self.metals)):
            left, tables = self._open(k, supply, nets), self._tables(k)
            maybe = {q: {} for q in left}
            for q in left:
                for t in range(k, min(k + 2, len(self.metals))):  # below, above
                    score = float(self.scores[t][q[1], q[0]])
                    if q in tables[t - k]:
                        maybe[q][q, t, -1] = 1.5 + score
                    elif q in self.under if t == 0 else self._something(2 * t - 1 - k, q):
                        maybe[q][q, t, 1] = 1.5 - score
            for region in self.regions[k]:
                mine = left & {q for e in region for q in ends_of(e)}
                left -= mine
                free = {}
                for key, score in self.free.get((k, region), {}).items():
                    none, one = self._prices(key, score, k)
                    free[*key, 1] = one - none
                if mine or free or any(EDGE * self.metals[k].unsure[e] < SEEN for e in region):
                    out[k, region, None] = mine, {o: c for q in mine for o, c in maybe[q].items() if c < 9} | free
            for q in left:
                out[k, frozenset(), q] = {q}, maybe[q]
        return out

    def _suspect(self, nets: Nets) -> None:
        """Where a wire ends in nothing and nothing seems to be hidden, there may be a speck too small or too faint to notice."""
        for k, m in enumerate(self.metals):
            value = [m.along(axis)[0] for axis in (0, 1)]
            for q in self._open(k, self._supply(nets), nets):
                r = 0 if any(e in m.unsure for e, _ in edges_at(q)) else 2
                for x, y, axis in itertools.product(
                    range(q[0] - r - 1, q[0] + r + 1), range(q[1] - r - 1, q[1] + r + 1), (0, 1)
                ):
                    if (x, y, axis) not in m.wires and (axis == 0 and y >= q[1] - r or axis == 1 and x >= q[0] - r):
                        v = value[axis][y, x]
                        m.unsure.setdefault((x, y, axis), 8.0 if v < -0.08 or v > 0.3 else 16.0)

    def _complete(self) -> None:
        """At first the places where one answer is much better than all others, whatever may be hidden elsewhere. Every answer
        makes others clear. Then all of them once more, now that everything else is known, until nothing changes."""
        self._fill_wide()
        self._devices()
        self.scores, self.at, self.doubts = [self.contacts, *self.vias], [], {}
        for t, score in enumerate(self.scores):
            for y, x in np.argwhere(np.abs(score) < 1).tolist():
                if not (EDGE_OF_DIE < x < self.nx - EDGE_OF_DIE and EDGE_OF_DIE < y < self.ny - EDGE_OF_DIE):
                    continue
                if (x, y) in self.under if t == 0 else self._something(t - 1, (x, y)) and self._something(t, (x, y)):
                    self.doubts[(x, y), t] = float(score[y, x])
            sure = {(x, y) for y, x in np.argwhere(score > 0).tolist()} - {q for q, s in self.doubts if s == t}
            self.at.append(sure & self.under.keys() if t == 0 else sure)
        self.answers, self.given, self.patches, self.linked, self.turns, self.charge = {}, {}, {}, {}, 0, False
        self.base = [self._join_all(self.at[0], self.at[1:], silicon) for silicon in (True, False)]
        self._suspect(self.base[0])
        self.regions = [[frozenset(r) for r in self._regions(k)] for k in range(len(self.metals))]
        self.free = {}  # a doubtful contact at a point where a wire would have to be hidden: that is one question, not two
        for q, t in list(self.doubts):
            for k in range(max(t - 1, 0), t + 1):
                region = next((r for r in self.regions[k] if any(e in r for e, _ in edges_at(q))), None)
                if region and q not in self.metals[k].wide and not any(e in self.metals[k].wires for e, _ in edges_at(q)):
                    self.free.setdefault((k, region), {})[q, t] = self.doubts.pop((q, t))
                    break
        self.charge = self._keeps_charge(self.base[0])
        self._solve()
        self.charge = self._keeps_charge(self._with()[0])
        for _ in range(LINKS):
            self._agree()
            if not self._link() and not self._both():
                break
        if self._ends():
            self._agree()
        for (k, *_), (extra, accepted) in self.answers.items():
            self.metals[k].wires |= extra
            for q, t, sign in accepted:
                (self.at[t].add if sign > 0 else self.at[t].discard)(q)
        for (q, t), there in self.given.items():
            if there:
                self.at[t].add(q)

    # -- one after the other, the clearest first

    def _with(self, but=()) -> list[Nets]:
        """What is connected, with all answers but some: through the silicon as well, and by wires only."""
        out = []
        for base in self.base:
            out.append(Nets())
            out[-1].up = dict(base.up)
        for key, answer in self.answers.items():
            if key not in but:
                self._join(out, key[0], *answer)
        for (q, t), there in self.given.items():
            if there and (q, t) not in but:
                self._join(out, t, (), [(q, t, 1)])
        return out

    def _join(self, both: list[Nets], k: int, extra, accepted) -> set:
        """Returns the names of the nets that have become one."""
        ties = [((k, *a), (k, *b), True) for a, b in map(ends_of, extra)] + [
            (*self._tie(o), o[1] > 0) for o in accepted if o[2] > 0
        ]
        names = {both[0].find(q) for a, b, _ in ties for q in (a, b)}
        for a, b, metal in ties:
            both[0].join(a, b)
            if metal:
                both[1].join(a, b)
        return names | {both[0].find(n) for n in names}

    def _patch(
        self,
        key: tuple,
        todo: set,
        maybe: dict,
        both: list[Nets],
        sense: Sense | None,
        reach: float = MARGIN,
        unknown=frozenset(),
        soft=frozenset(),
    ) -> Patch:
        k, region, _ = key
        (nets, ways), (below, above) = both, self._tables(k)
        tie = lambda option, silicon: tuple(map((nets if silicon else ways).find, self._tie(option)))  # noqa: E731
        name, way = (lambda q: nets.find((k, *q))), (lambda q: ways.find((k, *q)))
        free = [(*o, 1) for o in self.free.get((k, region), ())]
        return Patch(
            self.metals[k],
            region,
            todo,
            below | above,
            maybe,
            tie,
            way,
            name,
            sense,
            self._supply(nets),
            unknown,
            soft,
            free,
            reach,
        )

    def _touching(self, key: tuple, todo: set, nets: Nets) -> set:
        """The nets that end in a hidden place, or at a doubtful contact."""
        if key in self.doubts:
            return set(map(nets.find, self._tie((*key, 1))))
        below, above = self._tables(key[0])
        return {nets.find((key[0], *q)) for q in Patch.ends(self.metals[key[0]], key[1], todo, below | above)}

    def _prices(self, key: tuple, score: float, but: int = -1) -> tuple[float, float]:
        """What it costs that there is no contact, or no via, at a doubtful point, and that there is one. but: not to be asked
        whether this layer has a wire there."""
        q, t = key
        none, one = 2 * max(score, 0), 2 * max(-score, 0)
        for k in {max(t - 1, 0), t} - {but}:
            m, held = self.metals[k], any(q in p for s, p in enumerate(self._tables(k), k) if s != t)
            n, hidden = (sum(e in edges for e, _ in edges_at(q)) for edges in (m.wires, m.unsure))
            if q not in m.wide and not held:
                none += 5 * (n == 1 and not hidden and not (k == 0 and q[1] in m.rails))
                one += 8 * (n == 0)
        return none, one

    def _doubt(self, key: tuple, both: list[Nets], sense: Sense, unknown=frozenset(), soft=frozenset()) -> tuple[float, bool]:
        """Is there a contact, or a via, where the pictures leave it open? (how sure, answer)"""
        none, one = self._prices(key, self.doubts[key])
        a, b = map(both[0].find, self._tie((*key, 1)))
        if a != b and one < 8:
            joined = Nets()
            joined.join(a, b)
            none += sense.cost({a, b}, lambda n: n, unknown, soft)
            one += sense.cost({a, b}, joined.find, unknown, soft)
        return abs(none - one), one < none

    def _solve(self) -> None:
        both = [Nets(), Nets()]
        for nets, base in zip(both, self.base):
            nets.up = dict(base.up)
        places = self._places(both[0])
        left = dict.fromkeys([*places, *self.doubts])
        supply = self._supply(both[0])
        quiet = {both[0].find((k, *q)) for k, regions in enumerate(self.regions) for r in regions if (k, r, None) not in places
                 for q in Patch.ends(self.metals[k], r, set(), set().union(*self._tables(k)))}  # fmt: skip
        while left:
            nets = both[0]
            sense, rims = self._sense(nets), {key: self._touching(key, places.get(key, ((),))[0], nets) for key in left}
            soft = {nets.find(n) for n in quiet}
            for key in left:
                if left[key] is None:
                    unknown = set().union(*(rims[other] for other in left if other != key)) - supply
                    sense.looked = set()
                    if key in self.doubts:
                        found = *self._doubt(key, both, sense, unknown, soft), None
                    else:
                        patch = self._patch(key, *places[key], both, sense, REACH, unknown, soft)
                        found = patch.margin, patch.solutions[0][1:] if patch.solutions else (frozenset(), frozenset()), patch
                    left[key] = *found, sense.looked | rims[key]
            key = max(left, key=lambda q: left[q][0])
            _, answer, patch, _ = left.pop(key)
            if key in self.doubts:
                self.given[key] = answer
                names = self._join(both, key[1], (), [(*key, 1)]) if answer else set()
            else:
                self.answers[key], self.patches[key] = answer, patch
                names = self._join(both, key[0], *answer)
            names = (names | rims[key]) - supply
            supply = self._supply(nets)
            for other, found in left.items():
                if found[3] & names:
                    left[other] = None

    # -- all once more

    def _agree(self) -> None:
        """Every place again, with what the others have become, until nothing changes."""
        for _ in range(TURNS):
            self.turns += 1
            before, places = (dict(self.answers), dict(self.given)), self._places(self._with()[0])
            for key in list(self.answers):
                if key not in places and key not in self.linked:
                    del self.answers[key]  # it was the end of a supply wire
            for key in self.doubts:
                both = self._with({key})
                sure, there = self._doubt(key, both, self._sense(both[0]))
                if sure > 0.5:
                    self.given[key] = there
            for key in dict.fromkeys((*places, *self.linked)):
                both = self._with({key})
                patch = self.patches[key] = self._patch(key, *places.get(key, (set(), {})), both, self._sense(both[0]))
                if (
                    key in self.linked
                    or patch.solutions
                    and patch.solutions[0][0] > min(patch.price(*s[1:]) for s in patch.solutions) + 3
                ):
                    patch.link()
                if patch.solutions and (key in places or patch.solutions[0][1]):
                    self.answers[key] = patch.solutions[0][1:]
                elif key not in places:
                    self.answers.pop(key, None)  # it is not needed any more
            if (self.answers, self.given) == before:
                break

    def _link(self) -> bool:
        """The hidden wire without which most goes wrong."""
        nets = self._with()[0]
        sense, places = self._sense(nets), self._places(nets)
        broken = {n for n in sense.nets if sense.broken((n,))}
        best = (1.0, None, None)
        for k, regions in enumerate(self.regions) if broken else ():
            m, degree, (below, above) = self.metals[k], self.metals[k].degree(), self._tables(k)
            for region in regions:
                key = k, region, None
                points = {q for e in region for q in ends_of(e)}
                touching = {nets.find((k, *q)) for q in points if q in below or q in above or q in m.wide or degree.get(q)}
                if len(touching) < 2 or not touching & broken or self.linked.get(key, 0) > 1:
                    continue
                both = self._with({key})
                patch = self._patch(key, *places.get(key, (set(), {})), both, self._sense(both[0]))
                patch.link()
                if patch.solutions:
                    now = patch.total(*self.answers.get(key, (frozenset(), frozenset())))
                    best = max(best, (now - patch.solutions[0][0], key, patch.solutions[0][1:]), key=lambda b: b[0])
        _, key, answer = best
        if key is None:
            return False
        self.answers[key], self.linked[key] = answer, self.linked.get(key, 0) + 1
        return True

    def _both(self) -> bool:
        """Two or three places that wait for each other, each wrong as long as the others are: the best answers for all of them."""
        nets = self._with()[0]
        places, sense, keys = self._places(nets), self._sense(nets), [*self.answers, *self.given]
        rims = {key: self._touching(key, places.get(key, ((),))[0], nets) - sense.supply.keys() for key in keys}
        near, trouble = {}, {}
        for key in keys:
            sense.looked = set()
            trouble[key] = sense.cost(rims[key], lambda n: n)
            near[key] = sense.looked
        helps = lambda a, b: bool(near[a] & rims[b] or near[b] & rims[a]) and len(rims[a] | rims[b]) > 1  # noqa: E731
        apart, ways, best = self._with(keys), {}, (1.0, None, None)
        for size, options in ((2, 20), (3, 8)):
            bad = sorted(
                (k for k in range(len(keys)) if trouble[keys[k]] > (1 if size > 2 else -1)), key=lambda k: -trouble[keys[k]]
            )
            groups = []
            for group in itertools.combinations(bad if size == 2 else bad[:10], size):
                some = [keys[k] for k in group]
                if max(trouble[key] for key in some) > 1 and all(any(helps(a, b) for b in some if b != a) for a in some):
                    groups.append(some)
            groups.sort(key=lambda some: (-min(trouble[key] for key in some), -sum(trouble[key] for key in some)))
            for some in groups:  # the worst first, and if they help each other much, that is enough for now
                for key in some:
                    if key not in ways:
                        ways[key] = self._ways(key, places, apart)
                gain, answers = self._together(some, ways, best[0], options)
                if gain > best[0]:
                    best = gain, some, answers
                if gain > 5:
                    break
            if best[1] is not None:
                break
        else:
            return False
        for key, (extra, accepted) in zip(*best[1:]):
            if key in self.doubts:
                self.given[key] = bool(accepted)
            else:
                self.answers[key] = extra, accepted
        return True

    def _ends(self) -> bool:
        """A doubtful via or contact at the end of a hidden wire: with the via, the wire was not needed, and without the wire,
        the via was. Each alone cannot change, though both together may give a circuit as good, and pictures that fit better."""
        pairs = []
        for q, t in self.given:
            for key in self.answers:
                k, region = key[0], key[1]
                if k in (t - 1, t) and any(q in ends_of(e) for e in region):
                    pairs.append(((q, t), key))
        if not pairs:
            return False
        nets = self._with()[0]
        places, changed = self._places(nets), False
        for some in map(list, pairs):
            if not all(key in self.given or key in self.answers for key in some):
                continue
            apart = self._with(set(some))
            doubt, key = some
            ways = {doubt: self._ways(doubt, places, apart)}
            keep = self.given[doubt]
            self.given[doubt] = not keep  # the other answer: the ends that the doubtful point closed are open now
            here = self._places(apart[0])
            if key in here:
                ways[key] = self._ways(key, here, apart)
            self.given[doubt] = keep
            if key not in ways:
                continue
            gain, answers = self._together(some, ways, 0.5, 20)
            if answers and gain > 0.5:
                for key, (extra, accepted) in zip(some, answers):
                    if key in self.doubts:
                        self.given[key] = bool(accepted)
                    else:
                        self.answers[key] = extra, accepted
                changed = True
        return changed

    def _ways(self, key: tuple, places: dict, apart: list[Nets]) -> tuple:
        """All answers for a place that come into question, with their prices; the answer it has now; and the points around it."""
        if key in self.doubts:
            none, one = self._prices(key, self.doubts[key])
            found = [(none, frozenset(), frozenset()), (one, frozenset(), frozenset([(*key, 1)]))]
            return found, found[self.given[key]], self._tie((*key, 1))
        patch = self._patch(key, *places.get(key, (set(), {})), apart, None, 9.0)
        now = self.answers[key]
        return patch.ways()[:20], (patch.price(*now), *now), [(key[0], *q) for q in patch.touching]

    def _together(self, keys: list, ways: dict, least: float, options: int) -> tuple:
        """How much better can these places get together, and how? Whatever helps less than `least` is not of interest."""
        nets = self._with(set(keys))[0]
        net, sense, known = nets.find, self._sense(nets), {}
        rim = {net(q) for key in keys for q in ways[key][2]}

        def judge(answers) -> float:
            joined, asked = Nets(), set(rim)
            for key, (_, extra, accepted) in zip(keys, answers):
                for a, b in map(ends_of, extra):
                    joined.join(net((key[0], *a)), net((key[0], *b)))
                for a, b in (map(net, self._tie(o)) for o in accepted if o[2] > 0):
                    asked |= {a, b}
                    joined.join(a, b)
            parts = {}
            for n in asked | joined.up.keys():
                parts.setdefault(joined.find(n), set()).add(n)
            form = frozenset(map(frozenset, parts.values()))
            if form not in known:
                known[form] = sense.cost(asked, joined.find)
            return known[form]

        now = [ways[key][1] for key in keys]
        before = sum(a[0] for a in now) + judge(now)
        best, answers = before - least, None
        # all of them have to change: each of them alone has been asked before
        others = [[a for a in ways[key][0][:options] if a[1:] != b[1:]] for key, b in zip(keys, now)]
        for answer in sorted(itertools.product(*others), key=lambda two: sum(a[0] for a in two))[:100]:
            price = sum(a[0] for a in answer)
            if price >= best:
                break
            total = price + judge(answer)
            if total < best:
                best, answers = total, answer
        return (before - best, [a[1:] for a in answers]) if answers else (0.0, None)

    def circuit(self) -> list[tuple]:
        """The transistors with names of nets; the nets at the pads have the names of the pads."""
        nets = self._join_all(self.at[0], self.at[1:])
        names = {n: ps[0][0] for n, ps in self._pads(nets).items()}
        name = lambda q: names.get(nets.find(q)) or str(nets.find(q))  # noqa: E731
        return [(kind, name(g), name(a), name(b), weak) for kind, g, a, b, weak in self.transistors]


# ---- transistors -----------------------------------------------------------------------------------------------------------


TURNS, LINKS, REACH = 4, 12, 3.0
EDGE_OF_DIE = 10  # nothing is nearer to the edge of the die than the pads


@dataclass
class Strip:
    """A row of transistors: diffusion from left to right, cut by gates."""

    kind: str
    first: int  # rows of the grid
    last: int
    state: np.ndarray  # per column: 0 nothing, 1 diffusion, 2 gate


class Silicon:
    """A quick look finds the rows with many transistors. All cells of a chip are equally high, so it is known then how high the
    diffusions are and how far apart; the second look also finds rows with a single cell."""

    def __init__(self, diffusion: Seen, poly: Seen):
        self.d, self.p = diffusion, poly
        self.near = lambda s: (s.at(0.375, 0) + s.at(-0.375, 0)) / 2
        rows, pairs = self._rows(), []
        looks = {kind: self._cost(kind) for kind in "pn"}
        middle, seen = self.p.along(1)
        for (one, a, b), (other, c, d) in zip(rows, rows[1:]):
            if one != other and c - b <= 9:
                (_, u), (_, v) = (
                    self._along(looks[k][:, y : z + 1].sum(axis=1, keepdims=True)) for k, y, z in ((one, a, b), (other, c, d))
                )
                both = np.flatnonzero((u[0] == 2) & (v[0] == 2))  # poly goes from one to the other
                line = np.where(seen > 0, middle, np.nan)[b:c, both]
                if len(both) and np.isfinite(line).any() and np.nanmedian(line) > 0.45:
                    pairs.append(({one: b - a + 1, other: d - c + 1}, c - b, len(both)))
        most = lambda values: max(set(values), key=lambda v: sum(n for w, (*_, n) in zip(values, pairs) if w == v))  # noqa: E731
        high, apart = {k: most([h[k] for h, *_ in pairs]) for k in "pn"}, most([gap for _, gap, _ in pairs])
        found = []
        for one, other in ("pn", "np"):
            gains = []
            for k in (one, other):
                window = np.lib.stride_tricks.sliding_window_view(looks[k], high[k], axis=1).sum(axis=-1)
                gains.append((window[0].sum(axis=1), *self._along(window)))
            (none, best, up), (nothing, good, low) = gains
            shift = high[one] - 1 + apart
            for y in range(len(up) - shift):
                if y + shift < len(low):
                    gain = none[y] - best[y], nothing[y + shift] - good[y + shift]
                    if min(gain) > 60 and ((up[y] == 2) & (low[y + shift] == 2)).any():
                        strips = (
                            Strip(one, y, y + high[one] - 1, up[y]),
                            Strip(other, y + shift, y + shift + high[other] - 1, low[y + shift]),
                        )
                        found.append((sum(gain), y, strips))
        self.pairs = []
        for _, _, (a, b) in sorted(found, key=lambda f: (-f[0], f[1])):
            if all(a.first > d.last or b.last < c.first for c, d in self.pairs):
                self.pairs.append((a, b))
        self.pairs.sort(key=lambda p: p[0].first)
        self.strips = [s for pair in self.pairs for s in pair]
        self._under_dust(looks)

    def _under_dust(self, looks: dict) -> None:
        """Where dust hides the poly over a strip, the diffusion of an n row cannot tell a gate from a gap. But the poly of
        every gate goes on a little beyond the diffusion, and there it may be seen."""
        middle, seen = self.p.along(1)
        blind = self.p.blurred()
        for s in self.strips:
            hid = blind[s.first : s.last + 1].sum(axis=0).astype(float)
            if not hid.any():
                continue
            edges = [r for r in (s.first - 1, s.last) if 0 <= r < len(middle)]
            v = np.where(seen[edges] > 0, middle[edges], -9.0).max(axis=0)  # the brighter side, where it is seen
            use = (hid > 0) & (v > -9)
            if not use.any():
                continue
            v = np.where(use, v, 0.0)
            gate = np.minimum(((v - 0.85) / 0.2) ** 2, 16)
            none = np.minimum((np.maximum(v, 0) / 0.2) ** 2, 16)
            extra = np.where(use, hid, 0)[None] * np.stack([none, none, gate, none, gate, none])
            cost = looks[s.kind][:, s.first : s.last + 1].sum(axis=1) + extra
            s.state = self._along(cost[:, None, :])[1][0]

    def _rows(self) -> list[tuple]:
        """(kind, first row, last row)"""
        here, blind = self.d.at(), self.d.blurred()
        inside = np.zeros_like(blind)
        inside[EDGE_OF_DIE:-EDGE_OF_DIE, EDGE_OF_DIE:-EDGE_OF_DIE] = True
        dark = inside & ~blind & (here > 0.17) & (here < 1.1)
        count, kinds = dark.sum(axis=1), []
        around = ndimage.maximum_filter1d(count, 5)
        for y in range(self.d.shape[0]):
            v = here[y][dark[y]]
            kinds.append("" if len(v) < 5 or len(v) < 0.4 * around[y] else "p" if np.percentile(v, 70) > 0.5 else "n")
        out, y = [], 0
        while y < len(kinds):
            e = y
            while e < len(kinds) and kinds[e] == kinds[y]:
                e += 1
            if kinds[y] and e - y >= 2:
                out.append((kinds[y], y, e - 1))
            y = e
        return out

    def _cost(self, kind: str) -> np.ndarray:
        """How badly every point of the grid fits to: nothing, diffusion, a gate, a long gate (its first, second, third column)."""
        full, thin, side = (0.72, 0.23, 0.58) if kind == "p" else (0.33, 0.08, 0.25)
        dark = -0.36 if kind == "p" else -0.47
        #         diffusion photo: here, beside; poly photo: here, beside
        looks = [(0.0, 0.05, 0.05, 0.0), (full, full * 0.93, dark, dark), (thin, side, 0.80, -0.19)]
        looks += [(0.02, full / 2, 1.6, 0.9), (0.0, 0.02, 1.6, 1.6), (0.02, full / 2, 1.6, 0.9)]
        cost = np.zeros((len(looks), *self.d.shape))
        for k, (s, sigma) in enumerate(((self.d, (0.11, 0.12)), (self.p, (0.20, 0.20)))):
            seen, most = ~s.blurred(), 16 if k else 9  # dust looks like diffusion; nothing looks like a gate but a gate
            for n, v in enumerate((s.at(), self.near(s))):
                for q, look in enumerate(looks):
                    cost[q] += np.where(seen, np.minimum(((v - look[2 * k + n]) / sigma[n]) ** 2, most), 0)
        cost[1:, :, :EDGE_OF_DIE] = cost[1:, :, -EDGE_OF_DIE:] = 1e4
        return cost

    @staticmethod
    def _along(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The best sequence of states from left to right, for every row: there is diffusion on both sides of every gate."""
        step, (_, rows, n) = np.full((6, 6), 1e5), cost.shape
        for one, other in ((0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (1, 3), (3, 4), (4, 5), (5, 1)):
            step[other, one] = 0
        best, back = cost[:, :, 0], np.zeros((n, 6, rows), int)
        for x in range(1, n):
            ways = best[None] + step[:, :, None]
            back[x] = ways.argmin(axis=1)
            best = ways.min(axis=1) + cost[:, :, x]
        state = np.zeros((rows, n), int)
        state[:, -1] = best.argmin(axis=0)
        for x in range(n - 1, 0, -1):
            state[:, x - 1] = back[x][state[:, x], np.arange(rows)]
        return best.min(axis=0), np.minimum(state, 2)


# ---- what it does ------------------------------------------------------------------------------------------------------------


class Switches:
    """The circuit as switches with a resistance. In every group of nets that hang together through channels the voltages are
    those of the resistors; a net that nothing drives keeps its charge. All groups take the same time to answer."""

    CARRIES = {"n": 1.0, "p": 0.5}  # electrons are faster than holes
    LONG = 0.2

    def __init__(self, transistors: list[tuple], supply: dict, inputs: list[str]):
        fixed = set(supply) | set(inputs)
        self.value = dict.fromkeys({n for t in transistors for n in t[1:4]}, 0) | dict.fromkeys(inputs, 0) | supply
        hang, load, groups = Nets(), {}, {}
        for _, g, a, b, _ in transistors:
            load[g] = load.get(g, 0) + 1
            if a not in fixed and b not in fixed:
                hang.join(a, b)
        for t in transistors:
            for n in t[2:4]:
                if n not in fixed:
                    groups.setdefault(hang.find(n), {})[id(t)] = t
        self.groups, self.listens = [], {}
        for ts in groups.values():
            ts = list(ts.values())
            nets = sorted({n for t in ts for n in t[2:4] if n not in fixed})
            ends = sorted({n for t in ts for n in t[2:4] if n in fixed})
            gates = sorted({t[1] for t in ts})
            at = {n: k for k, n in enumerate(nets + ends)}
            wires = [
                (gates.index(g), int(kind == "n"), at[a], at[b], self.CARRIES[kind] * (self.LONG if weak else 1))
                for kind, g, a, b, weak in ts
            ]
            for n in {*gates, *ends}:
                self.listens.setdefault(n, []).append(len(self.groups))
            self.groups.append((nets, ends, gates, wires, np.array([1.0 + 3 * load.get(n, 0) for n in nets]), {}))
        self.todo = set(range(len(self.groups)))
        self.rest()

    @staticmethod
    def _voltages(old: tuple, ends: tuple, gates: tuple, wires: list, load: np.ndarray) -> tuple:
        n = len(old)
        g = np.zeros((n + len(ends),) * 2)
        for k, on, a, b, s in wires:
            if gates[k] == on:
                g[a, b] += s
                g[b, a] += s
        count, label = connected_components(g[:n, :n] > 0, directed=False)
        out = np.array(old, float)
        for k in range(count):
            mine = np.flatnonzero(label == k)
            if g[mine][:, n:].any():
                m = np.diag(g[mine].sum(axis=1)) - g[np.ix_(mine, mine)]
                out[mine] = np.linalg.solve(m, g[mine][:, n:] @ np.array(ends, float))
            else:  # charge flows until all have the same voltage
                out[mine] = load[mine] @ out[mine] / load[mine].sum()
        return tuple(int(v) for v in out > 0.5)

    def _answer(self, k: int) -> list[tuple]:
        nets, ends, gates, wires, load, known = self.groups[k]
        key = tuple(tuple(self.value[n] for n in ns) for ns in (nets, ends, gates))
        if key not in known:
            known[key] = self._voltages(*key, wires, load)
        return [(n, x) for n, x in zip(nets, known[key]) if x != self.value[n]]

    def _take(self, news: list[tuple]) -> None:
        for n, x in news:
            self.value[n] = x
            self.todo.update(self.listens.get(n, ()))

    def rest(self) -> None:
        for turn in range(100000):
            if not self.todo:
                return
            if turn < 300:
                now, self.todo = sorted(self.todo), set()
            else:  # two that wait for each other would go on for ever
                now = [min(self.todo)]
                self.todo.discard(now[0])
            for news in [self._answer(k) for k in now]:
                self._take(news)

    def set(self, values: dict) -> None:
        self._take([(n, x) for n, x in values.items() if self.value.get(n) != x])
        self.rest()


def main() -> None:
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    pictures = Pictures(folder)
    kind = pictures.kind
    chip = Switches(
        Layout(pictures).circuit(),
        {n: int(n == HIGH) for n, k in kind.items() if k == "supply"},
        [n for n, k in kind.items() if k == "input"],
    )
    with (folder / "inputs.csv").open() as f:
        rows = list(csv.DictReader(f))
    outputs = [n for n, k in kind.items() if k == "output"]
    with out.open("w", newline="") as f:
        write = csv.writer(f, lineterminator="\n")
        write.writerow(outputs)
        for row in rows:
            chip.set({CLOCK: 0} | {n: int(x) for n, x in row.items()})
            write.writerow([chip.value.get(n, 0) for n in outputs])
            chip.set({CLOCK: 1})


if __name__ == "__main__":
    main()

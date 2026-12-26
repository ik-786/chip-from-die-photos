"""Plausible but wrong programs, each one or two edits away from the reference solution.

Each is what a competent implementation looks like when it misses one property of the photographs, the chips or the question.
scripts/run_local.py builds every variant from solution/read_chip.py and requires it to fail.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Wrong:
    name: str
    what: str
    edits: tuple[tuple[str, str], ...]

    def source(self, reference: str) -> str:
        for fixed, broken in self.edits:
            if reference.count(fixed) != 1:
                raise ValueError(f"{self.name}: this is not exactly once in the reference: {fixed}")
            reference = reference.replace(fixed, broken)
        return reference


WRONG = [
    # --- the photographs
    Wrong(
        "nearest_step",
        "Shifts every photograph to the nearest step of the grid. The table is up to a whole step off.",
        (("        self.agree()\n\n    def agree(", "\n    def agree("), ("            v.ask_neighbours()\n", "")),
    ),
    Wrong(
        "layers_alone",
        "Every layer is put together by itself, and nobody looks whether the contacts of two layers meet.",
        (
            ('        rim = self._check("poly", ', '        rim = {} and self._check("poly", '),
            ('        self._check("diffusion", ', '        0 and self._check("diffusion", '),
        ),
    ),
    Wrong(
        "one_look",
        "Looks for contacts only in the metal, not at the holes below it. Some of them lie under dust.",
        (("cost = {(-1, 0, there): np.where(unknown, 0, ", "cost = {(-1, 0, there): np.where(unknown | True, 0, "),),
    ),
    Wrong(
        "flakes_are_metal",
        "Takes flakes for a part of the wires that they lie on.",
        (
            (
                "        self.light = spot((soft > 0.25, fine > 0.15), 2.6) | self.light & apart\n",
                "        self.light = np.zeros_like(self.light)\n",
            ),
        ),
    ),
    # --- what is hidden
    Wrong(
        "what_you_see",
        "A wire that cannot be seen is not there.",
        (
            ("            elif more > AGAINST:\n", "            elif False:\n"),
            ("        self._suspect(self.base[0])\n", ""),
        ),
    ),
    Wrong(
        "fewest_steps",
        "The shortest wire is the right one, corners and branches cost nothing.",
        (("        return total + HAIRPIN * len(turns)\n", "        return 0.0\n"),),
    ),
    Wrong(
        "no_circuit",
        "Takes the simplest wires and never asks whether the circuit makes sense.",
        (("        if self.sense is None:\n            return 0.0\n", "        if True:\n            return 0.0\n"),),
    ),
    Wrong(
        "no_memory_without_a_loop",
        "Thinks that a net which nobody drives half of the time is a mistake. Some flip-flops are built like that.",
        (("        return any(len(alone) > 3 and ", "        return False and any(len(alone) > 3 and "),),
    ),
    Wrong(
        "reading_order",
        "Completes the hidden places from left to right instead of the clearest first, and never comes back.",
        (
            ("            key = max(left, key=lambda q: left[q][0])\n", "            key = next(iter(left))\n"),
            ("            self._agree()\n            if not self._link() and not self._both():\n", "            if True:\n"),
        ),
    ),
    # --- the circuit
    Wrong(
        "pads_apart",
        "Forgets that a pad connects all upper metals.",
        (("            for k in range(1, len(self.metals) - 1):\n", "            for k in ():\n"),),
    ),
    Wrong(
        "equal_strength",
        "Does not see that some transistors have a wide gate, and are weak.",
        (("    LONG = 0.2\n", "    LONG = 1.0\n"),),
    ),
    Wrong(
        "no_charge",
        "A net that is connected with nothing is low.",
        (("                out[mine] = load[mine] @ out[mine] / load[mine].sum()\n", "                out[mine] = 0.0\n"),),
    ),
    Wrong(
        "after_the_pulse",
        "Reads the outputs when the clock is high, one step too late.",
        (
            (
                "            chip.set({CLOCK: 0} | {n: int(x) for n, x in row.items()})\n",
                "            chip.set({CLOCK: 0} | {n: int(x) for n, x in row.items()})\n            chip.set({CLOCK: 1})\n",
            ),
        ),
    ),
]

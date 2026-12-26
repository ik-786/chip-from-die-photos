"""Compares an answer with the truth."""

from __future__ import annotations

import csv
import io

FREE = "-"  # does not count


def check(answer: str, truth: str) -> str | None:
    """What is wrong with the answer, or None."""
    try:
        got = list(csv.reader(io.StringIO(answer, newline="")))
    except csv.Error as e:
        return f"the output is no CSV file: {e}"
    got = [[cell.strip() for cell in row] for row in got if row]
    want = list(csv.reader(io.StringIO(truth, newline="")))
    if not got:
        return "the output is empty"
    names, pads, rows = got[0], want[0], want[1:]
    if sorted(names) != sorted(pads):
        return f"the columns have to be {', '.join(pads)}, not {', '.join(names)[:200]}"
    if len(got) - 1 != len(rows):
        return f"{len(got) - 1} rows, but the input has {len(rows)}"
    if any(len(row) != len(names) for row in got):
        return "not all rows have the same number of columns"
    at = [names.index(p) for p in pads]
    wrong = [
        (k, p)
        for k, (g, w) in enumerate(zip(got[1:], rows), 1)
        for p, i, level in zip(pads, at, w)
        if level != FREE and g[i] != level
    ]
    if not wrong:
        return None
    count, (row, pad) = len({k for k, _ in wrong}), wrong[0]
    return f"{count} of {len(rows)} rows are wrong, the first is row {row}, output {pad}"

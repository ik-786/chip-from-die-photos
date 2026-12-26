"""Verifier: runs /app/read_chip.py on 15 chips it has never seen.

The chips in tests/chips were made by fab/ in the repository: synthesised from Verilog, placed, routed and photographed by
a simulated microscope. The truth, expected.csv, comes from a simulation of the Verilog, not of the transistors. Only the
files of the case reach the program. Every output has to be right in every cycle, on all chips (tests/check.py).
"""

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cases import answer, names, unpack  # noqa: E402
from check import check  # noqa: E402

APP = Path(os.environ.get("APP_DIR", "/app"))
PROGRAM = APP / "read_chip.py"
TIME_LIMIT = float(os.environ.get("TIME_LIMIT", "300"))  # s
JOBS = int(os.environ.get("VERIFIER_JOBS", "2"))
ENV = {**os.environ, **{f"{k}_NUM_THREADS": "1" for k in ("OMP", "OPENBLAS", "MKL")}}
CHIPS = Path(os.environ.get("CHIPS_DIR", HERE / "chips"))
HIDDEN = names(CHIPS)


def grade(name: str, program: Path = PROGRAM, chips: Path = CHIPS) -> str | None:
    """Runs the program on one chip and says what is wrong, if anything."""
    with tempfile.TemporaryDirectory(prefix="chip_") as tmp:
        folder, work = Path(tmp) / "case", Path(tmp) / "work"
        work.mkdir()
        unpack(chips / name, folder)
        output = work / "outputs.csv"
        try:
            run = subprocess.run(
                [sys.executable, "-I", str(HERE / "sandbox.py"), str(program), str(folder), str(output)],
                capture_output=True,
                text=True,
                timeout=TIME_LIMIT,
                cwd=work,
                env=ENV,
            )
        except subprocess.TimeoutExpired:
            return f"read_chip.py took more than {TIME_LIMIT:.0f} s"
        if run.returncode:
            return f"read_chip.py exited with {run.returncode}: {run.stderr[-1500:]}"
        try:
            given = output.read_text()
        except (OSError, ValueError) as e:
            return f"no output: {e!r}"
        return check(given, answer(chips / name))


@pytest.fixture(scope="session")
def verdicts():
    if not PROGRAM.exists():
        pytest.fail("/app/read_chip.py does not exist")
    with ThreadPoolExecutor(JOBS) as pool:
        yield {name: pool.submit(grade, name) for name in HIDDEN}


@pytest.mark.parametrize("name", HIDDEN)
def test_chip(name, verdicts):
    problem = verdicts[name].result()
    assert problem is None, problem

"""What a chip does, from its Verilog alone: compiled to C++ by Yosys (CXXRTL). Neither the cells nor the layout nor the
photos have anything to do with it."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from synth import yosys


def ports(verilog: str, top: str) -> list[tuple[str, str, int]]:
    """(name, direction, bits) in the order of the module header."""
    import re

    head = re.search(rf"module\s+{top}\s*\((.*?)\);", verilog, re.S)[1]
    out = []
    for part in head.split(","):
        m = re.match(r"\s*(input|output)\s*(?:reg|wire)?\s*(?:\[(\d+):0\])?\s*(\w+)\s*$", part)
        out.append((m[3], m[1], int(m[2] or 0) + 1))
    return out


def simulate(verilog: str, top: str, rows: list[dict[str, int]]) -> list[dict[str, int]]:
    """For every row: the inputs are set while the clock is low, the outputs are read, then comes one pulse of the clock."""
    import yowasp_yosys

    p = ports(verilog, top)
    ins = [(n, w) for n, d, w in p if d == "input" and n != "clk"]
    outs = [(n, w) for n, d, w in p if d == "output"]
    name = lambda n: "p_" + n.replace("_", "__")  # noqa: E731
    main = (
        '#include "design.cc"\n#include <cstdio>\nint main() {\n  cxxrtl_design::' + name(top) + " t;\n  unsigned v;\n"
        "  t.p_clk.set<bool>(false); t.step();\n  for (;;) {\n"
        + "".join(f'    if (scanf("%u", &v) != 1) return 0; t.{name(n)}.set<uint32_t>(v);\n' for n, _ in ins)
        + "    t.p_clk.set<bool>(false); t.step();\n"
        + "".join(f'    printf("%u ", (unsigned)t.{name(n)}.get<uint32_t>());\n' for n, _ in outs)
        + '    puts("");\n    t.p_clk.set<bool>(true); t.step();\n  }\n}\n'
    )
    share = Path(yowasp_yosys.__file__).parent / "share" / "include" / "backends" / "cxxrtl" / "runtime"
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "in.v").write_text(verilog)
        yosys(f"read_verilog in.v\nhierarchy -top {top}\nproc\nflatten\nwrite_cxxrtl design.cc\n", d)
        (d / "main.cc").write_text(main)
        subprocess.run(["g++", "-std=c++14", "-O1", "-w", f"-I{share}", "main.cc", "-o", "run"], cwd=d, check=True)
        text = "\n".join(" ".join(str(r.get(n, 0)) for n, _ in ins) for r in rows)
        done = subprocess.run([str(d / "run")], input=text, capture_output=True, text=True, check=True).stdout
    return [dict(zip([n for n, _ in outs], map(int, line.split()))) for line in done.strip().split("\n")]

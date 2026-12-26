"""From Verilog to cells, with Yosys and ABC (pip install yowasp-yosys)."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

FUNCTIONS = {
    "INV": "!A",
    "NAND2": "!(A*B)",
    "NAND3": "!(A*B*C)",
    "NAND4": "!(A*B*C*D)",
    "NOR2": "!(A+B)",
    "NOR3": "!(A+B+C)",
    "AOI21": "!(A*B+C)",
    "OAI21": "!((A+B)*C)",
    "AOI22": "!(A*B+C*D)",
    "OAI22": "!((A+B)*(C+D))",
    "XOR2": "A*!B+!A*B",
    "MUX2": "!S*A+S*B",
}
SIX_NANDS = """
module \\$_DFF_P_ (input D, C, output Q);
  wire a, b, s, r, qn;
  NAND2 g1(.A(b), .B(s), .Y(a));
  NAND2 g2(.A(a), .B(C), .Y(s));
  NAND3 g3(.A(s), .B(C), .C(b), .Y(r));
  NAND2 g4(.A(r), .B(D), .Y(b));
  NAND2 g5(.A(s), .B(qn), .Y(Q));
  NAND2 g6(.A(r), .B(Q), .Y(qn));
endmodule
"""


@dataclass
class Netlist:
    ports: dict[str, str]  # name of the pad -> "input" or "output"
    cells: list[tuple[str, dict[str, str]]] = field(default_factory=list)  # (cell, {pin: net}); a pad has a net of its own name


def yosys(script: str, folder: Path) -> None:
    import os

    import yowasp_yosys

    (folder / "run.ys").write_text(script)
    here = os.getcwd()
    os.chdir(folder)
    try:
        code = yowasp_yosys.run_yosys(["-q", "-s", "run.ys"])
    finally:
        os.chdir(here)
    if code:
        raise RuntimeError(f"yosys: {code}")


def synthesize(verilog: str, top: str, area: dict[str, float], flipflop: str) -> Netlist:
    """area: the cells there are, and how much each costs. flipflop: a cell, or "NAND" for six gates."""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "in.v").write_text(verilog)
        (d / "lib.genlib").write_text(
            "\n".join(
                f"GATE {c} {area[c]} Y={f}; PIN * UNKNOWN 1 999 1.0 0.1 1.0 0.1" for c, f in FUNCTIONS.items() if c in area
            )
            + "\nGATE ZERO 0 Y=CONST0;\nGATE ONE 0 Y=CONST1;\n"
        )
        own = f"module \\$_DFF_P_ (input D, C, output Q); {flipflop} _TECHMAP_REPLACE_ (.D(D), .CK(C), .Q(Q)); endmodule\n"
        (d / "ff.v").write_text(SIX_NANDS if flipflop == "NAND" else own)
        (d / "abc.txt").write_text("strash; ifraig; dc2; dc2; strash; dch -f; map -a\n")
        yosys(
            f"read_verilog in.v\nsynth -top {top} -flatten\ndfflegalize -cell $_DFF_P_ x\nabc -genlib lib.genlib -script abc.txt\n"
            "techmap -map ff.v\nopt_clean -purge\nwrite_json out.json\n",
            d,
        )
        m = json.loads((d / "out.json").read_text())["modules"][top]
    name = {"0": "gnd", "1": "vdd"}
    out = Netlist({})
    for port, v in m["ports"].items():
        for k, bit in enumerate(v["bits"]):
            pad = port if len(v["bits"]) == 1 else f"{port}{k}"
            out.ports[pad] = v["direction"]
            if v["direction"] == "input":
                name[bit] = f"i_{pad}"
                out.cells.append(("BUF", {"A": pad, "Y": f"i_{pad}"}))
    net = lambda b: name.setdefault(b, f"n{b}") if not isinstance(b, str) else name[b]  # noqa: E731
    for c in m["cells"].values():
        kind = c["type"].lstrip("\\")
        pins = {p: net(b[0]) for p, b in c["connections"].items()}
        if kind in ("ZERO", "ONE"):
            raise ValueError("a constant")
        out.cells.append((kind, pins))
    for port, v in m["ports"].items():
        if v["direction"] == "output":
            for k, bit in enumerate(v["bits"]):
                out.cells.append(("BUF", {"A": net(bit), "Y": port if len(v["bits"]) == 1 else f"{port}{k}"}))
    return out

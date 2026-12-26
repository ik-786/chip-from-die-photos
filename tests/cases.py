"""A hidden chip is a few zip archives: NAME_LAYER.zip with the photographs of a layer, NAME_tables.zip with the tables and the
answer."""

import zipfile
from pathlib import Path

ANSWER = "expected.csv"
PARTS = ("metal3", "metal2", "metal1", "poly", "diffusion", "tables")


def names(folder: Path) -> list[str]:
    return sorted(p.name.removesuffix("_tables.zip") for p in folder.glob("*_tables.zip"))


def archives(chip: Path) -> dict[str, Path]:
    return {part: chip.parent / f"{chip.name}_{part}.zip" for part in PARTS}


def pack(folder: Path, chip: Path) -> None:
    """The same files always give the same archives."""
    chip.parent.mkdir(parents=True, exist_ok=True)
    parts = {}
    for p in sorted(p for p in folder.rglob("*") if p.is_file()):
        parts.setdefault(p.stem.split("_")[0] if p.parent.name == "photos" else "tables", []).append(p)
    for part, file in archives(chip).items():
        file.unlink(missing_ok=True)
        if part in parts:
            with zipfile.ZipFile(file, "w") as z:
                for p in parts[part]:
                    z.writestr(zipfile.ZipInfo(str(p.relative_to(folder))), p.read_bytes())


def unpack(chip: Path, folder: Path, everything: bool = False) -> None:
    """Everything but the answer."""
    for file in archives(chip).values():
        if file.exists():
            with zipfile.ZipFile(file) as z:
                z.extractall(folder, [n for n in z.namelist() if everything or n != ANSWER])


def answer(chip: Path) -> str:
    with zipfile.ZipFile(archives(chip)["tables"]) as z:
        return z.read(ANSWER).decode()

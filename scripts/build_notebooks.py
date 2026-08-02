#!/usr/bin/env python
"""Convert percent-format notebook sources into deterministic .ipynb files."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_percent_source(path: Path) -> list[dict]:
    cells: list[dict] = []
    cell_type = None
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        if cell_type is None:
            return
        source = buffer
        if cell_type == "markdown":
            converted = []
            for line in source:
                if line.startswith("# "):
                    converted.append(line[2:])
                elif line == "#\n" or line == "#":
                    converted.append("\n" if line.endswith("\n") else "")
                else:
                    converted.append(line)
            source = converted
        cells.append(
            {
                "cell_type": cell_type,
                "metadata": {},
                "source": source,
                **({"execution_count": None, "outputs": []} if cell_type == "code" else {}),
            }
        )
        buffer = []

    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        if line.startswith("# %%"):
            flush()
            cell_type = "markdown" if "[markdown]" in line else "code"
        elif cell_type is not None:
            buffer.append(line)
    flush()
    return cells


def build(source: Path) -> Path:
    target = source.with_suffix(".ipynb")
    notebook = {
        "cells": parse_percent_source(source),
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return target


def main() -> None:
    sources = sorted((ROOT / "notebooks").glob("*_Colab.py"))
    if not sources:
        raise SystemExit("No percent-format Colab sources found")
    for source in sources:
        print(build(source).relative_to(ROOT))


if __name__ == "__main__":
    main()


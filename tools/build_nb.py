"""Convert a percent-format script (# %% / # %% [markdown]) into a Jupyter notebook."""
import sys, re, nbformat
from pathlib import Path

def convert(src: Path, dst: Path):
    text = src.read_text(encoding="utf-8")
    parts = re.split(r"^# %%(.*)$", text, flags=re.M)
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for i in range(1, len(parts), 2):
        tag, body = parts[i], parts[i + 1].strip("\n")
        if "[markdown]" in tag:
            md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
            nb.cells.append(nbformat.v4.new_markdown_cell(md))
        elif body.strip():
            nb.cells.append(nbformat.v4.new_code_cell(body))
    nbformat.write(nb, dst)
    print("wrote", dst, len(nb.cells), "cells")

if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))

"""Dump a Kaggle notebook's cells to text (parse only; never executes anything)."""
import json
import sys


def main():
    path, out = sys.argv[1], sys.argv[2]
    nb = json.load(open(path))
    with open(out, "w") as f:
        for i, c in enumerate(nb["cells"]):
            src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
            f.write(f"\n##### CELL {i} [{c['cell_type']}] {len(src)} chars\n")
            f.write(src)
            f.write("\n")
    print(len(nb["cells"]), "cells")


if __name__ == "__main__":
    main()

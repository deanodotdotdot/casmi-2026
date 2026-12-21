"""Extract the pinned modules and the embedded frozen pipeline from the public notebook's sources cell.

Parses the cell with `ast` and reads only literal assignments (never executes notebook code). Writes each module, the
decoded frozen notebook, and a cell-by-cell text dump of the frozen notebook into OUT_DIR.
"""
import ast
import base64
import hashlib
import json
import sys
from pathlib import Path


def main():
    nb_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads(nb_path.read_text())
    src = None
    for c in nb["cells"]:
        s = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        if "FROZEN_B64 = " in s and "MODULES = {}" in s:
            src = s
            break
    assert src is not None, "sources cell not found"
    tree = ast.parse(src)
    modules, consts = {}, {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "MODULES":
                modules[ast.literal_eval(t.slice)] = ast.literal_eval(node.value)
            elif isinstance(t, ast.Name):
                try:
                    consts[t.id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
    report = {}
    for name, text in modules.items():
        (out_dir / name).write_text(text)
        report[name] = {"sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "pinned": consts.get("MODULE_SHA256", {}).get(name)}
    frozen = base64.b64decode(consts["FROZEN_B64"])
    (out_dir / "frozen.ipynb").write_bytes(frozen)
    report["frozen.ipynb"] = {"sha256": hashlib.sha256(frozen).hexdigest(), "pinned": consts.get("FROZEN_SHA256")}
    fnb = json.loads(frozen)
    with open(out_dir / "frozen.txt", "w") as f:
        for i, c in enumerate(fnb["cells"]):
            s = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
            f.write(f"\n##### FCELL {i} [{c['cell_type']}] {len(s)} chars\n{s}\n")
    json.dump(report, open(out_dir / "extract_report.json", "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

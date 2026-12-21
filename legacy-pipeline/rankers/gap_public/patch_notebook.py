"""Make the private replay copy of Roman Rozen's public notebook (gap-public): the smallest text patch that lets it
read our private dataset instead of the competition's files. Parses and rewrites text only; never runs notebook code.

The patch (each replacement asserted to apply exactly once):
  outer notebook, session cell: find the one attached directory holding `replay_manifest.json` (our private dataset:
    train.parquet, test.parquet, sample_submission.csv), export it as CASMI_REPLAY_COMP for the pipeline subprocess and
    put it first among the competition-folder candidates;
  embedded 0.465 pipeline (base64, pinned by SHA-256), two lines:
    locate_data_dir(): CASMI_REPLAY_COMP first among its candidate folders;
    the E004 preflight: accept CASMI_REPLAY_COMP besides the two competition mount paths;
  outer notebook, sources cell: the new FROZEN_B64 and its FROZEN_SHA256.
The pipeline's own `COMP = os.path.dirname(find('test.parquet'))` (shortest test.parquet under /kaggle/input) is left
alone: our file is the shortest such path, and the patched preflight asserts that it is our folder.

  /home/dean/mass-spec/.venv/bin/python -I rankers/gap_public/patch_notebook.py NOTEBOOK.ipynb OUT_DIR
writes OUT_DIR/<notebook name>.ipynb, OUT_DIR/patch.json, OUT_DIR/outer.diff and OUT_DIR/frozen.diff.
"""
from __future__ import annotations

import base64
import difflib
import hashlib
import json
import sys
from pathlib import Path

OUTER_OLD = ("COMP = next((p for p in (INPUT / 'competitions/enveda-CASMI26-molecule-id-mass-spectra',\n")
OUTER_NEW = ("# gap-public replay patch: our private dataset (train.parquet, test.parquet, sample_submission.csv) replaces\n"
             "# the competition's files; the embedded pipeline reads the same folder through CASMI_REPLAY_COMP.\n"
             "REPLAY_DIRS = sorted({p.parent for p in INPUT.rglob('replay_manifest.json')})\n"
             "assert len(REPLAY_DIRS) == 1, REPLAY_DIRS\n"
             "os.environ['CASMI_REPLAY_COMP'] = str(REPLAY_DIRS[0])\n"
             "print('REPLAY COMP', REPLAY_DIRS[0], (REPLAY_DIRS[0] / 'replay_manifest.json').read_text())\n"
             "COMP = next((p for p in (REPLAY_DIRS[0], INPUT / 'competitions/enveda-CASMI26-molecule-id-mass-spectra',\n")

# raw JSON text of the embedded notebook (each source line is one JSON string)
FROZEN_PATCHES = [
    ('"        Path(\\"/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra\\"),\\n",',
     '"        Path(os.environ[\\"CASMI_REPLAY_COMP\\"]),\\n",\n'
     '    "        Path(\\"/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra\\"),\\n",'),
    ('"    assert comp in {f\'/kaggle/input/{slug}\', f\'/kaggle/input/competitions/{slug}\'}\\n",',
     '"    assert comp in {f\'/kaggle/input/{slug}\', f\'/kaggle/input/competitions/{slug}\', '
     'os.path.realpath(os.environ[\'CASMI_REPLAY_COMP\'])}\\n",'),
]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def cell_text(c) -> str:
    return c["source"] if isinstance(c["source"], str) else "".join(c["source"])


def main() -> None:
    src_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    raw = src_path.read_bytes()
    nb = json.loads(raw)
    cells = nb["cells"]

    # ---- the embedded pipeline
    i_src = next(i for i, c in enumerate(cells) if "FROZEN_B64 = '" in cell_text(c) and "MODULES = {}" in cell_text(c))
    s11 = cell_text(cells[i_src])
    old_b64 = s11.split("FROZEN_B64 = '", 1)[1].split("'", 1)[0]
    old_pin = s11.split("FROZEN_SHA256 = '", 1)[1].split("'", 1)[0]
    frozen = base64.b64decode(old_b64)
    assert sha(frozen) == old_pin, "the embedded pipeline does not match its own pin"
    text = frozen.decode("utf-8")
    new_text = text
    for old, new in FROZEN_PATCHES:
        assert new_text.count(old) == 1, old
        new_text = new_text.replace(old, new, 1)
    new_frozen = new_text.encode("utf-8")
    json.loads(new_frozen)  # still a notebook
    new_pin, new_b64 = sha(new_frozen), base64.b64encode(new_frozen).decode("ascii")
    assert s11.count(old_b64) == 1 and s11.count(old_pin) == 1
    cells[i_src]["source"] = s11.replace(old_b64, new_b64).replace(f"FROZEN_SHA256 = '{old_pin}'", f"FROZEN_SHA256 = '{new_pin}'")

    # ---- the outer session cell
    i_ses = next(i for i, c in enumerate(cells) if OUTER_OLD in cell_text(c))
    s5 = cell_text(cells[i_ses])
    assert s5.count(OUTER_OLD) == 1 and "\nimport os, sys" in s5
    cells[i_ses]["source"] = s5.replace(OUTER_OLD, OUTER_NEW, 1)

    name = src_path.name
    (out / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "frozen_patched.ipynb").write_bytes(new_frozen)
    fd = ""
    for k, (a, b) in enumerate(zip(json.loads(frozen)["cells"], json.loads(new_frozen)["cells"])):
        fd += "".join(difflib.unified_diff(cell_text(a).splitlines(True), cell_text(b).splitlines(True),
                                           f"frozen cell {k} (pinned)", f"frozen cell {k} (replay)", n=2))
    od = "".join(difflib.unified_diff(s5.splitlines(True), cells[i_ses]["source"].splitlines(True),
                                      f"cell {i_ses} (author)", f"cell {i_ses} (replay)", n=2))
    od += (f"--- cell {i_src} (author)\n+++ cell {i_src} (replay)\n-FROZEN_SHA256 = '{old_pin}'\n+FROZEN_SHA256 = '{new_pin}'\n"
           f"-FROZEN_B64 = '<{len(old_b64)} base64 chars of the pinned pipeline>'\n"
           f"+FROZEN_B64 = '<{len(new_b64)} base64 chars of the patched pipeline (frozen.diff)>'\n")
    (out / "frozen.diff").write_text(fd)
    (out / "outer.diff").write_text(od)
    rec = {"source_notebook": {"path": str(src_path), "bytes": len(raw), "sha256": sha(raw)},
           "patched_notebook": {"path": str(out / name), "sha256": sha((out / name).read_bytes())},
           "frozen_sha256": {"author": old_pin, "replay": new_pin},
           "frozen_bytes": {"author": len(frozen), "replay": len(new_frozen)},
           "cells_changed": {"session": i_ses, "sources": i_src},
           "outer_diff": od, "frozen_diff": fd}
    (out / "patch.json").write_text(json.dumps(rec, indent=1))
    print(od)
    print(fd)
    print(json.dumps({k: v for k, v in rec.items() if not k.endswith("diff")}, indent=1))


if __name__ == "__main__":
    main()

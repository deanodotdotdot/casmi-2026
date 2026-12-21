"""Re-check Phase 0 (c) and (d) against the installed Reach v2 baseline (`build/track2_reach_v2/`, main checkout).

Phase 0 read the provisional Reach v2 pools of worktree `exp-w5-reach-v3-placement` before they were installed. This
script compares the SHA-256 recorded in `phase0_headroom.json` for every provisional file with the installed copy
listed in `INSTALLED.json` (and with the installed file's own bytes). (c) is "the answer is new and the `live` pool
does not hold it in Condition B", and (d) is read through the buckets of the (c) molecules, so when every `live`,
`mmp_live` and `glyco_live` file is byte-identical, (c) and (d) are unchanged by construction. The raw Stage-1 files
(`stage1/{ds}_{mode}_raw.parquet`) feed only the "raw has it / not" column; they were not installed and are reported
as such. Writes `phase0_recheck_installed.json` in this folder.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import INPUTS

RES = Path(__file__).resolve().parent
INSTALLED_ROOT = INPUTS / "track2_reach_v2"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    p0 = json.loads((RES / "phase0_headroom.json").read_text())
    inst = json.loads((INSTALLED_ROOT / "INSTALLED.json").read_text())
    inst_by_rel = {f["path"]: f for f in inst["files"]}
    rows = []
    for prov_path, meta in sorted(p0["provisional_baseline"]["files"].items()):
        rel = "build/track2_reach_v2/" + prov_path.split("/build/track2_reach_v2/", 1)[1]
        rec = {"provisional": prov_path, "provisional_sha256": meta["sha256"], "installed": None}
        if rel in inst_by_rel:
            ip = INSTALLED_ROOT.parent / rel.split("build/", 1)[1]
            got = _sha256(ip)
            rec.update({"installed": str(ip), "installed_sha256": got,
                        "installed_record_sha256": inst_by_rel[rel]["sha256"],
                        "identical": got == meta["sha256"] == inst_by_rel[rel]["sha256"]})
        rows.append(rec)
    feeds_c = [r for r in rows if "/stage1/" not in r["provisional"]]
    raw_only = [r for r in rows if "/stage1/" in r["provisional"]]
    all_identical = all(r.get("identical") for r in feeds_c)
    out = {
        "what": __doc__.splitlines()[0],
        "installed_root": str(INSTALLED_ROOT),
        "installed_commit": inst.get("source_commit"),
        "files_feeding_c_and_d": len(feeds_c),
        "files_feeding_c_and_d_identical": sum(1 for r in feeds_c if r.get("identical")),
        "raw_stage1_files_not_installed": len([r for r in raw_only if r["installed"] is None]),
        "c_np_0_4_noref_provisional": p0["c_np_0_4_noref"],
        "c_np_0_4_noref_installed": p0["c_np_0_4_noref"] if all_identical else "RECOMPUTE",
        "stop_rule_outcome_provisional": p0["decision"],
        "stop_rule_outcome_installed": p0["decision"] if all_identical else "RECOMPUTE",
        "changes": "none: every live, mmp_live and glyco_live file Phase 0 read is byte-identical to the installed copy"
        if all_identical else "some files differ: recompute (c) and (d)",
        "files": rows,
    }
    (RES / "phase0_recheck_installed.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "files"}, indent=1))
    return 0 if all_identical else 1


if __name__ == "__main__":
    raise SystemExit(main())

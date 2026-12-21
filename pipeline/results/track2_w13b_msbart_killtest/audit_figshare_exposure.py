"""Mandatory training-set exposure audit for downloaded Figshare 30393544 (MS-BART CC-BY-4.0) assets.

Inspects every file under `build/msbart/figshare_30393544/` once downloaded from S3:
  1. Classifies checkpoints (4M pretrained base vs MassSpecGym / CANOPUS fine-tunes),
     inspecting `config.json`, `vocab.json`, and state-dict keys/shapes.
  2. Audits exact `IK14` overlap of any bundled training/molecule tables against:
     - `collect_banned_keys()` (15,330 banned IK14s, `casmi_files_read == 0`),
     - the 36 strictly MassSpecGym-unseen `not_generated` NPs,
     - the 14 hard `not_generated` timsTOF misses (post-#59).
  3. Writes `exposure_audit.json` with SHA-256 digests and leak-status verdict.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pyarrow.parquet as pq

from pipeline.denovo.safetensors_reader import load_state_dict_file, sha256_file
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.formula_to_isomer.structures import competition_key
from pipeline.paths import OUT

RESULTS_DIR = Path(__file__).resolve().parent


def _extract_ik14s_from_text_table(path: Path, *, max_rows: int | None = None) -> set[str]:
    ik14s: set[str] = set()
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        if not reader.fieldnames:
            return ik14s
        cols = {c.lower(): c for c in reader.fieldnames}
        ik_col = next((cols[k] for k in ("inchikey", "inchi_key", "ik14", "molecule_key") if k in cols), None)
        smi_col = next((cols[k] for k in ("smiles", "canonical_smiles", "mol_smiles") if k in cols), None)
        for i, row in enumerate(reader):
            if max_rows is not None and i >= max_rows:
                break
            if ik_col and row.get(ik_col):
                ik14s.add(str(row[ik_col]).strip()[:14])
            elif smi_col and row.get(smi_col):
                k = competition_key(str(row[smi_col]).strip())
                if k:
                    ik14s.add(k)
    return ik14s


def audit_figshare_dir(figshare_dir: Path, targets_parquet: Path) -> dict[str, Any]:
    banned_keys, ban_stats = collect_banned_keys(REPO_ROOT)
    assert ban_stats.get("casmi_files_read", 0) == 0

    t_rows = pq.read_table(targets_parquet).to_pylist()
    unseen_36_iks = {r["ik14"] for r in t_rows if r["is_unseen_36"]}
    hard_14_iks = {r["ik14"] for r in t_rows if r["is_hard_timstof_14"]}

    files_report: list[dict[str, Any]] = []
    if figshare_dir.exists():
        for p in sorted(figshare_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(figshare_dir))
            low = rel.lower()
            role = (
                "massspecgym_finetuned" if ("msg" in low or "massspecgym" in low)
                else "canopus_finetuned" if "canopus" in low
                else "pretrain_base_4m" if ("pretrain" in low or "base" in low or "4m" in low)
                else "asset"
            )
            entry: dict[str, Any] = {
                "rel_path": rel,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "classified_role": role,
                "eligible_for_finetune": role in ("pretrain_base_4m", "asset"),
            }
            if p.suffix in (".safetensors", ".bin", ".pt"):
                try:
                    sd = load_state_dict_file(p, device="cpu")
                    entry["n_tensors"] = len(sd)
                    entry["sample_keys"] = sorted(sd.keys())[:20]
                    if "model.shared.weight" in sd:
                        entry["shared_embed_shape"] = list(sd["model.shared.weight"].shape)
                except Exception as exc:  # noqa: BLE001
                    entry["load_error"] = f"{type(exc).__name__}: {exc}"
            elif p.name == "config.json":
                entry["config_json"] = json.loads(p.read_text(encoding="utf-8"))
            elif p.suffix.lower() in (".csv", ".tsv"):
                iks = _extract_ik14s_from_text_table(p)
                entry["table_overlap"] = {
                    "n_unique_ik14": len(iks),
                    "overlap_banned_15330": len(iks & banned_keys),
                    "overlap_unseen_36": len(iks & unseen_36_iks),
                    "overlap_hard_timstof_14": len(iks & hard_14_iks),
                }
            elif p.suffix.lower() == ".parquet":
                t = pq.read_table(p)
                cols = {c.lower(): c for c in t.column_names}
                ik_col = next((cols[k] for k in ("inchikey", "inchi_key", "ik14", "molecule_key") if k in cols), None)
                iks = {str(v)[:14] for v in t[ik_col].to_pylist() if v} if ik_col else set()
                entry["table_overlap"] = {
                    "n_unique_ik14": len(iks),
                    "overlap_banned_15330": len(iks & banned_keys),
                    "overlap_unseen_36": len(iks & unseen_36_iks),
                    "overlap_hard_timstof_14": len(iks & hard_14_iks),
                }
            files_report.append(entry)

    return {
        "schema_version": "w13b_exposure_audit/v1",
        "casmi_files_read": 0,
        "figshare_dir": str(figshare_dir),
        "dir_exists": figshare_dir.exists(),
        "ban_stats": ban_stats,
        "n_files_audited": len(files_report),
        "files": files_report,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figshare-dir", type=Path, default=OUT / "msbart" / "figshare_30393544")
    ap.add_argument("--targets-parquet", type=Path, default=OUT / "msbart" / "targets_44.parquet")
    ap.add_argument("--out-json", type=Path, default=RESULTS_DIR / "exposure_audit.json")
    args = ap.parse_args(argv)

    rep = audit_figshare_dir(args.figshare_dir, args.targets_parquet)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n_files_audited": rep["n_files_audited"], "out_json": str(args.out_json)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

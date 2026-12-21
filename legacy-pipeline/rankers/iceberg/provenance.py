"""ICEBERG's provenance and eligibility record (results/rankers/iceberg/README.md, "Eligibility"): the downloaded files'
sizes, md5 and sha256 against the Zenodo record, what the checkpoints say about their own training runs, the publisher's
ms-pred configs that ran them, the code revisions, and MassSpecGym's adducts and instruments. Everything is read as data:
the checkpoints with torch.load(..., weights_only=True), the configs as text through `git show`, nothing executed.

  .venv/bin/python -I rankers/iceberg/provenance.py      # results/rankers/iceberg/provenance.json
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import BUILD, RESULTS, dump, git_commit, log  # noqa: E402

DL = BUILD / "iceberg" / "downloads"
ZEN = DL / "zenodo_18502041"
MSPRED = DL / "ms_pred"  # git clone of https://github.com/coleygroup/ms-pred
PIN, TRAIN_REV = "fc25cec", "3d08224"
CONFIGS = ("configs/iceberg/dag_train_msg_allev.yaml", "configs/iceberg/dag_inten_train_msg_allev.yaml",
           "configs/iceberg/dag_gen_predict_train_msg_allev.yaml")
INFERENCE_FILES = ("src/ms_pred/dag_pred/gen_model.py", "src/ms_pred/dag_pred/inten_model.py", "src/ms_pred/dag_pred/dag_data.py",
                   "src/ms_pred/dag_pred/joint_model.py", "src/ms_pred/magma/fragmentation.py", "src/ms_pred/nn_utils/nn_utils.py",
                   "src/ms_pred/nn_utils/dgl_modules.py", "src/ms_pred/nn_utils/form_embedder.py", "src/ms_pred/nn_utils/transformer_layer.py",
                   "src/ms_pred/common/chem_utils.py")
MSG_LABELS = BUILD / "glacier" / "downloads" / "msg_all_extracted" / "data" / "msg_all" / "labels.tsv"  # GLACIER's extraction (read only)


def digests(p: Path) -> dict:
    h5, h2 = hashlib.md5(), hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h5.update(b)
            h2.update(b)
    return {"bytes": p.stat().st_size, "md5": h5.hexdigest(), "sha256": h2.hexdigest()}


def git(*args) -> str:
    return subprocess.run(["git", "-C", str(MSPRED), *args], check=True, capture_output=True, text=True).stdout


def config_fields(text: str) -> dict:
    keys = ("experiment_name", "script_name", "dataset-name", "split-name", "dataset-labels", "save-dir", "loss-fn", "magma-dag-folder",
            "learning-rate", "hidden-size", "layers", "gnn-layers", "max-nodes", "threshold")
    out = {}
    for k in keys:
        vals = re.findall(rf"(?:^|[\s{{,]){re.escape(k)}:\s*\[?([^\],\n]+)", text, flags=re.M)
        if vals:
            out[k] = sorted(set(v.strip().strip('"') for v in vals))
    return out


def main() -> None:
    import pandas as pd
    import torch
    rec = json.loads((ZEN / "record.json").read_text())
    doc = {"git_commit": git_commit(), "zenodo": {"record": 18502041, "doi": rec["metadata"]["doi"], "title": rec["metadata"]["title"],
                                                   "creators": [c["name"] for c in rec["metadata"]["creators"]], "license": rec["metadata"]["license"]["id"],
                                                   "publication_date": rec["metadata"]["publication_date"],
                                                   "files": {f["key"]: {"bytes": f["size"], "checksum": f["checksum"]} for f in rec["files"]}},
           "files": {}, "checkpoints": {}}
    for name in ("msg_gen.ckpt", "msg_inten_cosine.ckpt"):
        d = digests(ZEN / name)
        z = doc["zenodo"]["files"][name]
        d["zenodo_md5_matches"] = z["checksum"] == f"md5:{d['md5']}" and z["bytes"] == d["bytes"]
        d["url"] = f"https://zenodo.org/api/records/18502041/files/{name}/content"
        doc["files"][name] = d
        ck = torch.load(ZEN / name, map_location="cpu", weights_only=True)
        cb = {k: v for k, v in ck["callbacks"].items() if k.startswith("ModelCheckpoint")}
        cbv = next(iter(cb.values()))
        doc["checkpoints"][name] = {"pytorch_lightning_version": ck["pytorch-lightning_version"], "epoch": ck["epoch"], "global_step": ck["global_step"],
                                    "best_model_path": cbv["best_model_path"], "dirpath": cbv["dirpath"], "best_model_score": float(cbv["best_model_score"]),
                                    "hyper_parameters": ck["hyper_parameters"], "state_dict_tensors": len(ck["state_dict"]),
                                    "parameters": int(sum(t.numel() for t in ck["state_dict"].values()))}
        log(f"{name}: md5 {d['md5']} (Zenodo match {d['zenodo_md5_matches']}), run {cbv['best_model_path']}")
    pin = git("rev-parse", PIN).strip()
    train = git("rev-parse", TRAIN_REV).strip()
    doc["ms_pred"] = {"repository": "https://github.com/coleygroup/ms-pred", "clone_head": git("rev-parse", "HEAD").strip(),
                      "pinned": pin, "pinned_branch": "fix-deps", "pinned_date": git("show", "-s", "--format=%ci", PIN).strip(),
                      "training_configs_commit": train, "training_configs_commit_subject": git("show", "-s", "--format=%s (%an, %ci)", TRAIN_REV).strip(),
                      "training_configs_commit_is_ancestor_of_pinned": subprocess.run(["git", "-C", str(MSPRED), "merge-base", "--is-ancestor", train, pin]).returncode == 0,
                      "inference_files_diff_training_to_pinned": git("diff", "--stat", train, pin, "--", *INFERENCE_FILES).strip(),
                      "configs": {c: config_fields(git("show", f"{TRAIN_REV}:{c}")) for c in CONFIGS},
                      "environment_yml_at_training_commit": [l.strip() for l in git("show", f"{TRAIN_REV}:environment.yml").splitlines()
                                                             if re.search(r"rdkit|lightning|pytorch=|dgl", l)]}
    foam = DL / "foam"
    doc["foam"] = {"repository": "https://github.com/coleygroup/foam", "commit": (foam / "COMMIT").read_text().strip(),
                   "readme_weights_line": next(l.strip() for l in (foam / "README.md").read_text().splitlines() if "MassSpecGym: weights" in l),
                   "readme_nist_line": next(l.strip() for l in (foam / "README.md").read_text().splitlines() if l.strip().startswith("* NIST")),
                   "oracle_loads": next(l.strip() for l in (foam / "oracles.py").read_text().splitlines() if "from ms_pred.dag_pred import" in l)}
    lab = pd.read_csv(MSG_LABELS, sep="\t", dtype=str, usecols=["ionization", "instrument"])
    doc["massspecgym"] = {"labels": str(MSG_LABELS.relative_to(BUILD.parent.parent)), "spectra": len(lab),
                          "adducts": lab["ionization"].value_counts().to_dict(), "instruments": lab["instrument"].value_counts().to_dict()}
    doc["download_bytes_total"] = int(sum(p.stat().st_size for p in DL.rglob("*") if p.is_file()))
    dump(doc, RESULTS / "iceberg" / "provenance.json")
    log(f"wrote {RESULTS / 'iceberg' / 'provenance.json'}")


if __name__ == "__main__":
    main()

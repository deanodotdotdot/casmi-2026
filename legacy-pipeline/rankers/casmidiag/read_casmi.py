"""Any exported re-ranker model read on the CASMI 2022 new molecules' table (rankers/casmidiag/tables.py features) and
the scorers' score tables on it (rankers/score.py --external casmi): the table's lists re-ordered by the model's score
with the one-guess-per-metric-key rule, as benchmark.merge_rerank.order_key reads the tiers' tables and
rankers/compare.py reads the exported models, so CASMI is a selection reading without a 12 GB serving run.

  .venv/bin/python -I rankers/casmidiag/read_casmi.py --models merge_rerank_combined3_regroup_top300 \\
      merge_rerank_combined3_regroup_top300_poolstruct --name tables_check [--model LABEL=PATH] [--log "what was read"]

Per model: MRR@25 with its bootstrap interval, hit@1 and hit@25 over the 392 new molecules and the groups (would-be A,
B and 3; AnalytiCon and eMolecules; the mass halves), the paired difference against S1's and poolstruct's recorded
served reads (results/benchmark/casmi2022/<method>_served.per_molecule.csv) over the same molecules, and, for a model
with a served read of its own, the serving-equality check: the molecules whose table reciprocal rank differs from the
served one. Records results/benchmark/casmi2022/<name>.{json,md}; `--log` appends the read to reads.log (append-only).
`--model LABEL=PATH` reads an export outside predict/ (an unadopted candidate) under LABEL. `--recorded LABEL=PATH` also
pairs every model against a recorded table read's per-molecule file (`<name>_<model>.rr.csv` of an earlier read), with
no new read of that model (results/rankers/stack3/README.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import benchmark.merge_rerank as MR  # noqa: E402
from rankers.casmidiag import ANSWERS, BUILD, CONDITION, METRIC_KEYS, NAME, READS_LOG, RESULTS, TABLE, external_spec, new_ids  # noqa: E402
from rankers.common import git_commit, log  # noqa: E402

S1 = "merge_rerank_combined3_regroup_top300"
POOLSTRUCT = "merge_rerank_combined3_regroup_top300_poolstruct"
CONTROLS = (S1, POOLSTRUCT)
GROUPS = (("new", None), ("would-be A", ("would_be", "A")), ("would-be B", ("would_be", "B")), ("would-be 3", ("would_be", "3")),
          ("AnalytiCon", ("collection", "Analyticon")), ("eMolecules", ("collection", "Emolcules")), ("mass < 348", ("mass_bin", "<348")),
          ("mass >= 348", ("mass_bin", ">=348")))


def use_metric_keys(path=METRIC_KEYS) -> None:
    """benchmark.merge_rerank reads our metric-key file (the shared files' keys plus the table's)."""
    if not path.exists():
        raise SystemExit(f"{path} is missing: run rankers/casmidiag/tables.py features")
    if MR.METRIC_KEYS != path:
        MR.METRIC_KEYS = path
        MR._METRIC_KEYS.clear()


class CasmiTier(MR.Tier):
    """benchmark.merge_rerank.Tier's fields of the CASMI table (its molecules the new ones, a molecule without rows reads
    0), with the scorers' columns joined in the table's row order, as rankers.stack.StackTier joins them."""

    def __init__(self, scorers: list[str], table=TABLE, ids=None, score_dir=BUILD.parent, name=NAME):
        from predict.rerank import FEATURES
        from predict.scorers import load
        df = pd.read_parquet(table)
        df["molecule_id"] = df["molecule_id"].astype(str)
        self.tier, self.retier = "casmi", False
        self.ids = np.array(sorted(new_ids() if ids is None else ids))
        code = pd.Series(np.arange(len(self.ids)), index=self.ids)
        self.mol = code.reindex(df["molecule_id"]).to_numpy(np.int64)
        if (self.mol < 0).any():
            raise ValueError("a table molecule outside the new molecules")
        self.cond = df["condition"].astype(str).to_numpy()
        self.cond_code = np.array([MR.CONDITIONS.index(c) for c in self.cond], np.int64)
        self.group = self.cond_code * len(self.ids) + self.mol
        self.position = df["position"].to_numpy(np.int64)
        self.y = df["is_answer"].to_numpy(bool)
        self.X = df[list(FEATURES)].to_numpy(np.float64)
        self.visible = df["library_visible"].to_numpy(bool).astype(np.float64)
        self.keys = df["candidate_key"].astype(str).to_numpy(object)
        self.slice = {}
        self.n = len(df)
        self.metric_key = MR.candidate_metric_keys(self.keys)
        if self.metric_key is None:
            raise SystemExit("the table's metric keys are incomplete: the one-guess-per-key rule cannot be applied")
        idx = pd.MultiIndex.from_frame(df[["condition", "molecule_id", "candidate_key"]])
        self.extra, self.extra_names = {}, []
        for s in scorers:
            cols = list(load(s).columns)
            path = Path(score_dir) / s / f"scores_{name}.parquet"
            if not path.exists():
                raise SystemExit(f"{path} is missing: rankers/score.py --scorer {s} --external casmi")
            sc = pd.read_parquet(path)
            sc["molecule_id"] = sc["molecule_id"].astype(str)
            sc = sc.set_index(["condition", "molecule_id", "candidate_key"])
            missing = [c for c in cols if c not in sc.columns]
            if missing:
                raise SystemExit(f"{s}'s score table lacks {missing}")
            aligned = sc[cols].reindex(idx)
            for c in cols:
                self.extra[c] = aligned[c].to_numpy(np.float64)
            self.extra_names += cols
            log(f"{name}: {s} joined, {np.isnan(aligned.to_numpy(np.float64)).all(axis=1).mean():.3%} of rows without a score")

    def matrix(self, features) -> np.ndarray:
        return np.column_stack([self.extra[f] if f in self.extra else super().matrix([f])[:, 0] for f in features])


def export_label(name: str) -> str:
    """The export's label of a method or label (`merge_rerank_<label>` or `<label>`; a `--model` override's name as given)."""
    from rankers import scope as SC
    return name if name in SC.MODEL_FILES else name.removeprefix("merge_rerank_")


def method_name(name: str) -> str:
    """The method's name, as the served per-molecule files are named."""
    return name if name.startswith("merge_rerank_") else f"merge_rerank_{name}"


def model_rr(label: str, spec: dict | None = None) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    """(ids, class-2 reciprocal ranks of the model's order on the table, its scorers, the model record); `spec`: an
    external_spec other than the base table's (a tagged table)."""
    from rankers import scope as SC
    from rankers.stack import VARIANT
    label = export_label(label)
    m, scorers = SC.model_of(label)
    t = CasmiTier(scorers) if spec is None else CasmiTier(scorers, table=spec["table"], name=spec["name"])
    key = MR.order_key(t, m.raw(t.matrix(m.features)).astype(np.float64), VARIANT)
    return t.ids, MR.rr_by_condition(t, key)[CONDITION], scorers, SC.model_record(label)


def served_rr(method: str, ids: np.ndarray) -> np.ndarray | None:
    p = RESULTS / f"{method_name(method)}_served.per_molecule.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, dtype={"molecule_id": str}).set_index("molecule_id")["rr"]
    return d.reindex(ids).fillna(0.0).to_numpy(np.float64)


def groups_of(ids: np.ndarray) -> dict[str, np.ndarray]:
    a = pd.read_parquet(ANSWERS).assign(molecule_id=lambda d: d["molecule_id"].astype(str)).set_index("molecule_id").reindex(ids)
    out = {}
    for name, sel in GROUPS:
        out[name] = np.ones(len(ids), bool) if sel is None else (a[sel[0]].astype(str).to_numpy() == sel[1])
    return out


def reading(rr: np.ndarray, k: np.ndarray) -> dict:
    v = rr[k]
    return {"n": int(k.sum()), "mrr": MR.r4(v.mean()) if len(v) else None, "ci95": MR.interval(v) if len(v) else None,
            "hit@1": MR.r4((v == 1.0).mean()) if len(v) else None, "hit@25": MR.r4((v > 0).mean()) if len(v) else None}


def recorded_rr(path, ids: np.ndarray) -> np.ndarray:
    """A recorded table read's reciprocal ranks (molecule_id, rr) over `ids`; every id must be in the file."""
    d = pd.read_csv(path, dtype={"molecule_id": str}).set_index("molecule_id")["rr"]
    missing = set(ids) - set(d.index)
    if missing:
        raise SystemExit(f"{path} lacks {len(missing)} of the molecules read")
    return d.reindex(ids).to_numpy(np.float64)


def read(models: list[str], name: str, what: str | None, overrides: dict, external: str = "casmi", recorded: dict | None = None) -> dict:
    from rankers import scope as SC
    SC.MODEL_FILES.update(overrides)
    spec = external_spec(external)
    use_metric_keys(spec["metric_keys"])
    ids = np.array(sorted(new_ids()))
    groups = groups_of(ids)
    controls = {c: served_rr(c, ids) for c in CONTROLS}
    recorded = {lab: (Path(p), recorded_rr(p, ids)) for lab, p in (recorded or {}).items()}
    table = spec["table"]
    doc = {"table": str(table), "table_md5": hashlib.md5(table.read_bytes()).hexdigest(), "metric_keys": str(spec["metric_keys"]), "condition": CONDITION,
           "molecules": int(len(ids)), "groups": {g: int(k.sum()) for g, k in groups.items()}, "controls": {c: f"{c}_served.per_molecule.csv" for c in CONTROLS},
           "models": {}, "git_commit": git_commit()}
    if recorded:
        doc["recorded"] = {lab: {"file": str(p), "md5": hashlib.md5(p.read_bytes()).hexdigest()} for lab, (p, _) in recorded.items()}
    for label in models:
        t0 = time.time()
        _, rr, scorers, mrec = model_rr(label, None if external == "casmi" else spec)
        rec = {"scorers": scorers, **mrec, "readings": {g: reading(rr, k) for g, k in groups.items()}, "paired": {}, "seconds": round(time.time() - t0, 1)}
        for c, srr in controls.items():
            if srr is None:
                continue
            rec["paired"][f"minus {c} (served)"] = {g: MR.paired(rr[k], srr[k], ids[k]) for g, k in groups.items() if k.sum() >= 2}
        for lab, (_, rrr) in recorded.items():
            rec["paired"][f"minus {lab} (recorded table read)"] = {g: MR.paired(rr[k], rrr[k], ids[k]) for g, k in groups.items() if k.sum() >= 2}
        srr = controls.get(method_name(label), served_rr(label, ids) if label not in overrides else None)
        if srr is not None:  # the serving-equality check of a model with a served read
            diff = np.flatnonzero(np.abs(rr - srr) > 1e-12)
            rec["served_equality"] = {"molecules_differing": int(len(diff)), "differing": [{"molecule_id": str(ids[i]), "table_rr": MR.r4(rr[i]), "served_rr": MR.r4(srr[i])} for i in diff[:50]],
                                      "table_mrr": MR.r4(rr.mean()), "served_mrr": MR.r4(srr.mean())}
        doc["models"][label] = rec
        pd.DataFrame({"molecule_id": ids, "rr": rr}).to_csv(RESULTS / f"{name}_{label}.rr.csv", index=False)
        log(f"{label}: new {rec['readings']['new']['mrr']} (n {len(ids)}){'; served equality: ' + str(rec['served_equality']['molecules_differing']) + ' differing' if 'served_equality' in rec else ''}")
    doc["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (RESULTS / f"{name}.json").write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    (RESULTS / f"{name}.md").write_text(markdown(doc, name))
    if what:
        files = f"results/benchmark/casmi2022/{name}.{{json,md}}, {name}_<model>.rr.csv"
        line = f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\t{doc['git_commit']}\t{what} (table read: {', '.join(models)})\t{files}\n"
        with open(READS_LOG, "a") as f:
            f.write(line)
    return doc


def markdown(doc: dict, name: str) -> str:
    L = [f"# CASMI 2022 table read `{name}`", "", f"Table `{doc['table']}` (md5 {doc['table_md5']}), condition {doc['condition']}, {doc['molecules']} new molecules; "
         f"the exported models' orders with the one-guess-per-metric-key rule; commit {doc['git_commit']}.", "",
         "| model | " + " | ".join(g for g, _ in GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    for label, rec in doc["models"].items():
        cells = []
        for g, _ in GROUPS:
            r = rec["readings"][g]
            cells.append(f"{r['mrr']} [{r['ci95'][0]}, {r['ci95'][1]}] / {r['hit@1']} / {r['hit@25']}" if r["mrr"] is not None else "")
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L += ["", "MRR@25 [95 % bootstrap] / hit@1 / hit@25.", ""]
    for label, rec in doc["models"].items():
        for ctrl, groups in rec["paired"].items():
            L += [f"## {label} {ctrl}", "", "| group | n | difference [95 %] | share positive |", "|---|---|---|---|"]
            for g, p in groups.items():
                L.append(f"| {g} | {p['n']} | {p['difference']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] | {p['share_positive']} |")
            L.append("")
        if "served_equality" in rec:
            e = rec["served_equality"]
            L += [f"## {label}: table against the served read", "", f"{e['molecules_differing']} of {doc['molecules']} molecules differ (table MRR {e['table_mrr']}, served {e['served_mrr']})."]
            if e["differing"]:
                L += ["", "| molecule | table rr | served rr |", "|---|---|---|"] + [f"| {d['molecule_id']} | {d['table_rr']} | {d['served_rr']} |" for d in e["differing"]]
            L.append("")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--name", required=True, help="the record's stem under results/benchmark/casmi2022/")
    ap.add_argument("--model", nargs="*", default=[], metavar="LABEL=PATH", help="an export outside predict/, read under LABEL")
    ap.add_argument("--log", default=None, help="append this read to reads.log, with these words")
    ap.add_argument("--external", default="casmi", help="the table read: casmi, or casmi_<tag> for another ranker checkpoint's table")
    ap.add_argument("--recorded", nargs="*", default=[], metavar="LABEL=PATH", help="also pair against a recorded table read's .rr.csv (no new read of it)")
    a = ap.parse_args()
    overrides = dict(x.split("=", 1) for x in a.model)
    read(a.models, a.name, a.log, overrides, a.external, dict(x.split("=", 1) for x in a.recorded))


if __name__ == "__main__":
    main()

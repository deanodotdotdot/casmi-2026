"""A post-hoc description of the panel's dev part (experiment 1; information, written after novelty.json was read, not
part of the pre-registered rule): what the panel's molecules are and where their nearest library neighbours come from.

  families        the class-3 pool probe's conjugate families (rankers/class3pool/probe.py SMARTS and families: steroid
                  conjugates, acyl carnitines, N-acyl amino acids and amines, fatty-acid and other esters, other) and
                  acyclic structures, for the panel's dev part (all, headline) and tier 1's dev groups
  neighbour       the database class of each panel molecule's nearest visible library structure under asof: COCONUT,
                  PubChem with a CID at or before T, or no database (CID -1, not COCONUT, the molecules the rule keeps
                  visible because their deposition date is unknown)
  nodb_hidden     nn_lib under asof with every no-database library molecule hidden as well (a sensitivity of the rule's
                  choice)
  ring_headline   the shared diagnostics of the headline stratum's ring-containing molecules under asof, exact and loo

  .venv/bin/python -I benchmark/class3_temporal/describe.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_temporal import BENCH, BUILD, EXP1  # noqa: E402


def family_of(smiles_list: list[str]) -> list[str]:
    from rdkit import Chem, RDLogger
    from rankers.class3pool.probe import SMARTS, families
    RDLogger.DisableLog("rdApp.*")
    pats = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
    out = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            out.append("unreadable")
            continue
        fam = families(m, pats)[1]
        if fam == "other" and m.GetRingInfo().NumRings() == 0:
            fam = "other, acyclic"
        out.append(fam)
    return out


def main() -> None:
    from benchmark.class3_temporal.novelty import diagnostics, library_scaffolds, max_tanimoto, skip_rows, summary, tier_a
    from benchmark.class3_temporal.panel import load_panel
    from benchmark.class3_temporal.views import View, own_keys, panel_views
    from rankers.common import answers
    from rankers.realistic import dev_mask
    processes = len(os.sched_getaffinity(0))
    t0 = time.time()
    panel = load_panel()
    p = pd.DataFrame(panel["molecules"])
    p = p[p["split"] == "dev"].reset_index(drop=True)
    views = panel_views(panel)
    nov = pd.read_csv(EXP1 / "novelty_panel.csv").set_index("molecule_key").loc[p["molecule_key"]].reset_index()
    rec = {"note": "post hoc, information: written after novelty.json was read; not part of the pre-registered rule", "families": {}}
    p["family"] = family_of(p["smiles"].tolist())
    ans = pd.read_parquet(BENCH / "tier1_answers.parquet", columns=["molecule_id", "molecule_key", "smiles"])
    ans["molecule_id"] = ans["molecule_id"].astype(str)
    ans = ans[dev_mask(ans["molecule_id"].to_numpy())].reset_index(drop=True)
    ans["would_be"] = answers(1)["would_be"].reindex(ans["molecule_id"]).to_numpy()
    ans["family"] = family_of(ans["smiles"].tolist())
    for name, fam in (("panel dev all", p["family"]), ("panel dev headline", p.loc[p["headline"], "family"])):
        rec["families"][name] = fam.value_counts().to_dict()
    for g in ("A", "B", "3"):
        rec["families"][f"tier-1 dev would-be {g}"] = ans.loc[ans["would_be"] == g, "family"].value_counts().to_dict()
    # the nearest neighbour's database class under asof
    lp = pd.read_parquet(BUILD / "library_pool_rows.parquet").set_index("molecule_key")
    nb = nov["nn_lib_key_asof"]
    cls = np.where(nb.map(lp["in_coconut"]).fillna(False).astype(bool), "COCONUT",
                   np.where(nb.map(lp["cid"]).fillna(-1).to_numpy() < 0, "no database", "PubChem at or before T"))
    hi = nov["nn_lib_asof"].to_numpy() >= 0.85
    rec["neighbour_class_asof"] = {"all": pd.Series(cls).value_counts().to_dict(), "nn_lib >= 0.85": pd.Series(cls[hi]).value_counts().to_dict(),
                                   "headline nn_lib >= 0.85": pd.Series(cls[hi & p["headline"].to_numpy()]).value_counts().to_dict()}
    # nn_lib with the no-database library molecules hidden too
    A, FA = tier_a(processes)
    lib_rows = np.flatnonzero(A["in_library"].to_numpy())
    lib_scaf = library_scaffolds(A.iloc[lib_rows], processes)
    nodb = set(lp.index[(lp["cid"] < 0) & ~lp["in_coconut"]])
    v = views["asof"]
    strict = View("asof_nodb_hidden", frozenset(v.library_hidden | nodb), v.pool_key_hidden, v.T, v.pool_cid_exempt)
    own = [own_keys(m) for m in p.to_dict("records")]
    d = diagnostics(strict, p[["molecule_key", "smiles"]], A, FA, lib_rows, lib_scaf, processes, own)
    rec["nodb_hidden"] = {"no_database_library_molecules": len(nodb), "dev all": summary(d), "dev headline": summary(d[p["headline"].to_numpy()])}
    # the headline's ring-containing molecules
    ring = p["headline"].to_numpy() & (p["scaffold"].fillna("") != "").to_numpy()
    rec["ring_headline"] = {"n": int(ring.sum())}
    for name in ("asof", "exact", "loo"):
        sub = nov.loc[ring, [c for c in nov.columns if c.endswith(f"_{name}")]].copy()
        sub.columns = [c[: -len(name) - 1] for c in sub.columns]
        rec["ring_headline"][name] = summary(sub)
    rec["ring_headline"]["families"] = p.loc[ring, "family"].value_counts().to_dict()
    rec["seconds"] = round(time.time() - t0, 1)
    (EXP1 / "describe.json").write_text(json.dumps(rec, indent=1) + "\n")
    p[["molecule_key", "family"]].assign(neighbour_class_asof=cls).to_csv(EXP1 / "describe_panel.csv", index=False)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()

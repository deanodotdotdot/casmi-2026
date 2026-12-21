"""Condition-specific MA-0D callback for the standalone nested evaluator.

Only permitted development queries are read. Simulations use the shipped GLACIER
checkpoints on CPU; measured-parent coverage comes exclusively from Reference.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq
import pyarrow as pa

from pipeline.paths import INPUTS, OUT, GLACIER_V2_POS_STORE, GLACIER_V2_NEG_STORE
from pipeline.isomer_rank import parent_shift as PS, seed_parent_grounding as SPG, simulated
from pipeline.results.w15_ma0d_seed_parent.run_grounding_audit import queries, truth_map, load_grounder
from pipeline.results.w15_ma0d_seed_parent.audit_parent_coverage import ALLOWED_DATASETS, load_dev_molecules

PARENT_FEATURE_KEYS = frozenset(PS.SHIFT_EXTRA_FEATURES) | {
    "best_parent_key", "best_parent_smiles", "parent_key", "parent_modcos", "parent_n_matched", "parent_exclusion_hash",
    "selected_parent_key", "selected_parent_adduct", "selected_parent_spectrum_index",
    "has_measured_parent", "parent_grounding_method", "generation_parent_key",
}


class ParentFeatureFactory:
    def __init__(self, *, cross_adduct=False, threads=6):
        import torch
        torch.set_num_threads(threads)
        self.cross_adduct = bool(cross_adduct)
        self.grounder, self.smap = load_grounder()
        self.queries, self.truth = {}, {}
        self.truth_smiles, self.cluster_exclusions = {}, {}
        mols = load_dev_molecules(ALLOWED_DATASETS)
        for ds in ALLOWED_DATASETS:
            mids = mols.loc[mols.dataset == ds, "molecule_id"].astype(str).tolist()
            self.queries.update({(ds, mid): q for mid, q in queries(ds, mids).items()})
            self.truth.update({(ds, mid): k for mid, k in truth_map(ds, mids).items()})
            from pipeline.evaluation import catalog
            ent = catalog.entry(ds)
            answers = pq.read_table(ent["answers"], filters=[("case_id", "in", mids)], columns=["case_id", "answer_smiles"]).to_pylist()
            for answer in answers:
                self.truth_smiles.setdefault((ds, str(answer["case_id"])), []).append(str(answer["answer_smiles"]))
        self.models, self.sims, self.rows = {}, {}, {}
        self.saved_pools = {}
        self.sim_by_smiles, self.sim_smiles_for_key, self.pending = {}, {}, []
        self.stats = dict(callbacks=0, rows=0, sims_computed=0, sims_failed=0, cached_pools=0)
        self.ckpts = {"pos": INPUTS / "glacier/s3_arm3_v2.pt", "neg": INPUTS / "glacier/s3_neg_v2.pt"}
        self.simdir = OUT / "w15_ma0d_seed_parent/shift_simulations"
        self.simdir.mkdir(parents=True, exist_ok=True)
        shas = {pol: hashlib.file_digest(path.open("rb"), "sha256").hexdigest() for pol, path in self.ckpts.items()}
        record = {"checkpoint_sha256": shas, "energy": 35., "instrument": "timsTOF", "top_n": 80, "floor": .002}
        rp = self.simdir / "record.json"
        if rp.exists() and json.loads(rp.read_text()) != record:
            raise ValueError("simulation cache has a different checkpoint or preprocessing contract")
        rp.write_text(json.dumps(record, indent=2) + "\n")
        shards = sorted(self.simdir.glob("part-*.parquet"))
        self.shard_number = len(shards)
        for shard in shards:
            for r in pq.read_table(shard).to_pylist():
                self.sim_by_smiles[(r["smiles"], r["polarity"])] = (np.array(r["mz"]), np.array(r["w"]))
        wanted = set(self.smap.values())
        for ds in ALLOWED_DATASETS:
            mids = mols.loc[mols.dataset == ds, "molecule_id"].astype(str).tolist()
            table = pq.read_table(INPUTS / "track2_reach_v2/score_cache" / f"{ds}_stage2_scores.parquet",
                columns=["smiles"], filters=[("molecule_id", "in", mids)])
            wanted.update(str(s) for s in table["smiles"].to_pylist() if s)
        for pol, directory, adduct in (("pos", GLACIER_V2_POS_STORE / "timsTOF/e35", "[M+H]+"),
                                      ("neg", GLACIER_V2_NEG_STORE / "MH_neg/timsTOF/e35", "[M-H]-")):
            remaining = {s for s in wanted if (s, pol) not in self.sim_by_smiles}
            held = simulated.store_lookup([directory], remaining, glacier_sha256=shas[pol], adduct=adduct,
                energy=35., instrument="timsTOF", require_sha256=True)
            for smi, (mz, intensity) in held.items():
                self.sim_by_smiles[(smi, pol)] = PS.prep_spectrum(mz, intensity, top_n=80, floor=.002)
        print("MA-0D existing simulations loaded", len(self.sim_by_smiles), flush=True)
        feature_path = self.simdir.parent / ("parent_features_cross.parquet" if self.cross_adduct else "parent_features_same.parquet")
        if feature_path.is_file():
            previous = Path(__file__).with_name("parent_feature_record_cross.json" if self.cross_adduct else "parent_feature_record_same.json")
            if previous.is_file():
                expected = json.loads(previous.read_text()).get("parent_features", {}).get("sha256")
                with feature_path.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if expected and actual != expected:
                    raise ValueError("parent feature cache SHA-256 mismatch")
            allowed = set(zip(mols.dataset.astype(str), mols.molecule_id.astype(str)))
            for row in pq.read_table(feature_path).to_pylist():
                if (row["dataset"], row["molecule_id"]) not in allowed:
                    raise PermissionError("parent cache contains a query outside dev04")
                row["best_parent_smiles"] = self.smap.get(str(row.get("selected_parent_key") or ""), "")
                token = row["dataset"], row["molecule_id"], row["pool_id"], row["parent_exclusion_hash"]
                self.saved_pools.setdefault(token, []).append(row)
            print("MA-0D saved parent pools loaded", len(self.saved_pools), flush=True)

    def flush_simulations(self):
        if self.pending:
            dest = self.simdir / f"part-{self.shard_number:06d}.parquet"
            pq.write_table(pa.Table.from_pylist(self.pending), dest)
            self.pending = []
            self.shard_number += 1

    def ensure_sims(self, rows, qlist):
        from pipeline.glacier import timstof as GT
        needed = {}
        for row in rows:
            parent = str(row.get("selected_parent_key") or "")
            if not parent:
                continue
            child, smi = str(row["key"]), str(row["smiles"])
            parent_pol = "neg" if str(row["selected_parent_adduct"]).endswith("-") else "pos"
            for pol in {q["polarity"] for q in qlist} | {parent_pol}:
                needed[(parent, pol)] = self.smap[parent]
                needed[(child, pol)] = smi
        missing = {}
        for kp, smi in needed.items():
            if (smi, kp[1]) in self.sim_by_smiles:
                self.sims[kp] = self.sim_by_smiles[(smi, kp[1])]
            else:
                missing[kp] = smi
        for pol in ("pos", "neg"):
            items = [(kp, smi) for kp, smi in missing.items() if kp[1] == pol]
            if not items:
                continue
            if pol not in self.models:
                self.models[pol] = GT.load_checkpoint(self.ckpts[pol], device="cpu")
            adduct = "[M-H]-" if pol == "neg" else "[M+H]+"
            for start in range(0, len(items), 32):
                chunk = items[start:start+32]
                try:
                    result = GT.simulate_timstof(self.models[pol], [s for _, s in chunk], [35.] * len(chunk),
                        adduct=adduct, instrument="timsTOF", batch_size=len(chunk), device="cpu")
                except Exception:
                    result = []
                    for _, smi in chunk:
                        try:
                            result.append(GT.simulate_timstof(self.models[pol], [smi], [35.], adduct=adduct,
                                instrument="timsTOF", batch_size=1, device="cpu")[0])
                        except Exception:
                            result.append(None)
                for (kp, smi), sim in zip(chunk, result):
                    self.stats["sims_computed"] += 1
                    if sim is None or not len(sim.mz):
                        self.stats["sims_failed"] += 1
                        self.sims[kp] = (np.zeros(0), np.zeros(0))
                    else:
                        self.sims[kp] = PS.prep_spectrum(sim.mz, sim.intensity, top_n=80, floor=.002)
                    self.sim_by_smiles[(smi, kp[1])] = self.sims[kp]
                    self.pending.append(dict(smiles=smi, polarity=kp[1], mz=self.sims[kp][0].tolist(), w=self.sims[kp][1].tolist()))
                    if len(self.pending) >= 1000:
                        self.flush_simulations()

    def __call__(self, rows, *, dataset, molecule_id, context, parent_exclusions):
        self.stats["callbacks"] += 1
        self.stats["rows"] += len(rows)
        pair = (dataset, molecule_id)
        qlist = self.queries.get(pair, ())
        # All accepted answer identities stay out of parent retrieval, even for
        # in-DB control conditions. This also removes the query's own references.
        local = (frozenset(parent_exclusions) - self.grounder.e180_keys) | self.truth.get(pair, set())
        tau = .65 if "cluster_out_065" in context else .72 if ("cluster_out_072" in context or "Class3B_cluster" in context) else None
        if tau is not None:
            from rdkit import Chem, DataStructs
            cluster_token = (pair, tau)
            if cluster_token not in self.cluster_exclusions:
                excluded = set()
                for smi in self.truth_smiles.get(pair, ()):
                    mol = Chem.MolFromSmiles(smi)
                    if mol is not None:
                        sims = DataStructs.BulkTanimotoSimilarity(self.grounder.fpgen.GetFingerprint(mol), self.grounder.fps)
                        excluded.update(k for k, s in zip(self.grounder.keys, sims) if s >= tau)
                self.cluster_exclusions[cluster_token] = frozenset(excluded)
            local = local | self.cluster_exclusions[cluster_token]
        token = (pair, frozenset(local), tuple((str(r["key"]), str(r.get("smiles")), str(r.get("best_parent_key"))) for r in rows))
        if token in self.rows:
            self.stats["cached_pools"] += 1
            saved = self.rows[token]
            return [{**r, **s} for r, s in zip(rows, saved)]
        pool_id = hashlib.sha256(json.dumps(token[2], separators=(",", ":")).encode()).hexdigest()
        old = getattr(self, "saved_pools", {}).get((*pair, pool_id, SPG.condition_exclusion_hash(local, self.grounder.e180_keys)))
        if old is not None:
            if len(old) != len(rows) or any((str(r["key"]), str(r["smiles"])) != (s["key"], s["smiles"]) for r, s in zip(rows, old)):
                raise ValueError("parent cache pool coordinates do not match")
            updates = []
            for row in old:
                selected = str(row.get("selected_parent_key") or "")
                if selected:
                    si = int(row["selected_parent_spectrum_index"])
                    ref = self.grounder.ref
                    if si < 0 or si >= ref.n:
                        raise ValueError("parent cache contains an invalid spectrum index")
                    actual = ref.keys[int(ref.spectrum_key[si])]
                    actual = actual.decode() if isinstance(actual, bytes) else str(actual)
                    if (selected in local or selected in self.grounder.e180_keys or selected == row["key"] or actual != selected
                            or ref.adducts[int(ref.spectrum_adduct[si])] != row["selected_parent_adduct"]):
                        raise ValueError("parent cache contains stale or excluded measured evidence")
                updates.append({k: v for k, v in row.items() if k in PARENT_FEATURE_KEYS})
            self.rows[token] = updates
            self.stats["cached_pools"] += 1
            return [{**r, **s} for r, s in zip(rows, updates)]
        grounded = [self.grounder.ground(r, qlist, excluded_keys=local, cross_adduct=self.cross_adduct) for r in rows]
        self.ensure_sims(grounded, qlist)
        PS.attach_live_shift_features({molecule_id: grounded}, {molecule_id: qlist}, self.grounder.ref, self.smap,
            parent_grounding=True, cross_adduct=self.cross_adduct, precomputed_sims=self.sims,
            simulate_missing=False, excluded_keys_by_mid={molecule_id: set(local)}, e180_keys=self.grounder.e180_keys,
            top_k_sim=len(grounded), device="cpu")
        self.rows[token] = [{k: r[k] for k in PARENT_FEATURE_KEYS if k in r} for r in grounded]
        if self.stats["callbacks"] % 100 == 0:
            print("MA-0D parent feature factory", self.stats, flush=True)
        return grounded

    def write_record(self, path):
        self.flush_simulations()
        cache_path = self.simdir.parent / ("parent_features_cross.parquet" if self.cross_adduct else "parent_features_same.parquet")
        writer, buffer, row_count = None, [], 0
        rebuilt = {(*token[0], hashlib.sha256(json.dumps(token[2], separators=(",", ":")).encode()).hexdigest(),
                    saved[0]["parent_exclusion_hash"]) for token, saved in self.rows.items() if saved}
        try:
            for token, saved in getattr(self, "saved_pools", {}).items():
                if token not in rebuilt:
                    table = pa.Table.from_pylist(saved)
                    if writer is None:
                        writer = pq.ParquetWriter(cache_path, table.schema)
                    writer.write_table(table.select(writer.schema.names).cast(writer.schema))
                    row_count += len(saved)
            for token, saved in self.rows.items():
                pair, _excluded, coordinates = token
                pool_id = hashlib.sha256(json.dumps(coordinates, separators=(",", ":")).encode()).hexdigest()
                for coordinate, features in zip(coordinates, saved):
                    buffer.append({"dataset": pair[0], "molecule_id": pair[1], "key": coordinate[0],
                        "smiles": coordinate[1], "pool_id": pool_id, **features})
                    if len(buffer) >= 10000:
                        table = pa.Table.from_pylist(buffer)
                        if writer is None:
                            writer = pq.ParquetWriter(cache_path, table.schema)
                        writer.write_table(table.select(writer.schema.names).cast(writer.schema))
                        row_count += len(buffer)
                        buffer = []
            if buffer:
                table = pa.Table.from_pylist(buffer)
                if writer is None:
                    writer = pq.ParquetWriter(cache_path, table.schema)
                writer.write_table(table.select(writer.schema.names).cast(writer.schema))
                row_count += len(buffer)
        finally:
            if writer:
                writer.close()
        artifact = {"path": str(cache_path), "rows": row_count}
        if cache_path.is_file():
            with cache_path.open("rb") as stream:
                artifact.update(bytes=cache_path.stat().st_size, sha256=hashlib.file_digest(stream, "sha256").hexdigest())
        from pipeline.results.w15_ma0d_seed_parent import strict_io
        Path(path).write_text(json.dumps({**self.stats, "cross_adduct": self.cross_adduct, "parent_features": artifact,
            **strict_io.lock_receipt()}, indent=2) + "\n")

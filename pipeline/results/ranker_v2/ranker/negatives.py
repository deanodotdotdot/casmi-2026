"""Pool-window isomers as hard negatives (docs/rankers/class2_ranker.md, decision D), and the pool itself.

`load_pool` reads the rows of the requested tiers from build/pool/pool.parquet (93 M rows) in row-group batches and
caches them (tier A: 1.14 M rows) under build/ranker/pool_<tiers>.parquet; everything downstream reads the cache.
`Windows` holds, for a list of query masses, the pool rows within `ppm` of each (searchsorted on the mass-sorted
pool) as ragged arrays, with flags for the molecule's own row, the benchmark's keys and library membership (a key of
the cleaned table), so that negative sampling can leave the first two out while validation ranks the full window. The
benchmark's keys include their pool aliases (negative_exclusions).
`Curriculum` yields K negatives per positive only during the final share of training steps: half of them (
`library_share`) uniformly from the window's library molecules and half from its other molecules, each half falling
back to the other when it runs short. Every positive is a library molecule while only about a quarter of a window
is, so negatives drawn uniformly from the window would let the model lower the loss by scoring "library-like"
structures high, and the benchmark, whose every answer is a library molecule, would reward it (ranker/README.md,
"What the benchmark can and cannot say about class 2").

Tier-B hard negatives (docs/rankers/ranker_tierb_negatives.md, `final30B`): `TierBSampler` holds the pool's tier-B rows (92 M
of its 93 M, the rest of PubChem) as Arrow arrays sorted by mass and draws, per positive, up to `round(K x share)`
of them uniformly from its ppm window; `TierBFingerprints` fingerprints the drawn rows on the fly in a process pool
with a cache keyed by molecule key. The curriculum draws the rest of the K from the tier-A window as before
(`Curriculum.sample` with per-molecule K), so a window without tier-B rows hands its share back to tier A.
"""
from __future__ import annotations

import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from ranker import BUILD, POOL
from ranker.structures import FP_BITS, FingerprintSet, ensure_fingerprints, fingerprint

PPM = 5.0
POOL_COLUMNS = ["molecule_key", "smiles", "exact_mass"]
ALIAS_FILE = "exclude_alias_keys.txt"  # beside exclude_keys.txt: the benchmark answers' pool aliases (benchmark/aliases.py)


def negative_exclusions(exclude_path) -> set[str]:
    """The pool keys never drawn as negatives: the benchmark's keys (`exclude_path`, benchmark/frozen/exclude_keys.txt)
    and, from the file beside it (ALIAS_FILE), their aliases, the pool rows of the same metric key under other keys
    (results/benchmark/hygiene/README.md, F1). A copy of the frozen directory without the alias file excludes the keys
    alone."""
    keys = {line.strip() for line in open(exclude_path) if line.strip()}
    alias = Path(exclude_path).with_name(ALIAS_FILE)
    if alias.exists():
        keys |= {line.strip() for line in alias.read_text().splitlines() if line.strip()}
    return keys


def load_pool(path=POOL, tiers: str = "A", cache_dir=BUILD, log=print) -> pa.Table:
    """The pool rows of `tiers` (molecule_key, smiles, exact_mass) sorted by mass, from the cache when present."""
    cache = Path(cache_dir) / f"pool_{tiers}.parquet"
    if cache.exists():
        return pq.read_table(cache)
    t0 = time.time()
    f = pq.ParquetFile(path)
    has_tier = "tier" in f.schema_arrow.names
    parts = []
    for i in range(f.num_row_groups):
        rg = f.read_row_group(i, columns=POOL_COLUMNS + (["tier"] if has_tier else []))
        if has_tier:
            rg = rg.filter(pc.is_in(rg.column("tier"), value_set=pa.array(list(tiers), pa.string()))).drop_columns(["tier"])
        parts.append(rg)
    t = pa.concat_tables(parts)
    t = t.take(pc.sort_indices(t, sort_keys=[("exact_mass", "ascending")]))
    t = pa.table({"molecule_key": pc.cast(t.column("molecule_key"), pa.string()), "smiles": pc.cast(t.column("smiles"), pa.string()), "exact_mass": t.column("exact_mass")})
    cache.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, cache, compression="zstd")
    log(f"pool tiers {tiers}: {t.num_rows:,} rows cached to {cache} ({time.time() - t0:.0f} s)")
    return t


class PoolArrays:
    """The cached pool as arrays: masses (sorted), keys, smiles, and a key -> row index."""

    def __init__(self, table: pa.Table):
        self.mass = table.column("exact_mass").to_numpy().astype(np.float64)
        self.keys = np.array(table.column("molecule_key").to_pylist(), dtype=object)
        self.smiles = table.column("smiles").to_pylist()
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.n = len(self.mass)

    def window_bounds(self, masses: np.ndarray, ppm: float = PPM) -> tuple[np.ndarray, np.ndarray]:
        masses = np.asarray(masses, dtype=np.float64)
        return np.searchsorted(self.mass, masses * (1 - ppm * 1e-6)), np.searchsorted(self.mass, masses * (1 + ppm * 1e-6))


class Windows:
    """Ragged pool-row windows for a list of query molecules."""

    def __init__(self, offsets: np.ndarray, rows: np.ndarray, is_self: np.ndarray, is_benchmark: np.ndarray, is_library: np.ndarray | None = None):
        self.offsets, self.rows, self.is_self, self.is_benchmark = offsets.astype(np.int64), rows.astype(np.int64), is_self, is_benchmark
        self.is_library = np.zeros(len(self.rows), bool) if is_library is None else np.asarray(is_library, bool)
        self.n = len(offsets) - 1

    def __len__(self) -> int:
        return self.n

    def sizes(self) -> np.ndarray:
        return np.diff(self.offsets)

    def rows_of(self, i: int) -> np.ndarray:
        return self.rows[self.offsets[i]:self.offsets[i + 1]]

    def flags_of(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.is_self[a:b], self.is_benchmark[a:b]

    def negatives_of(self, i: int) -> np.ndarray:
        """The window minus the molecule's own row and the benchmark's keys."""
        s, b = self.flags_of(i)
        return self.rows_of(i)[~s & ~b]

    def negatives_split(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """(the negatives that are library molecules, the others)."""
        s, b = self.flags_of(i)
        keep = ~s & ~b
        lib = self.is_library[self.offsets[i]:self.offsets[i + 1]]
        rows = self.rows_of(i)
        return rows[keep & lib], rows[keep & ~lib]

    def all_rows(self) -> np.ndarray:
        return np.unique(self.rows)

    def subset(self, keep: np.ndarray) -> "Windows":
        """The same molecules' windows with only the rows where `keep` (one flag per row) is true; empty windows stay."""
        kept_before = np.concatenate([[0], np.cumsum(keep, dtype=np.int64)])
        return Windows(kept_before[self.offsets], self.rows[keep], self.is_self[keep], self.is_benchmark[keep], self.is_library[keep])

    @classmethod
    def build(cls, pool: PoolArrays, masses: np.ndarray, keys: list[str], benchmark_keys: set, ppm: float = PPM,
              library_keys: set | None = None, strict_exclude_14: bool = False) -> "Windows":
        lo, hi = pool.window_bounds(masses, ppm)
        sizes = hi - lo
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        rows = np.repeat(lo - offsets[:-1], sizes) + np.arange(offsets[-1])
        owner = np.repeat(np.arange(len(masses)), sizes)
        own_keys = np.array(keys, dtype=object)
        is_self = pool.keys[rows] == own_keys[owner]
        if benchmark_keys:
            if strict_exclude_14:
                bench14 = {k[:14] for k in benchmark_keys}
                bench = np.fromiter((k in benchmark_keys or k[:14] in bench14 for k in pool.keys), bool, pool.n)
            else:
                bench = np.fromiter((k in benchmark_keys for k in pool.keys), bool, pool.n)
        else:
            bench = np.zeros(pool.n, bool)
        lib = np.fromiter((k in library_keys for k in pool.keys), bool, pool.n) if library_keys else np.zeros(pool.n, bool)
        return cls(offsets, rows, is_self, bench[rows], lib[rows])


class Curriculum:
    """K negatives per positive from the pool window, active during the final `final_share` of training steps;
    `library_share` of the K come from the window's library molecules, the rest from its other molecules, each half
    falling back to the other when it runs short."""

    def __init__(self, k: int = 16, final_share: float = 0.1, total_steps: int = 1, library_share: float = 0.5):
        self.k, self.final_share, self.total_steps, self.library_share = k, final_share, total_steps, float(library_share)
        self.start_step = int(round(total_steps * (1 - final_share)))

    def active(self, step: int) -> bool:
        return self.k > 0 and step >= self.start_step

    def pending(self, steps_done: int) -> bool:
        """True while the curriculum is on but none of its steps has run yet; early stopping waits for it, or a run
        that plateaus before the final share would never see a hard negative (E2 silently equal to E1)."""
        return self.k > 0 and steps_done <= self.start_step

    def split_counts(self, n_library: int, n_other: int, k: int | None = None) -> tuple[int, int]:
        """(from the library half, from the other half): `library_share` of K (or of `k`, when given) from the library
        molecules and the rest from the others; a half that runs short hands its shortfall to the other half."""
        k = self.k if k is None else int(k)
        want_lib = int(round(k * self.library_share))
        take_lib = min(want_lib, n_library)
        take_other = min(k - take_lib, n_other)
        take_lib = min(k - take_other, n_library)
        return take_lib, take_other

    def sample(self, windows: Windows, molecules, rng: np.random.Generator, pool_keys=None, batch_keys=frozenset(), ks=None) -> np.ndarray:
        """Up to K pool rows per molecule (or `ks[i]` for the i-th molecule, when given: what the tier-B draw left of
        the K), uniformly without replacement from each half of its negatives (`split_counts`); the union, unique.
        Rows whose key is in `batch_keys` (the batch's own molecules) are left out: the union is shared by every
        spectrum of the batch, so such a row would put a spectrum's own structure among its negatives."""
        picked = []
        for i, m in enumerate(molecules):
            k = None if ks is None else int(ks[i])
            if k == 0:
                continue
            halves = list(windows.negatives_split(int(m)))
            if batch_keys:
                halves = [h[np.fromiter((pool_keys[r] not in batch_keys for r in h), bool, len(h))] if len(h) else h for h in halves]
            take = self.split_counts(len(halves[0]), len(halves[1]), k)
            for rows, n in zip(halves, take):
                if n:
                    picked.append(rows if n >= len(rows) else rng.choice(rows, n, replace=False))
        return np.unique(np.concatenate(picked)) if picked else np.zeros(0, np.int64)


class TierBSampler:
    """The pool's tier-B rows as arrays sorted by mass: the keys and SMILES as Arrow arrays (one chunk each, so a
    `take` of a few thousand rows costs a millisecond rather than the 0.6 s an 89-chunk array costs), the masses as
    float64, and a flag per row for the benchmark's keys. `sample` draws, per positive, up to `n` rows uniformly
    without replacement from its ppm window (the searchsorted arithmetic of PoolArrays.window_bounds), leaving out
    the benchmark's keys and the batch's own keys as the tier-A draw does."""

    def __init__(self, keys: pa.Array, smiles: pa.Array, mass: np.ndarray, benchmark_keys=frozenset()):
        mass = np.asarray(mass, dtype=np.float64)
        if len(mass) > 1 and (np.diff(mass) < 0).any():
            order = pa.array(np.argsort(mass, kind="stable"))
            keys, smiles, mass = keys.take(order), smiles.take(order), mass[order.to_numpy()]
        self.keys, self.smiles, self.mass = keys, smiles, mass
        self.n = len(self.mass)
        bench = sorted(benchmark_keys or ())
        self.is_benchmark = (pc.is_in(keys, value_set=pa.array(bench, keys.type)).to_numpy(zero_copy_only=False).astype(bool) if bench and self.n
                             else np.zeros(self.n, bool))

    @classmethod
    def load(cls, path=POOL, benchmark_keys=frozenset(), log=print) -> "TierBSampler":
        """The tier-B rows of the pool file at `path`, read row group by row group (four columns)."""
        t0 = time.time()
        f = pq.ParquetFile(path)
        if "tier" not in f.schema_arrow.names:
            raise ValueError(f"{path} has no tier column: tier-B negatives need the tiered pool")
        keys, smiles, mass = [], [], []
        for i in range(f.num_row_groups):
            rg = f.read_row_group(i, columns=POOL_COLUMNS + ["tier"])
            rg = rg.filter(pc.equal(rg.column("tier"), "B"))
            keys.extend(rg.column("molecule_key").chunks)
            smiles.extend(rg.column("smiles").chunks)
            mass.append(rg.column("exact_mass").to_numpy())
        key_arr = pa.chunked_array(keys, f.schema_arrow.field("molecule_key").type).combine_chunks()
        del keys
        smiles_arr = pa.chunked_array(smiles, f.schema_arrow.field("smiles").type).combine_chunks()
        del smiles
        out = cls(key_arr, smiles_arr, np.concatenate(mass) if mass else np.zeros(0), benchmark_keys)
        if log:
            log(f"tier-B sampler: {out.n:,} tier-B rows from {Path(path).name} ({(out.keys.nbytes + out.smiles.nbytes + out.mass.nbytes) / 1e9:.1f} GB), "
                f"{int(out.is_benchmark.sum()):,} with a benchmark key ({time.time() - t0:.0f} s)")
        return out

    def window_bounds(self, masses, ppm: float = PPM) -> tuple[np.ndarray, np.ndarray]:
        masses = np.asarray(masses, dtype=np.float64)
        return np.searchsorted(self.mass, masses * (1 - ppm * 1e-6)), np.searchsorted(self.mass, masses * (1 + ppm * 1e-6))

    def keys_at(self, rows) -> list[str]:
        return self.keys.take(pa.array(np.asarray(rows, dtype=np.int64))).to_pylist()

    def smiles_at(self, rows) -> list[str]:
        return self.smiles.take(pa.array(np.asarray(rows, dtype=np.int64))).to_pylist()

    def excluded(self, rows: np.ndarray, batch_keys=frozenset()) -> np.ndarray:
        """Whether each row holds a benchmark key or one of `batch_keys`."""
        bad = self.is_benchmark[rows]
        if batch_keys and len(rows):
            bad = bad | np.fromiter((k in batch_keys for k in self.keys_at(rows)), bool, len(rows))
        return bad

    def sample(self, masses, n: int, rng: np.random.Generator, batch_keys=frozenset(), ppm: float = PPM) -> tuple[list[np.ndarray], dict]:
        """Up to `n` tier-B rows per mass, uniformly without replacement from its window, never a benchmark key or one
        of `batch_keys`: the window's rows are taken in a random order and the first `n` that pass are kept (the first
        `n` of the order are drawn at once; only when one of them is excluded is the whole window ordered, which keeps
        the draw uniform over the rows that pass). Returns one array of rows per mass and the counts: molecules, rows
        drawn, windows without a tier-B row, windows with tier-B rows that gave fewer than `n` (`short`: too small, or
        rows excluded), rows excluded."""
        lo, hi = self.window_bounds(masses, ppm)
        sizes = hi - lo
        empty = np.zeros(0, np.int64)
        first = [int(a) + rng.choice(int(s), min(int(s), n), replace=False).astype(np.int64) if s and n > 0 else empty for a, s in zip(lo, sizes)]
        flat = np.concatenate(first) if first else empty
        bad = self.excluded(flat, batch_keys)
        out, pos, excluded, short = [], 0, 0, 0
        for i, rows in enumerate(first):
            b = bad[pos:pos + len(rows)]
            pos += len(rows)
            if b.any():
                excluded += int(b.sum())
                if len(rows) < sizes[i]:
                    rows = int(lo[i]) + rng.permutation(int(sizes[i])).astype(np.int64)
                    b = self.excluded(rows, batch_keys)
                rows = rows[~b][:n]
            short += int(sizes[i] > 0 and len(rows) < n)
            out.append(rows)
        counts = {"molecules": len(out), "drawn": int(sum(len(r) for r in out)), "windows_without_tier_b": int((sizes == 0).sum()) if n > 0 else 0,
                  "short": short, "excluded": excluded}
        return out, counts


def draw_negatives(curriculum: Curriculum, windows: Windows, molecules, rng: np.random.Generator, pool_keys=None, batch_keys=frozenset(),
                   tier_b: TierBSampler | None = None, masses=None, n_tier_b: int = 0, ppm: float = PPM) -> tuple[np.ndarray, np.ndarray, dict | None]:
    """A curriculum step's negatives for a batch: (tier-A pool rows, tier-B rows, the tier-B counts). With `tier_b`,
    up to `n_tier_b` tier-B rows per molecule are drawn first from the window around its mass (`masses`, one per
    molecule), and the tier-A draw takes the rest of the K (what a window lacks in tier B comes back to tier A);
    without it, the tier-A draw alone, exactly as before. Both row sets are unique."""
    if tier_b is None or n_tier_b <= 0:
        return curriculum.sample(windows, molecules, rng, pool_keys, batch_keys), np.zeros(0, np.int64), None
    drawn, counts = tier_b.sample(masses, n_tier_b, rng, batch_keys, ppm)
    ks = curriculum.k - np.fromiter((len(r) for r in drawn), np.int64, len(drawn))
    b_rows = np.unique(np.concatenate(drawn)) if drawn else np.zeros(0, np.int64)
    return curriculum.sample(windows, molecules, rng, pool_keys, batch_keys, ks), b_rows, counts


class TierBFingerprints:
    """Fingerprints of drawn tier-B rows (ranker.structures.fingerprint, densified with log1p counts as
    FingerprintSet.dense_rows), computed on the fly by `processes` spawned workers (inline when 1, or for fewer than
    64 SMILES) and cached by molecule key; a SMILES RDKit cannot parse is cached as None and leaves the negatives.
    `counts` holds the rows asked for, the cache hits, the fingerprints computed, the parse failures and the seconds
    since the last reset."""

    def __init__(self, sampler: TierBSampler, processes: int = 12):
        self.sampler, self.processes = sampler, int(processes)
        self.cache: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
        self._pool = None
        self.counts = self._zero()

    @staticmethod
    def _zero() -> dict:
        return {"rows": 0, "hits": 0, "computed": 0, "failures": 0, "seconds": 0.0}

    def reset_counts(self) -> dict:
        """The counts since the last reset (with the hit rate and the cache's size), and a fresh start."""
        c, self.counts = self.counts, self._zero()
        return {**c, "seconds": round(c["seconds"], 2), "hit_rate": c["hits"] / c["rows"] if c["rows"] else 0.0, "cache_size": len(self.cache)}

    def _map(self, smiles: list[str]) -> list:
        if self.processes <= 1 or len(smiles) < 64:
            return [fingerprint(s) for s in smiles]
        if self._pool is None:
            self._pool = get_context("spawn").Pool(self.processes)
        return self._pool.map(fingerprint, smiles, chunksize=max(1, len(smiles) // (4 * self.processes)))

    def features(self, rows) -> torch.Tensor:
        """(m, FP_BITS) float32 for the given unique tier-B rows that parse, in their order."""
        t0 = time.time()
        rows = np.asarray(rows, dtype=np.int64)
        keys = self.sampler.keys_at(rows)
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        if todo:
            fps = self._map(self.sampler.smiles_at(rows[todo]))
            for i, fp in zip(todo, fps):
                self.cache[keys[i]] = fp
            self.counts["failures"] += sum(fp is None for fp in fps)
        ok = [fp for fp in (self.cache[k] for k in keys) if fp is not None]
        out = np.zeros((len(ok), FP_BITS), np.float32)
        for r, (idx, cnt) in enumerate(ok):
            out[r, idx.astype(np.int64)] = np.log1p(cnt.astype(np.float32))
        self.counts["rows"] += len(keys)
        self.counts["hits"] += len(keys) - len(todo)
        self.counts["computed"] += len(todo)
        self.counts["seconds"] += time.time() - t0
        return torch.from_numpy(out)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None


class ExactFormulaSampler:
    """Exact same-formula constitutional isomer hard-negative sampler (Experiment 2b).

    Holds a compact exact-formula negative table `(formula_key, molecule_key, inchikey14, smiles, annotated, in_library)`
    grouped into three CSR buckets per formula (`lib`, `ann_nonlib`, `pub`) with unified zero-duplication fingerprint
    lookup across `library_fps`, `pool_fps`, and an incremental `exact_formula.parquet` fingerprint cache for newly seen
    PubChem-only structures.

    During curriculum steps, draws up to `K` exact-formula constitutional isomers per positive:
      - `want_pub = round(K * pubchem_share)` from exact-formula PubChem-only isomers (capped at `want_pub` so rare
        annotated formulas never flip to >50% PubChem-only negatives),
      - `K - got_pub` from exact-formula annotated isomers, respecting `library_share` (`0.5` for library batches,
        `0.0` for simulated batches so library membership cannot leak as a shortcut).
      - Any remaining shortfall `rem_k` is returned so the caller falls back cleanly to the `5 ppm` `pool_A` window.
    Never draws a positive's own `molecule_key` or `inchikey14` (across the whole batch) or any excluded benchmark key.
    """

    def __init__(
        self,
        keys: list[str],
        ik14s: list[str],
        mol_fidx: np.ndarray,
        mol_ik14: list[str],
        lib_off: np.ndarray,
        lib_rows: np.ndarray,
        ann_off: np.ndarray,
        ann_rows: np.ndarray,
        pub_off: np.ndarray,
        pub_rows: np.ndarray,
        fp_src: np.ndarray,
        fp_pos: np.ndarray,
        fp_sets: tuple[FingerprintSet, FingerprintSet, FingerprintSet],
        summary_dict: dict,
    ):
        self.keys = keys
        self.keys14 = [k[:14] for k in keys]
        self.ik14s = [ik[:14] for ik in ik14s]
        self.mol_fidx = mol_fidx.astype(np.int32, copy=False)
        self.mol_ik14 = [ik[:14] for ik in mol_ik14]
        self.lib_off, self.lib_rows = lib_off, lib_rows
        self.ann_off, self.ann_rows = ann_off, ann_rows
        self.pub_off, self.pub_rows = pub_off, pub_rows
        self.fp_src = fp_src.astype(np.int8, copy=False)
        self.fp_pos = fp_pos.astype(np.int32, copy=False)
        self.fp_sets = fp_sets
        self._summary = summary_dict
        self.n = len(keys)

    def summary(self) -> dict:
        return dict(self._summary)

    @classmethod
    def load(
        cls,
        negatives_path,
        train_formulas_path,
        train_keys: list[str],
        library_fps: FingerprintSet,
        pool_fps: FingerprintSet,
        benchmark_keys: set[str],
        fingerprints_dir,
        processes: int = 8,
        smoke: bool = False,
        log=print,
        val_keys: set[str] | None = None,
    ) -> "ExactFormulaSampler":
        t0 = time.time()
        neg_p = Path(negatives_path)
        tmf_p = Path(train_formulas_path) if train_formulas_path else neg_p.with_name("train_molecule_formulas.parquet")
        if not neg_p.is_file():
            raise FileNotFoundError(f"missing exact-formula negatives table: {neg_p}")
        if not tmf_p.is_file():
            raise FileNotFoundError(f"missing train molecule formulas table: {tmf_p}")

        # 1. Map training molecules -> (formula_key, inchikey14)
        tmf = pq.read_table(tmf_p, columns=["molecule_key", "formula_key", "inchikey14"])
        tmf_map = dict(
            zip(
                tmf.column("molecule_key").to_pylist(),
                zip(tmf.column("formula_key").to_numpy(zero_copy_only=False).tolist(), tmf.column("inchikey14").to_pylist()),
            )
        )
        mol_fk = np.zeros(len(train_keys), dtype=np.uint64)
        mol_ik14: list[str] = [""] * len(train_keys)
        for i, k in enumerate(train_keys):
            v = tmf_map.get(k)
            if v is not None:
                mol_fk[i] = int(v[0])
                mol_ik14[i] = str(v[1] or "")[:14]
        used_fks = set(int(x) for x in np.unique(mol_fk) if x > 0)

        # 2. Load exact-formula negatives table and filter to formulas used by train_keys (instant for --smoke!)
        tbl = pq.read_table(neg_p, columns=["formula_key", "molecule_key", "inchikey14", "smiles", "annotated", "in_library"])
        fk_all = tbl.column("formula_key").to_numpy(zero_copy_only=False)
        if smoke or len(used_fks) < len(np.unique(fk_all)):
            keep_mask = np.fromiter((int(f) in used_fks for f in fk_all), dtype=bool, count=len(fk_all))
            tbl = tbl.filter(pa.array(keep_mask))
            fk_all = tbl.column("formula_key").to_numpy(zero_copy_only=False)

        keys_all = tbl.column("molecule_key").to_pylist()
        ik_all = tbl.column("inchikey14").to_pylist()
        smi_all = tbl.column("smiles").to_pylist()
        ann_all = tbl.column("annotated").to_numpy(zero_copy_only=False).astype(bool)
        lib_all = tbl.column("in_library").to_numpy(zero_copy_only=False).astype(bool)

        # 3. Runtime zero-leakage assertion against benchmark_keys (and optional val_keys)
        bench14 = {k[:14] for k in benchmark_keys}
        leak_k = sum(1 for k in keys_all if k in benchmark_keys or k[:14] in bench14)
        leak_ik = sum(1 for ik in ik_all if ik and ik[:14] in bench14)
        if leak_k or leak_ik:
            raise RuntimeError(f"exact-formula negatives failed runtime leakage check: leak_key={leak_k}, leak_ik14={leak_ik}")
        if val_keys:
            val14 = {k[:14] for k in val_keys}
            vleak_k = sum(1 for k in keys_all if k in val_keys or k[:14] in val14)
            vleak_ik = sum(1 for ik in ik_all if ik and ik[:14] in val14)
            if vleak_k or vleak_ik:
                raise RuntimeError(f"exact-formula negatives contain validation targets: val_key={vleak_k}, val_ik14={vleak_ik}")

        # 4. Resolve fingerprints: reuse library_fps and pool_fps first, compute only missing keys once!
        lib_idx = library_fps.index
        pool_idx = pool_fps.index
        missing: dict[str, str] = {}
        for k, s in zip(keys_all, smi_all):
            if k not in lib_idx and k not in pool_idx and k not in missing:
                missing[k] = s
        fp_file = Path(fingerprints_dir) / ("exact_formula_smoke.parquet" if smoke else "exact_formula.parquet")
        if missing:
            exact_fps = ensure_fingerprints(fp_file, list(missing.keys()), list(missing.values()), processes, log)
        else:
            exact_fps = FingerprintSet.empty()
        exact_idx = exact_fps.index

        # Filter to rows that have a valid fingerprint in one of the 3 sets
        keep_idx: list[int] = []
        fp_src_list: list[int] = []
        fp_pos_list: list[int] = []
        for i, k in enumerate(keys_all):
            p = lib_idx.get(k)
            if p is not None:
                keep_idx.append(i); fp_src_list.append(0); fp_pos_list.append(p)
                continue
            p = pool_idx.get(k)
            if p is not None:
                keep_idx.append(i); fp_src_list.append(1); fp_pos_list.append(p)
                continue
            p = exact_idx.get(k)
            if p is not None:
                keep_idx.append(i); fp_src_list.append(2); fp_pos_list.append(p)
                continue

        dropped_fp = len(keys_all) - len(keep_idx)
        keep_arr = np.array(keep_idx, dtype=np.int64)
        fk_kept = fk_all[keep_arr]
        keys_kept = [keys_all[i] for i in keep_idx]
        ik_kept = [ik_all[i] for i in keep_idx]
        ann_kept = ann_all[keep_arr]
        lib_kept = lib_all[keep_arr]
        fp_src = np.array(fp_src_list, dtype=np.int8)
        fp_pos = np.array(fp_pos_list, dtype=np.int32)

        # 5. Build compact CSR buckets per formula_key
        uniq_fks = np.unique(fk_kept)
        fidx_of_row = np.searchsorted(uniq_fks, fk_kept).astype(np.int32)
        n_f = len(uniq_fks)

        def _csr(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            rows = np.flatnonzero(mask).astype(np.int32)
            if len(rows) == 0:
                return np.zeros(n_f + 1, dtype=np.int64), np.zeros(0, dtype=np.int32)
            fi = fidx_of_row[rows]
            order = np.argsort(fi, kind="stable")
            rows = rows[order]
            counts = np.bincount(fi, minlength=n_f)
            off = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
            return off, rows

        lib_off, lib_rows = _csr(lib_kept)
        ann_off, ann_rows = _csr(ann_kept & ~lib_kept)
        pub_off, pub_rows = _csr(~ann_kept)

        # Map each training molecule -> formula index (-1 if absent)
        if n_f > 0:
            pos = np.searchsorted(uniq_fks, mol_fk)
            found = (mol_fk > 0) & (pos < n_f) & (uniq_fks[np.minimum(pos, n_f - 1)] == mol_fk)
            mol_fidx = np.where(found, pos, -1).astype(np.int32)
        else:
            mol_fidx = np.full(len(train_keys), -1, dtype=np.int32)

        n_matched = int((mol_fidx >= 0).sum())
        summary = {
            "rows": int(len(keys_kept)),
            "formulas": int(n_f),
            "in_library_rows": int(len(lib_rows)),
            "annotated_nonlib_rows": int(len(ann_rows)),
            "pubchem_only_rows": int(len(pub_rows)),
            "dropped_no_fingerprint": int(dropped_fp),
            "new_fingerprints_cached": int(len(exact_fps)),
            "train_molecules_matched": n_matched,
            "train_molecules_total": int(len(train_keys)),
            "train_molecules_matched_share": round(n_matched / max(len(train_keys), 1), 4),
            "runtime_leakage_keys": 0,
            "runtime_leakage_ik14": 0,
            "load_s": round(time.time() - t0, 1),
        }
        log(
            f"exact-formula negatives: {summary['rows']:,} rows across {n_f:,} formulas "
            f"({summary['in_library_rows']:,} lib, {summary['annotated_nonlib_rows']:,} ann-nonlib, {summary['pubchem_only_rows']:,} pubchem-only; "
            f"{summary['new_fingerprints_cached']:,} newly cached fps, {dropped_fp} dropped); "
            f"matched {n_matched:,}/{len(train_keys):,} ({summary['train_molecules_matched_share']:.1%}) train molecules ({summary['load_s']} s)"
        )
        return cls(
            keys_kept, ik_kept, mol_fidx, mol_ik14,
            lib_off, lib_rows, ann_off, ann_rows, pub_off, pub_rows,
            fp_src, fp_pos, (library_fps, pool_fps, exact_fps), summary,
        )

    def _filter_excluded(self, rows: np.ndarray, batch_excluded: set[str]) -> np.ndarray:
        if len(rows) == 0 or not batch_excluded:
            return rows
        keys14 = self.keys14
        ik14s = self.ik14s
        keep = [r for r in rows.tolist() if keys14[r] not in batch_excluded and (not ik14s[r] or ik14s[r] not in batch_excluded)]
        return np.array(keep, dtype=np.int32) if len(keep) != len(rows) else rows

    def sample(
        self,
        molecules,
        k: int,
        pubchem_share: float,
        library_share: float,
        rng: np.random.Generator,
        batch_excluded: set[str],
    ) -> tuple[np.ndarray, np.ndarray, set[str], dict]:
        """Draw up to `k` exact-formula constitutional isomers per positive molecule in `molecules`.

        Returns `(unique_exact_rows, rem_k_per_molecule, drawn_exact_keys_set, counts)`.
        `pubchem` draws are capped at `round(k * pubchem_share)` so sparse annotated formulas never flip to mostly
        PubChem-only; remaining shortfall goes to `rem_k` for `pool_A` `5 ppm` annotated fallback.
        """
        mols = np.asarray(molecules, dtype=np.int64)
        n_m = len(mols)
        rem_k = np.full(n_m, int(k), dtype=np.int64)
        want_pub = int(round(k * pubchem_share))
        picked: list[np.ndarray] = []
        n_lib_drawn = n_ann_drawn = n_pub_drawn = n_with_exact = 0

        for i, m in enumerate(mols):
            fidx = int(self.mol_fidx[m])
            if fidx < 0:
                continue
            pub_r = self._filter_excluded(self.pub_rows[self.pub_off[fidx]:self.pub_off[fidx + 1]], batch_excluded)
            ann_r = self._filter_excluded(self.ann_rows[self.ann_off[fidx]:self.ann_off[fidx + 1]], batch_excluded)
            lib_r = self._filter_excluded(self.lib_rows[self.lib_off[fidx]:self.lib_off[fidx + 1]], batch_excluded) if library_share > 0.0 else np.zeros(0, dtype=np.int32)

            got_pub = min(want_pub, len(pub_r))
            if got_pub:
                picked.append(pub_r if got_pub >= len(pub_r) else rng.choice(pub_r, got_pub, replace=False))
                n_pub_drawn += got_pub

            want_ann = int(k) - got_pub
            got_lib = got_ann = 0
            if want_ann > 0:
                if library_share <= 0.0:
                    got_ann = min(want_ann, len(ann_r))
                    if got_ann:
                        picked.append(ann_r if got_ann >= len(ann_r) else rng.choice(ann_r, got_ann, replace=False))
                        n_ann_drawn += got_ann
                else:
                    want_lib = int(round(want_ann * library_share))
                    got_lib = min(want_lib, len(lib_r))
                    got_ann = min(want_ann - got_lib, len(ann_r))
                    got_lib = min(want_ann - got_ann, len(lib_r))
                    if got_lib:
                        picked.append(lib_r if got_lib >= len(lib_r) else rng.choice(lib_r, got_lib, replace=False))
                        n_lib_drawn += got_lib
                    if got_ann:
                        picked.append(ann_r if got_ann >= len(ann_r) else rng.choice(ann_r, got_ann, replace=False))
                        n_ann_drawn += got_ann

            got_tot = got_pub + got_lib + got_ann
            if got_tot:
                n_with_exact += 1
                rem_k[i] = max(0, int(k) - got_tot)

        if not picked:
            counts = {
                "molecules": n_m, "with_exact": 0, "asked": n_m * int(k),
                "exact_lib": 0, "exact_ann_nonlib": 0, "exact_pub": 0, "fallback_asked": int(rem_k.sum()),
                "unique_exact": 0, "self_hits": 0,
            }
            return np.zeros(0, dtype=np.int32), rem_k, set(), counts

        uniq = np.unique(np.concatenate(picked))
        # Deduplicate by molecule_key in case a key sits under two formulas in the same batch
        seen_k: set[str] = set()
        dedup_rows: list[int] = []
        self_hits = 0
        for r in uniq.tolist():
            k_full = self.keys[r]
            k14 = self.keys14[r]
            ik14 = self.ik14s[r]
            if k14 in batch_excluded or (ik14 and ik14 in batch_excluded):
                self_hits += 1
                continue
            if k_full not in seen_k:
                seen_k.add(k_full)
                dedup_rows.append(r)
        if self_hits:
            raise RuntimeError(f"ExactFormulaSampler self/batch hit invariant violated: {self_hits}")
        out_rows = np.array(dedup_rows, dtype=np.int32)
        counts = {
            "molecules": n_m,
            "with_exact": n_with_exact,
            "asked": n_m * int(k),
            "exact_lib": n_lib_drawn,
            "exact_ann_nonlib": n_ann_drawn,
            "exact_pub": n_pub_drawn,
            "fallback_asked": int(rem_k.sum()),
            "unique_exact": int(len(out_rows)),
            "self_hits": 0,
        }
        return out_rows, rem_k, seen_k, counts

    def features(self, rows: np.ndarray) -> torch.Tensor:
        """(len(rows), FP_BITS) float32 dense log1p Morgan fingerprints for exact-formula row indices."""
        rows = np.asarray(rows, dtype=np.int64)
        if len(rows) == 0:
            return torch.zeros((0, FP_BITS), dtype=torch.float32)
        out = np.zeros((len(rows), FP_BITS), dtype=np.float32)
        srcs = self.fp_src[rows]
        poss = self.fp_pos[rows]
        for s_id, fp_set in enumerate(self.fp_sets):
            m = srcs == s_id
            if m.any():
                out[m] = fp_set.dense_rows(poss[m])
        return torch.from_numpy(out)

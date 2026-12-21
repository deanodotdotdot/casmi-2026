"""Fine-tunes GLACIER's intensity stage on measured spectra, on the CPU.

  .venv/bin/python -I pipeline/results/glacier_finetune/scripts/train.py --name NAME [--losses H2O 2H2O] [--own-encoder]
      [--steps 6000] [--batch 16] [--lr 1e-4] [--adducts "[M+H]+"] [--cho-weight 4] [--timstof-share 0.4]
      [--threads 6] [--workers 3] [--eval-every 1000] [--init CHECKPOINT] [--rivals K] [--margin 0.1] [--rival-weight 1]

Reads the training table (table.py) and the release checkpoint (or --init). Writes build/glacier_finetune/runs/NAME/:
step_<n>.pt and last.pt (model.TrainableGLACIER checkpoints), log.jsonl, config.json.

With --rivals K each spectrum also gets K structures of its own formula (rivals.py; of at most 300 of them, drawn from
the 3 most like the molecule by Morgan Tanimoto), and a margin loss asks that a rival's cosine with the spectrum stays
--margin under the molecule's own.

The loss is one minus the cosine GLACIER's term computes (pipeline/isomer_rank/simulated.py), made smooth: the
predicted positions are merged as a simulation is (the largest value per 0.01 Da bin); a spectrum measured at several
energies is compared with the sum of the simulations at those energies; square roots; each measured peak takes the
largest predicted value within one bin of its own; the cut below the compared ion is the term's. The term's exact
value is read by evaluate.py, on molecules that are not in the training table.

What is trained: the intensity stage (model.INTENSITY_STAGE). The fragment stage is not: it runs without gradients.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline.paths import OUT  # noqa: E402
import evaluate as E  # noqa: E402
from model import TrainableGLACIER, features_of, prepare  # noqa: E402

TABLE = OUT / "glacier_finetune" / "table"
RUNS = OUT / "glacier_finetune" / "runs"
MAX_ENERGIES, MAX_PEAKS = 4, 60
RIVAL_POOL, RIVAL_NEAREST = 300, 3  # rivals: of at most 300 structures of the formula, the 3 most like the molecule (Morgan Tanimoto), K drawn from them
NUM_BINS, UPPER = 150000, 1500.0
SCALE = (NUM_BINS - 1) / UPPER


class Batches(torch.utils.data.Dataset):
    """Item k is training batch k: the model's tensors and the targets. The rows are drawn beforehand (`plan`)."""

    def __init__(self, plan: np.ndarray, smiles, adduct, instrument, energies, cut, keys=None, rivals: int = 0, hard: bool = True):
        self.plan, self.smiles, self.adduct, self.instrument, self.energies, self.cut = plan, smiles, adduct, instrument, energies, cut
        self.keys, self.rivals, self.hard, self._gen, self._fps = keys, int(rivals), bool(hard), None, None
        self.mz = self.w = self.offsets = self.formula_of = self.by_formula = None

    def _fp(self, smiles):
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator
        if self._gen is None:
            self._gen, self._fps = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048), {}
        if smiles not in self._fps:
            if len(self._fps) > 200_000:
                self._fps.clear()
            self._fps[smiles] = self._gen.GetFingerprint(Chem.MolFromSmiles(smiles))
        return self._fps[smiles]

    def _similarity(self, smiles, others) -> np.ndarray:
        from rdkit import DataStructs
        return np.array(DataStructs.BulkTanimotoSimilarity(self._fp(smiles), [self._fp(o) for o in others]))

    def _load_rivals(self):
        import pyarrow.parquet as pq
        r = pq.read_table(TABLE / "rivals.parquet", columns=["molecule_key", "smiles", "formula"]).to_pydict()
        self.formula_of = dict(zip(r["molecule_key"], r["formula"]))
        self.by_formula = {}
        for k, s, f in zip(r["molecule_key"], r["smiles"], r["formula"]):
            self.by_formula.setdefault(f, []).append((k, s))

    def __len__(self):
        return len(self.plan)

    def __getitem__(self, k):
        if self.mz is None:
            self.mz, self.w = np.load(TABLE / "peaks_mz.npy", mmap_mode="r"), np.load(TABLE / "peaks_w.npy", mmap_mode="r")
            self.offsets = np.load(TABLE / "offsets.npy")
            torch.set_num_threads(1)
            if self.rivals:
                self._load_rivals()
        rng = np.random.default_rng(int(self.plan[k][0]) + 7919 * k)
        feats, energies, adducts, instruments, group, rows = [], [], [], [], [], []
        slot_spec, slot_rival = [], []  # a slot is one predicted spectrum: a row's own molecule, or a rival of its formula
        cache = {}

        def feat(s):
            if s not in cache:
                try:
                    cache[s] = features_of(s)
                except Exception:  # noqa: BLE001  a molecule the featuriser refuses is skipped
                    cache[s] = None
            return cache[s]

        for i in self.plan[k]:
            s = self.smiles[i]
            if feat(s) is None:
                continue
            e = list(self.energies[i])
            if len(e) > MAX_ENERGIES:
                e = list(rng.choice(e, MAX_ENERGIES, replace=False))
            structures = [(s, False)]
            if self.rivals:
                pool = [x for x in self.by_formula.get(self.formula_of.get(self.keys[i]), []) if x[0] != self.keys[i]]
                if len(pool) > RIVAL_POOL:
                    pool = [pool[j] for j in rng.permutation(len(pool))[:RIVAL_POOL]]
                if self.hard and len(pool) > self.rivals:  # the rivals most like the molecule, as the stage's shortlist holds them
                    sim = self._similarity(s, [x[1] for x in pool])
                    pool = [pool[j] for j in np.argsort(-sim, kind="stable")[:max(RIVAL_NEAREST, self.rivals)]]
                for j in rng.permutation(len(pool))[:self.rivals]:
                    if feat(pool[j][1]) is not None:
                        structures.append((pool[j][1], True))
            for sm, is_rival in structures:
                for x in e:
                    feats.append(cache[sm]); energies.append(float(x)); adducts.append(self.adduct[i]); instruments.append(self.instrument[i]); group.append(len(slot_spec))
                slot_spec.append(len(rows)); slot_rival.append(is_rival)
            rows.append(int(i))
        if not rows:
            return None
        batch = prepare(feats, energies, adducts, instruments)
        n = len(rows)
        tgt_bin, tgt_w = torch.zeros(n, MAX_PEAKS, dtype=torch.long), torch.zeros(n, MAX_PEAKS)
        for j, i in enumerate(rows):
            a, b = self.offsets[i], self.offsets[i + 1]
            tgt_bin[j, :b - a] = torch.from_numpy(np.floor(np.asarray(self.mz[a:b]) * SCALE).astype(np.int64) + 1)
            tgt_w[j, :b - a] = torch.from_numpy(np.array(self.w[a:b], dtype=np.float32))
        return {"batch": batch, "group": torch.tensor(group), "rows": torch.tensor(rows), "tgt_bin": tgt_bin, "tgt_w": tgt_w,
                "slot_spec": torch.tensor(slot_spec), "slot_rival": torch.tensor(slot_rival),
                "cut_bin": torch.tensor([int(math.floor(self.cut[i] * SCALE)) + 1 for i in rows])}


def spectrum_loss(masses, inten, group, n_spec: int, cut_bin, tgt_bin, tgt_w):
    """One minus the smooth cosine, per spectrum."""
    bins = torch.floor(masses.float() * SCALE).long() + 1
    ok = (inten > 0) & (bins < NUM_BINS)
    bins = torch.where(ok, bins, torch.zeros_like(bins))
    val = torch.where(ok, inten.float(), torch.zeros_like(inten, dtype=torch.float))
    dense = torch.zeros(masses.shape[0], NUM_BINS).scatter_reduce(1, bins, val, reduce="amax", include_self=True)
    spec = torch.zeros(n_spec, NUM_BINS).index_add(0, group, dense)
    spec = spec * (torch.arange(NUM_BINS)[None, :] <= cut_bin[:, None])
    norm = torch.sqrt(spec.sum(1) + 1e-12)
    s = torch.sqrt(spec + 1e-9) - 1e-9 ** 0.5
    idx = torch.stack([tgt_bin - 1, tgt_bin, tgt_bin + 1], dim=-1).clamp(0, NUM_BINS - 1)
    matched = torch.gather(s, 1, idx.reshape(n_spec, -1)).reshape(n_spec, -1, 3).amax(-1)
    return 1 - (matched * tgt_w).sum(1) / (norm + 1e-6)


def plan_rows(args, t) -> np.ndarray:
    """The rows of every batch: molecules drawn with weight cho_weight (C,H,O only) or 1, the timsTOF library
    (enveda-180) at `timstof_share` of the draws, then one of the molecule's spectra (one measured at k energies 1/k as often)."""
    rng = np.random.default_rng(args.seed)
    keys, mol = np.unique(t.molecule_key.to_numpy(), return_inverse=True)
    per_mol = np.bincount(mol)
    w = np.where(t.cho_only.to_numpy(), args.cho_weight, 1.0) / per_mol[mol]
    if args.stepped_by_cost:  # a spectrum measured at k energies costs k simulations: drawn 1/k as often
        w = w / np.array([min(len(e), MAX_ENERGIES) for e in t.energies.to_numpy()])
    tims = (t.ingest_lib.astype(str) == "enveda-180").to_numpy()
    if tims.any() and (~tims).any():
        w[tims] *= args.timstof_share / w[tims].sum()
        w[~tims] *= (1 - args.timstof_share) / w[~tims].sum()
    p = w / w.sum()
    plan = rng.choice(len(t), size=(args.steps, args.batch), p=p)
    share = lambda m: float(p[m].sum())  # noqa: E731
    print(f"draws: {len(keys):,} molecules, {len(t):,} spectra; C,H,O only {share(t.cho_only.to_numpy()):.3f} of the draws, timsTOF library {share(tims):.3f}", flush=True)
    return plan


def quick_reading(net, tables, threads: int) -> dict:
    import pandas as pd
    net.dropout(False)
    smiles = sorted({s for c, _ in tables.values() for s in c.glacier_smiles})
    sims = E.simulate(net, smiles, E.S.ENERGY)
    parts = []
    for ds, (c, spectra) in tables.items():
        c = c.copy()
        c["new"] = E.values(c, spectra, sims)
        parts.append(c.assign(molecule_id=ds + ":" + c.molecule_id))
    res, _ = E.reading(pd.concat(parts))
    net.dropout(True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--losses", nargs="*", default=[])
    ap.add_argument("--own-encoder", action="store_true")
    ap.add_argument("--init", default=None)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--encoder-lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--adducts", nargs="+", default=["[M+H]+"])
    ap.add_argument("--cho-weight", type=float, default=4.0)
    ap.add_argument("--timstof-share", type=float, default=0.4)
    ap.add_argument("--max-heavy-atoms", type=int, default=70)
    ap.add_argument("--stepped-by-cost", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--rivals", type=int, default=0, help="same-formula rival structures per spectrum (rivals.py), for the margin loss")
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--hard-rivals", action=argparse.BooleanOptionalAction, default=True, help="rivals among the structures most like the molecule")
    ap.add_argument("--rival-weight", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import pandas as pd
    import warnings
    warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1) + "\n")

    t = pd.read_parquet(TABLE / "spectra.parquet")
    t["row"] = np.arange(len(t))
    keep = t.adduct.astype(str).isin(args.adducts) & (t.heavy_atoms <= args.max_heavy_atoms)
    sub = t[keep].reset_index(drop=True)
    plan = sub.row.to_numpy()[plan_rows(args, sub)]
    data = Batches(plan, t.smiles.to_numpy(), t.adduct.astype(str).to_numpy(), t.instrument.astype(str).to_numpy(), t.energies.to_numpy(), t.cut.to_numpy(),
                   keys=t.molecule_key.to_numpy(), rivals=args.rivals, hard=args.hard_rivals)
    loader = torch.utils.data.DataLoader(data, batch_size=None, shuffle=False, num_workers=args.workers, prefetch_factor=4 if args.workers else None,
                                         persistent_workers=bool(args.workers))
    cho = t.cho_only.to_numpy()

    from pipeline import glacier as G
    net = TrainableGLACIER.load(args.init) if args.init else TrainableGLACIER.from_release(G.CHECKPOINT, losses=args.losses, own_encoder=args.own_encoder)
    params = net.trainable()
    enc = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith("inten_root_module.")]
    rest = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("inten_root_module.")]
    groups = [{"params": rest, "lr": args.lr}] + ([{"params": enc, "lr": args.encoder_lr}] if enc else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    base = [g["lr"] for g in groups]
    print(f"{args.name}: {sum(p.numel() for p in params):,} trainable weights; extra positions {list(net.losses)}; own encoder {net.own_encoder}", flush=True)
    net.dropout(True)

    tables = {ds: E.load(ds, quick=True) for ds in E.DEV}
    log = (out / "log.jsonl").open("a")

    def record(step, extra):
        log.write(json.dumps({"step": step, "seconds": round(time.time() - t0, 1), **extra}) + "\n"); log.flush()

    t0 = time.time()
    res = quick_reading(net, tables, args.threads)
    print(f"step 0 reading: {json.dumps(res['all'])}\n   C,H,O only: {json.dumps(res['C,H,O only'])}", flush=True)
    record(0, {"reading": res})
    run_all, run_cho, n_all, n_cho, t_last = 0.0, 0.0, 0, 0, time.time()
    run_hinge, n_hinge = 0.0, 0
    for step, item in enumerate(loader, start=1):
        if item is None:
            continue
        f = min(1.0, step / args.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps))))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * f
        masses, inten, _ = net.spectrum_rows(item["batch"])
        sp, rival = item["slot_spec"], item["slot_rival"]
        per_slot = spectrum_loss(masses, inten, item["group"], len(sp), item["cut_bin"][sp], item["tgt_bin"][sp], item["tgt_w"][sp])
        losses = torch.zeros(len(item["rows"])).index_add(0, sp[~rival], per_slot[~rival])  # one own slot per row
        loss = losses.mean()
        if rival.any():  # the rival's cosine must stay `margin` under the molecule's own: (1 - own) - (1 - rival) + margin <= 0
            hinge = torch.relu(args.margin + losses[sp[rival]] - per_slot[rival])
            loss = loss + args.rival_weight * hinge.mean()
            run_hinge += float(hinge.mean()); n_hinge += 1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        with torch.no_grad():
            is_cho = torch.from_numpy(cho[item["rows"].numpy()])
            run_all += float(losses.sum()); n_all += len(losses)
            run_cho += float(losses[is_cho].sum()); n_cho += int(is_cho.sum())
        if step % 50 == 0:
            print(f"step {step}: loss {run_all / max(n_all, 1):.4f} (C,H,O only {run_cho / max(n_cho, 1):.4f}), rival margin loss {run_hinge / max(n_hinge, 1):.4f}, "
                  f"{(time.time() - t_last) / 50:.2f} s a step, {(time.time() - t0) / 60:.0f} min", flush=True)
            record(step, {"loss": run_all / max(n_all, 1), "loss_cho": run_cho / max(n_cho, 1), "rival_margin_loss": run_hinge / max(n_hinge, 1)})
            run_all, run_cho, n_all, n_cho, t_last = 0.0, 0.0, 0, 0, time.time()
            run_hinge, n_hinge = 0.0, 0
        if step % args.eval_every == 0 or step == args.steps:
            net.save(out / f"step_{step}.pt", {"step": step, "config": vars(args)})
            net.save(out / "last.pt", {"step": step, "config": vars(args)})
            res = quick_reading(net, tables, args.threads)
            print(f"step {step} reading: {json.dumps(res['all'])}\n   C,H,O only: {json.dumps(res['C,H,O only'])}", flush=True)
            record(step, {"reading": res})
            t_last = time.time()
    print(f"done in {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()

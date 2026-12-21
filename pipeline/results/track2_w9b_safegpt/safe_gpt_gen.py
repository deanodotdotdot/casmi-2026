"""Pure-PyTorch + RDKit formula-budgeted SAFE-GPT generator (Track 2, Idea #41).

Zero external dependencies beyond PyTorch + RDKit + stdlib (no `safe-mol`,
`transformers`, `tokenizers`, or `torch_geometric`), so it runs 100% offline
on CPU or Kaggle.

Loads `datamol-io/safe-gpt` (Apache-2.0, standard 12-layer / 768-dim / 12-head
GPT-2, vocab_size=1880, 0% MassSpecGym / NIST MS/MS training overlap) and
performs exact remaining-atom formula-budgeted autoregressive SAFE decoding in
three scaffold-conditioned modes:
  1. `scaffold_decoration`: Murcko scaffold with real sidechain attachment points
     from Condition B Top-K known seeds.
  2. `linker_morphing`: 2-fragment BRICS / exocyclic-bond pairs from Condition B
     seeds with open SAFE ring-closure digits for linker generation.
  3. `superstructure`: Murcko or generic ring-system core with 1-2 open
     attachment points (and unconditional formula-budgeted fallback when no
     seed scaffold fits `F_query`).
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
import torch
import torch.nn as nn
import torch.nn.functional as F

RDLogger.DisableLog("rdApp.*")

_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_ORGANIC_ELEMS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se")
_SINGLE_AROM_MAP = {"c": "C", "n": "N", "o": "O", "s": "S", "p": "P", "b": "B"}
_BRACKET_ELEM_RE = re.compile(
    r"\[(?:\d+)?(Cl|Br|Si|Se|Na|Mg|Fe|Zn|Ca|Cu|Mn|Co|Ni|As|Al|Li|Ag|Hg|Sn|Pb|Pt|Pd|Au|Ti|Zr|Ga|Ge|Te|Tl|At|Eu|[BCNOPSFIbcnopsKH])"
)
_RING_DIGIT_RE = re.compile(r"%(\d\d)|(?<!%)(\d)")


def parse_formula(formula: str) -> dict[str, int]:
    """Parse a molecular formula string into element counts (including H)."""
    counts: dict[str, int] = {}
    for elem, num in _FORMULA_RE.findall(str(formula).strip()):
        counts[elem] = counts.get(elem, 0) + (int(num) if num else 1)
    return counts


def parse_heavy_formula(formula: str) -> dict[str, int]:
    """Parse a molecular formula string into heavy-atom counts (excluding H)."""
    c = parse_formula(formula)
    c.pop("H", None)
    return {k: v for k, v in c.items() if v > 0}


def mol_heavy_counts(mol: Chem.Mol) -> dict[str, int]:
    """Count heavy atoms (atomic num > 1) in an RDKit Mol."""
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        anum = atom.GetAtomicNum()
        if anum > 1:
            sym = atom.GetSymbol()
            counts[sym] = counts.get(sym, 0) + 1
    return counts


def subtract_heavy_counts(
    target: dict[str, int], used: dict[str, int]
) -> dict[str, int] | None:
    """Return `target - used` if every element in `used` fits in `target`, else None."""
    rem: dict[str, int] = dict(target)
    for elem, cnt in used.items():
        cur = rem.get(elem, 0)
        if cnt > cur:
            return None
        rem[elem] = cur - cnt
    return {k: v for k, v in rem.items() if v > 0}


def _gelu_new(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (
        1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0)))
    )


class PureBPEModel:
    """Minimal pure-Python BPE tokenizer matching `datamol-io/safe-gpt` `tokenizer.json`."""

    def __init__(self, tokenizer_json: Path | str) -> None:
        data = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = dict(data["model"]["vocab"])
        self.id2tok: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.merges: list[tuple[str, str]] = [
            tuple(m.split(" ")) for m in data["model"]["merges"]
        ]
        self.bpe_ranks: dict[tuple[str, str], int] = {
            pair: i for i, pair in enumerate(self.merges)
        }
        self.unk_id: int = self.vocab["[UNK]"]
        self.bos_id: int = self.vocab["[CLS]"]
        self.eos_id: int = self.vocab["[SEP]"]
        self.pad_id: int = self.vocab["[PAD]"]
        self.dot_id: int = self.vocab["."]
        self._cache: dict[str, list[str]] = {}

    def _bpe_word(self, word: str) -> list[str]:
        if word in self._cache:
            return self._cache[word]
        if not word:
            return []
        symbols = list(word)
        while len(symbols) > 1:
            best_rank = None
            best_pair = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged = a + b
            new_syms: list[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_syms.append(merged)
                    i += 2
                else:
                    new_syms.append(symbols[i])
                    i += 1
            symbols = new_syms
        self._cache[word] = symbols
        return symbols

    def encode(self, safe_str: str, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        if safe_str:
            parts = safe_str.split(".")
            for idx, part in enumerate(parts):
                if part:
                    for tok in self._bpe_word(part):
                        ids.append(self.vocab.get(tok, self.unk_id))
                if idx < len(parts) - 1:
                    ids.append(self.dot_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        out: list[str] = []
        for i in ids:
            if i in (self.bos_id, self.eos_id, self.pad_id):
                continue
            out.append(self.id2tok.get(int(i), ""))
        return "".join(out)


class _GPT2Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, eps: float) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.ln_1 = nn.LayerNorm(n_embd, eps=eps)
        self.c_attn_w = nn.Parameter(torch.empty(n_embd, 3 * n_embd))
        self.c_attn_b = nn.Parameter(torch.empty(3 * n_embd))
        self.c_proj_w = nn.Parameter(torch.empty(n_embd, n_embd))
        self.c_proj_b = nn.Parameter(torch.empty(n_embd))
        self.ln_2 = nn.LayerNorm(n_embd, eps=eps)
        self.c_fc_w = nn.Parameter(torch.empty(n_embd, 4 * n_embd))
        self.c_fc_b = nn.Parameter(torch.empty(4 * n_embd))
        self.mlp_proj_w = nn.Parameter(torch.empty(4 * n_embd, n_embd))
        self.mlp_proj_b = nn.Parameter(torch.empty(n_embd))

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape
        h = self.ln_1(x)
        qkv = h @ self.c_attn_w + self.c_attn_b
        q, k, v = qkv.split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        present = (k, v)
        is_causal = past_kv is None and T > 1
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        x = x + (attn_out @ self.c_proj_w + self.c_proj_b)
        h2 = self.ln_2(x)
        m = _gelu_new(h2 @ self.c_fc_w + self.c_fc_b) @ self.mlp_proj_w + self.mlp_proj_b
        return x + m, present


class PureSAFEGPT2(nn.Module):
    """Pure-PyTorch GPT-2 LM matching `datamol-io/safe-gpt` (`SAFEDoubleHeadsModel`)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.vocab_size = int(cfg["vocab_size"])
        self.n_positions = int(cfg["n_positions"])
        self.n_embd = int(cfg["n_embd"])
        self.n_head = int(cfg["n_head"])
        self.n_layer = int(cfg["n_layer"])
        eps = float(cfg.get("layer_norm_epsilon", 1e-5))
        self.wte = nn.Embedding(self.vocab_size, self.n_embd)
        self.wpe = nn.Embedding(self.n_positions, self.n_embd)
        self.h = nn.ModuleList(
            [_GPT2Block(self.n_embd, self.n_head, eps) for _ in range(self.n_layer)]
        )
        self.ln_f = nn.LayerNorm(self.n_embd, eps=eps)
        self.lm_head = nn.Linear(self.n_embd, self.vocab_size, bias=False)

    def load_hf_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.wte.weight.copy_(sd["transformer.wte.weight"])
            self.wpe.weight.copy_(sd["transformer.wpe.weight"])
            self.ln_f.weight.copy_(sd["transformer.ln_f.weight"])
            self.ln_f.bias.copy_(sd["transformer.ln_f.bias"])
            self.lm_head.weight.copy_(sd["lm_head.weight"])
            for i, blk in enumerate(self.h):
                p = f"transformer.h.{i}"
                blk.ln_1.weight.copy_(sd[f"{p}.ln_1.weight"])
                blk.ln_1.bias.copy_(sd[f"{p}.ln_1.bias"])
                blk.c_attn_w.copy_(sd[f"{p}.attn.c_attn.weight"])
                blk.c_attn_b.copy_(sd[f"{p}.attn.c_attn.bias"])
                blk.c_proj_w.copy_(sd[f"{p}.attn.c_proj.weight"])
                blk.c_proj_b.copy_(sd[f"{p}.attn.c_proj.bias"])
                blk.ln_2.weight.copy_(sd[f"{p}.ln_2.weight"])
                blk.ln_2.bias.copy_(sd[f"{p}.ln_2.bias"])
                blk.c_fc_w.copy_(sd[f"{p}.mlp.c_fc.weight"])
                blk.c_fc_b.copy_(sd[f"{p}.mlp.c_fc.bias"])
                blk.mlp_proj_w.copy_(sd[f"{p}.mlp.c_proj.weight"])
                blk.mlp_proj_b.copy_(sd[f"{p}.mlp.c_proj.bias"])

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        B, T = input_ids.shape
        past_len = past_kvs[0][0].shape[2] if past_kvs is not None else 0
        pos = torch.arange(past_len, past_len + T, device=input_ids.device).unsqueeze(0)
        x = self.wte(input_ids) + self.wpe(pos)
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, blk in enumerate(self.h):
            x, kv = blk(x, past_kvs[i] if past_kvs is not None else None)
            new_kvs.append(kv)
        logits = self.lm_head(self.ln_f(x))
        return logits, new_kvs


def _classify_vocab_tokens(
    tokenizer: PureBPEModel,
) -> tuple[dict[int, dict[str, int]], set[int], dict[int, int], set[int], set[int]]:
    """Precompute per-token heavy-atom counts, paren deltas, and safe/unsafe sets.

    Returns:
        tok_atoms: token_id -> {element: count} for heavy atoms
        always_mask: token_ids always masked during organic generation
                     (specials except EOS, partial two-letter tails like 'l'/'r',
                     unclosed partial brackets, inorganic metals)
        paren_delta: token_id -> net change in '(' minus ')'
        open_bracket_ids: tokens containing '[' without matching ']'
        close_bracket_ids: tokens containing ']' without matching '['
    """
    tok_atoms: dict[int, dict[str, int]] = {}
    always_mask: set[int] = set()
    paren_delta: dict[int, int] = {}
    open_br: set[int] = set()
    close_br: set[int] = set()

    structural_only = {
        "#", "(", ")", "+", "-", ".", "=", "@",
        "1", "2", "3", "4", "5", "6", "7", "8", "9",
    }
    organic_single = {"C", "N", "O", "S", "P", "F", "I", "B", "c", "n", "o", "s", "p", "b"}
    organic_double = {"Cl", "Br"}

    for tid, tok in tokenizer.id2tok.items():
        if tid in (tokenizer.unk_id, tokenizer.bos_id, tokenizer.pad_id, tokenizer.vocab.get("[MASK]", 4)):
            always_mask.add(tid)
            tok_atoms[tid] = {}
            continue
        if tid == tokenizer.eos_id:
            tok_atoms[tid] = {}
            continue

        pd = tok.count("(") - tok.count(")")
        if pd != 0:
            paren_delta[tid] = pd

        # Complete bracket atom token like [C@@H], [nH], [NH+], [O-], [C@@]
        if tok.startswith("[") and tok.endswith("]"):
            m = _BRACKET_ELEM_RE.match(tok)
            if m is None:
                always_mask.add(tid)
                tok_atoms[tid] = {}
                continue
            sym = m.group(1)
            if sym in _SINGLE_AROM_MAP:
                sym = _SINGLE_AROM_MAP[sym]
            if sym == "H":
                # Explicit [H] / [H+] rarely needed in organic SAFE
                always_mask.add(tid)
                tok_atoms[tid] = {}
            elif ("+" in tok or "-" in tok) and tok not in ("[N+]", "[O-]"):
                # Mask non-nitro charged ions (e.g. [o+], [C-], [NH+]) that cannot match neutral formulas
                always_mask.add(tid)
                tok_atoms[tid] = {}
            elif sym in _ORGANIC_ELEMS:
                tok_atoms[tid] = {sym: 1}
            else:
                always_mask.add(tid)
                tok_atoms[tid] = {}
            continue

        # Partial bracket tokens: disallow so model emits complete bracket atoms
        # (vocab has 1673 complete bracket tokens covering virtually all organic states)
        if "[" in tok or "]" in tok:
            always_mask.add(tid)
            if "[" in tok:
                open_br.add(tid)
            if "]" in tok:
                close_br.add(tid)
            tok_atoms[tid] = {}
            continue

        # Ring closure tokens like %10..%99
        if tok.startswith("%") and len(tok) == 3 and tok[1:].isdigit():
            tok_atoms[tid] = {}
            continue

        # Pure structural tokens
        if tok in structural_only:
            tok_atoms[tid] = {}
            continue

        # Single-letter organic atom
        if tok in organic_single:
            sym = _SINGLE_AROM_MAP.get(tok, tok)
            tok_atoms[tid] = {sym: 1}
            continue

        # Two-letter organic atom
        if tok in organic_double:
            tok_atoms[tid] = {tok: 1}
            continue

        # Rare merged digit+atom tokens like '1C', '2C', '4C', '1I', '4S', '5S', '1P', '2P', '3P'
        if len(tok) >= 2 and tok[:-1].isdigit() and tok[-1] in organic_single:
            sym = _SINGLE_AROM_MAP.get(tok[-1], tok[-1])
            tok_atoms[tid] = {sym: 1}
            continue

        # Anything else (inorganic metals, stray lowercase 'l'/'r'/'a', partial '%1', '+11')
        always_mask.add(tid)
        tok_atoms[tid] = {}

    return tok_atoms, always_mask, paren_delta, open_br, close_br


def _next_unused_ring_digits(smiles_list: list[str], count: int) -> list[str]:
    """Return `count` SAFE ring-closure digits unused in `smiles_list`."""
    used: set[int] = set()
    for s in smiles_list:
        for m in _RING_DIGIT_RE.finditer(s):
            g = m.group(1) or m.group(2)
            if g is not None:
                used.add(int(g))
    # SAFE-GPT naturally uses %10, %11, ... (or unused single digits >= 5)
    out: list[str] = []
    cand = 10
    while len(out) < count:
        if cand not in used:
            out.append(f"%{cand}")
            used.add(cand)
        cand += 1
    return out


def _mol_with_dummies_to_safe_fragment(
    mol: Chem.Mol, ring_digits: list[str]
) -> str | None:
    """Convert an RDKit Mol containing dummy atoms (`*`) to a SAFE fragment string.

    Each dummy atom is replaced by the corresponding SAFE ring-closure digit
    attached directly to its neighbor atom.
    """
    rw = Chem.RWMol(mol)
    dummy_idxs = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummy_idxs) != len(ring_digits):
        return None
    if not dummy_idxs:
        return Chem.MolToSmiles(rw, isomericSmiles=False, canonical=True)

    # Ensure root atom is NOT a dummy atom so dummy never appears at index 0
    non_dummy = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() > 0]
    if not non_dummy:
        return None
    root_idx = non_dummy[0]

    # Strip stereo so we preserve isotope tags [901*] with isomericSmiles=True
    Chem.RemoveStereochemistry(rw)
    # Tag each dummy atom with a unique high isotope 901, 902, ...
    for k, didx in enumerate(dummy_idxs):
        atom = rw.GetAtomWithIdx(didx)
        atom.SetIsotope(901 + k)
        atom.SetAtomMapNum(0)

    smi = Chem.MolToSmiles(rw, isomericSmiles=True, canonical=True, rootedAtAtom=root_idx)
    for k, rdig in enumerate(ring_digits):
        tag = f"[{901 + k}*]"
        # Replace branch-wrapped dummy first, then bare dummy
        if f"({tag})" in smi:
            smi = smi.replace(f"({tag})", rdig, 1)
        elif f"(={tag})" in smi:
            smi = smi.replace(f"(={tag})", f"={rdig}", 1)
        elif f"(=[{901+k}*])" in smi:
            smi = smi.replace(f"(=[{901+k}*])", f"={rdig}", 1)
        elif f"={tag}" in smi:
            smi = smi.replace(f"={tag}", f"={rdig}", 1)
        elif tag in smi:
            smi = smi.replace(tag, rdig, 1)
        else:
            return None
    if "*" in smi:
        return None
    return smi


def build_safe_prompts_from_seeds(
    query_formula: str,
    seed_smiles: list[str],
    max_prompts: int = 8,
) -> list[dict[str, Any]]:
    """Build diverse SAFE prefix prompts from Condition B known seed structures.

    Modes generated (all strictly verified to satisfy `F_prefix < F_query`):
      1. `scaffold_decoration`: Exact Murcko scaffold with real sidechain
         attachment points from `Chem.ReplaceSidechains(seed, murcko)`.
      2. `linker_morphing`: 2-fragment BRICS decomposition pairs where both
         fragments fit inside `F_query` with room for a linker.
      3. `superstructure`: Exact or generic Murcko scaffold with 1-2 open
         attachment points on substitutable atoms (or single-fragment BRICS core).
    """
    target_heavy = parse_heavy_formula(query_formula)
    if not target_heavy:
        return []
    n_target_heavy = sum(target_heavy.values())

    prompts: list[dict[str, Any]] = []
    seen_prefixes: set[str] = set()

    def _add_prompt(mode: str, prefix: str, used_counts: dict[str, int], seed_rank: int, n_attach: int) -> None:
        if prefix in seen_prefixes:
            return
        rem = subtract_heavy_counts(target_heavy, used_counts)
        if rem is None or sum(rem.values()) == 0:
            return
        seen_prefixes.add(prefix)
        prompts.append({
            "mode": mode,
            "prefix": prefix,
            "used_heavy": used_counts,
            "rem_heavy": rem,
            "seed_rank": seed_rank,
            "n_attach": n_attach,
        })

    # Pass 1: Murcko scaffold decoration (real attachment points from seed)
    for rank, smi in enumerate(seed_smiles):
        if len(prompts) >= max_prompts:
            break
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            sc = MurckoScaffold.GetScaffoldForMol(mol)
        except Exception:
            continue
        if sc is None or sc.GetNumHeavyAtoms() < 4:
            continue
        sc_counts = mol_heavy_counts(sc)
        rem = subtract_heavy_counts(target_heavy, sc_counts)
        if rem is None or sum(rem.values()) == 0:
            continue

        # Extract real attachment points via ReplaceSidechains
        try:
            core = Chem.ReplaceSidechains(mol, sc)
        except Exception:
            core = None
        if core is not None:
            n_dum = sum(1 for a in core.GetAtoms() if a.GetAtomicNum() == 0)
            if 1 <= n_dum <= 4:
                rdigs = _next_unused_ring_digits([Chem.MolToSmiles(sc, isomericSmiles=False)], n_dum)
                frag = _mol_with_dummies_to_safe_fragment(core, rdigs)
                if frag:
                    _add_prompt("scaffold_decoration", frag + ".", sc_counts, rank, n_dum)

        # Also add a 1-attachment superstructure prompt on a ring atom with H
        rw = Chem.RWMol(sc)
        cand_atoms = [
            a.GetIdx() for a in rw.GetAtoms()
            if a.GetAtomicNum() in (6, 7) and a.GetTotalNumHs() > 0
        ]
        if cand_atoms:
            aidx = cand_atoms[0]
            didx = rw.AddAtom(Chem.Atom(0))
            rw.AddBond(aidx, didx, Chem.BondType.SINGLE)
            rdigs = _next_unused_ring_digits([Chem.MolToSmiles(sc, isomericSmiles=False)], 1)
            frag = _mol_with_dummies_to_safe_fragment(rw, rdigs)
            if frag:
                _add_prompt("superstructure", frag + ".", sc_counts, rank, 1)

    # Pass 2: Linker morphing (BRICS 2-fragment pairs from Top seeds)
    for rank, smi in enumerate(seed_smiles[:5]):
        if len(prompts) >= max_prompts:
            break
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            brics_bonds = list(BRICS.FindBRICSBonds(mol))
        except Exception:
            brics_bonds = []
        if not brics_bonds:
            continue
        # Try breaking 2 BRICS bonds (or 1 BRICS bond -> 2 fragments) to create a 2-fragment linker prompt
        # Breaking 1 bond gives 2 fragments that together span the whole seed; if we instead break
        # 2 bonds and take the 2 terminal fragments (dropping the middle linker), we get a true linker prompt!
        if len(brics_bonds) >= 2:
            b_idxs: list[int] = []
            for (u, v), _ in brics_bonds[:4]:
                bond = mol.GetBondBetweenAtoms(u, v)
                if bond is not None:
                    b_idxs.append(bond.GetIdx())
            if len(b_idxs) >= 2:
                try:
                    frag_mol = Chem.FragmentOnBonds(mol, b_idxs[:2], addDummies=True)
                    frags = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=True)
                except Exception:
                    frags = ()
                # Pick terminal fragments (1 dummy atom each)
                term_frags = [
                    f for f in frags
                    if sum(1 for a in f.GetAtoms() if a.GetAtomicNum() == 0) == 1
                    and f.GetNumHeavyAtoms() >= 3
                ]
                if len(term_frags) >= 2:
                    f1, f2 = term_frags[0], term_frags[1]
                    c1 = mol_heavy_counts(f1)
                    c2 = mol_heavy_counts(f2)
                    comb = dict(Counter(c1) + Counter(c2))
                    rem = subtract_heavy_counts(target_heavy, comb)
                    if rem is not None and 1 <= sum(rem.values()) <= n_target_heavy - 6:
                        s1_raw = Chem.MolToSmiles(f1, isomericSmiles=False)
                        s2_raw = Chem.MolToSmiles(f2, isomericSmiles=False)
                        rdigs = _next_unused_ring_digits([s1_raw, s2_raw], 2)
                        sf1 = _mol_with_dummies_to_safe_fragment(f1, [rdigs[0]])
                        sf2 = _mol_with_dummies_to_safe_fragment(f2, [rdigs[1]])
                        if sf1 and sf2:
                            _add_prompt("linker_morphing", f"{sf1}.{sf2}.", comb, rank, 2)

        # Also try 1-bond BRICS cut -> keep largest fragment as superstructure seed
        if brics_bonds and len(prompts) < max_prompts:
            (u, v), _ = brics_bonds[0]
            bond = mol.GetBondBetweenAtoms(u, v)
            if bond is not None:
                try:
                    frag_mol = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=True)
                    frags = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=True)
                except Exception:
                    frags = ()
                for f in sorted(frags, key=lambda x: x.GetNumHeavyAtoms(), reverse=True):
                    if f.GetNumHeavyAtoms() < 4:
                        continue
                    if sum(1 for a in f.GetAtoms() if a.GetAtomicNum() == 0) != 1:
                        continue
                    fc = mol_heavy_counts(f)
                    rem = subtract_heavy_counts(target_heavy, fc)
                    if rem is not None and sum(rem.values()) >= 2:
                        rdigs = _next_unused_ring_digits([Chem.MolToSmiles(f, isomericSmiles=False)], 1)
                        sf = _mol_with_dummies_to_safe_fragment(f, rdigs)
                        if sf:
                            _add_prompt("superstructure", sf + ".", fc, rank, 1)
                            break

    # Pass 3: Generic Murcko scaffold fallback (if few prompts fit due to heteroatoms)
    if len(prompts) < 2:
        for rank, smi in enumerate(seed_smiles[:5]):
            if len(prompts) >= max_prompts:
                break
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            try:
                sc = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mol))
            except Exception:
                continue
            if sc is None or sc.GetNumHeavyAtoms() < 4:
                continue
            sc_counts = mol_heavy_counts(sc)
            rem = subtract_heavy_counts(target_heavy, sc_counts)
            if rem is None or sum(rem.values()) == 0:
                continue
            rw = Chem.RWMol(sc)
            cand_atoms = [a.GetIdx() for a in rw.GetAtoms() if a.GetTotalNumHs() > 0]
            if cand_atoms:
                didx = rw.AddAtom(Chem.Atom(0))
                rw.AddBond(cand_atoms[0], didx, Chem.BondType.SINGLE)
                rdigs = _next_unused_ring_digits([Chem.MolToSmiles(sc, isomericSmiles=False)], 1)
                frag = _mol_with_dummies_to_safe_fragment(rw, rdigs)
                if frag:
                    _add_prompt("superstructure_generic", frag + ".", sc_counts, rank, 1)

    return prompts[:max_prompts]


class FormulaBudgetedSAFEGenerator:
    """Pure-PyTorch formula-budgeted SAFE-GPT generator."""

    def __init__(self, weights_dir: Path | str, device: str = "cpu") -> None:
        wdir = Path(weights_dir)
        self.device = torch.device(device)
        cfg = json.loads((wdir / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = PureBPEModel(wdir / "tokenizer.json")
        self.model = PureSAFEGPT2(cfg).to(self.device).eval()
        sd = torch.load(wdir / "pytorch_model.bin", map_location="cpu", weights_only=True)
        self.model.load_hf_state_dict(sd)
        del sd

        (
            self.tok_atoms,
            self.always_mask,
            self.paren_delta,
            _,
            _,
        ) = _classify_vocab_tokens(self.tokenizer)

        # Precompute element-indexed token cost matrix [V, E]
        self.elem_list = list(_ORGANIC_ELEMS)
        self.elem_to_idx = {e: i for i, e in enumerate(self.elem_list)}
        V = self.model.vocab_size
        E = len(self.elem_list)
        cost = torch.zeros((V, E), dtype=torch.int16)
        for tid, amap in self.tok_atoms.items():
            for e, c in amap.items():
                if e in self.elem_to_idx:
                    cost[tid, self.elem_to_idx[e]] = c
        self.tok_cost = cost.to(self.device)  # [V, E]
        self.tok_has_atom = (self.tok_cost.sum(dim=1) > 0)  # [V]

        base_mask = torch.zeros(V, dtype=torch.bool, device=self.device)
        for tid in self.always_mask:
            base_mask[tid] = True
        self.base_mask = base_mask

        pdelta = torch.zeros(V, dtype=torch.int16, device=self.device)
        for tid, d in self.paren_delta.items():
            pdelta[tid] = d
        self.tok_pdelta = pdelta
        self.close_paren_mask = (pdelta < 0)
        self.open_paren_mask = (pdelta > 0)
        self.close_paren_id = self.tokenizer.vocab[")"]

        # Map ring-closure token ids <-> list of ring strings they contain (handles '2C', '%10', '1', etc.)
        self.ring_tid_to_strs: dict[int, list[str]] = {}
        self.ring_str_to_tid: dict[str, int] = {}
        for tid, tok in self.tokenizer.id2tok.items():
            if "[" in tok or "]" in tok:
                continue
            if (len(tok) == 1 and tok in "123456789") or (
                tok.startswith("%") and len(tok) == 3 and tok[1:].isdigit()
            ):
                self.ring_str_to_tid[tok] = tid
            found = [
                f"%{m.group(1)}" if m.group(1) else m.group(2)
                for m in _RING_DIGIT_RE.finditer(tok)
                if (m.group(1) or m.group(2)) != "0"
            ]
            if found:
                self.ring_tid_to_strs[tid] = found

    @torch.inference_mode()
    def sample_from_prefix(
        self,
        query_formula: str,
        prefix_safe: str,
        rem_heavy: dict[str, int],
        num_samples: int = 16,
        temperature: float = 0.9,
        top_p: float = 0.95,
        max_new_tokens: int | None = None,
        seed: int = 42,
    ) -> list[str]:
        """Generate `num_samples` SAFE strings from `prefix_safe` under exact heavy-atom budget."""
        rem_total = sum(rem_heavy.values())
        if max_new_tokens is None:
            max_new_tokens = min(140, max(24, rem_total * 4 + 16))

        prompt_ids = self.tokenizer.encode(prefix_safe, add_bos=True, add_eos=False)
        if len(prompt_ids) + max_new_tokens >= self.model.n_positions:
            max_new_tokens = max(8, self.model.n_positions - len(prompt_ids) - 2)

        E = len(self.elem_list)
        V = self.model.vocab_size
        B = int(num_samples)

        # Remaining budget tensor [B, E]
        rem_vec = torch.zeros((E,), dtype=torch.int16, device=self.device)
        for e, c in rem_heavy.items():
            if e in self.elem_to_idx:
                rem_vec[self.elem_to_idx[e]] = int(c)
            elif c > 0:
                # Unsupported heavy element in query formula
                return []
        rem = rem_vec.unsqueeze(0).repeat(B, 1)  # [B, E]

        # Static mask for elements with 0 total budget (speeds up inner loop)
        zero_elems = (rem_vec == 0)  # [E]
        static_forbidden = self.base_mask | (self.tok_cost[:, zero_elems].sum(dim=1) > 0)

        # Prefill KV cache on single prompt, then expand to batch B
        p_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        logits0, past_kvs = self.model(p_tensor, past_kvs=None)
        past_kvs = [
            (k.expand(B, -1, -1, -1).contiguous(), v.expand(B, -1, -1, -1).contiguous())
            for k, v in past_kvs
        ]
        next_logits = logits0[:, -1, :].expand(B, -1).clone()

        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))

        eos_id = self.tokenizer.eos_id
        dot_id = self.tokenizer.dot_id
        finished = torch.zeros(B, dtype=torch.bool, device=self.device)
        paren_depth = torch.zeros(B, dtype=torch.int16, device=self.device)
        generated: list[list[int]] = [list(prompt_ids) for _ in range(B)]

        # Track open ring-closure digits from prefix
        init_open_rings: set[str] = set()
        for tid in prompt_ids:
            for rs in self.ring_tid_to_strs.get(tid, ()):
                if rs in init_open_rings:
                    init_open_rings.remove(rs)
                else:
                    init_open_rings.add(rs)
        open_rings: list[set[str]] = [set(init_open_rings) for _ in range(B)]

        for step in range(max_new_tokens):
            # Mask tokens exceeding remaining budget for any element: [B, V]
            exceeds = (self.tok_cost.unsqueeze(0) > rem.unsqueeze(1)).any(dim=2)  # [B, V]
            mask = exceeds | static_forbidden.unsqueeze(0)

            rem_sum = rem.sum(dim=1)  # [B]
            # Gate EOS: forbid EOS while heavy atoms remain OR parens are open
            forbid_eos = (rem_sum > 0) | (paren_depth > 0)
            mask[:, eos_id] = mask[:, eos_id] | forbid_eos

            # Paren discipline: no ')' when depth == 0; no '.' when depth > 0
            no_close = (paren_depth == 0)
            if no_close.any():
                mask[no_close] = mask[no_close] | self.close_paren_mask.unsqueeze(0)
            has_open = (paren_depth > 0)
            if has_open.any():
                mask[has_open, dot_id] = True

            # Clean termination when rem_sum == 0: ONLY allow closing open rings, ')', or EOS!
            no_atoms_left = (rem_sum == 0) & (~finished)
            if no_atoms_left.any():
                for b in torch.nonzero(no_atoms_left, as_tuple=False).squeeze(1).tolist():
                    mask[b, :] = True
                    p_d = int(paren_depth[b].item())
                    o_r = open_rings[b]
                    if o_r:
                        for rs in o_r:
                            rtid = self.ring_str_to_tid.get(rs)
                            if rtid is not None:
                                mask[b, rtid] = False
                    if p_d > 0:
                        mask[b, self.close_paren_id] = False
                    if p_d == 0 and not o_r:
                        mask[b, eos_id] = False
                    elif mask[b].all():
                        mask[b, eos_id] = False

            # Apply mask; if any row is completely masked (dead end), allow EOS
            all_masked = mask.all(dim=1)
            if all_masked.any():
                mask[all_masked, eos_id] = False

            scaled = next_logits / max(1e-4, float(temperature))
            scaled = scaled.masked_fill(mask, float("-inf"))

            # Top-p (nucleus) filtering
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = cum_probs > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                probs_sorted = F.softmax(sorted_logits, dim=-1)
                picked_pos = torch.multinomial(probs_sorted, num_samples=1, generator=gen)
                nxt = sorted_idx.gather(-1, picked_pos).squeeze(1)
            else:
                probs = F.softmax(scaled, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(1)

            nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
            newly_active = ~finished
            if newly_active.any():
                rem[newly_active] = (rem[newly_active] - self.tok_cost[nxt[newly_active]]).clamp(min=0)
                paren_depth[newly_active] = (
                    paren_depth[newly_active] + self.tok_pdelta[nxt[newly_active]]
                ).clamp(min=0)

            nxt_list = nxt.tolist()
            fin_list = finished.tolist()
            for b in range(B):
                if not fin_list[b]:
                    tid = nxt_list[b]
                    for rs in self.ring_tid_to_strs.get(tid, ()):
                        if rs in open_rings[b]:
                            open_rings[b].remove(rs)
                        else:
                            open_rings[b].add(rs)
                    generated[b].append(tid)
            finished = finished | (nxt == eos_id)

            if finished.all():
                break

            logits_step, past_kvs = self.model(nxt.unsqueeze(1), past_kvs=past_kvs)
            next_logits = logits_step[:, -1, :]

        return [self.tokenizer.decode(seq) for seq in generated]

    def generate_for_molecule(
        self,
        query_formula: str,
        seed_smiles: list[str],
        samples_per_prompt: int = 16,
        max_prompts: int = 6,
        include_unconditional: bool = True,
        temperature: float = 0.9,
        top_p: float = 0.95,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Generate exact-formula valid unique candidates for one molecule."""
        prompts = build_safe_prompts_from_seeds(
            query_formula, seed_smiles, max_prompts=max_prompts
        )
        target_heavy = parse_heavy_formula(query_formula)
        if include_unconditional and target_heavy:
            prompts.append({
                "mode": "unconditional",
                "prefix": "",
                "used_heavy": {},
                "rem_heavy": target_heavy,
                "seed_rank": -1,
                "n_attach": 0,
            })

        n_samples = 0
        n_valid = 0
        n_exact_formula = 0
        by_ik14: dict[str, dict[str, Any]] = {}
        mode_stats: dict[str, dict[str, int]] = {}

        for pidx, pr in enumerate(prompts):
            mode = pr["mode"]
            ms = mode_stats.setdefault(mode, {"n_prompts": 0, "n_samples": 0, "n_valid": 0, "n_exact_formula": 0})
            ms["n_prompts"] += 1
            raw_list = self.sample_from_prefix(
                query_formula=query_formula,
                prefix_safe=pr["prefix"],
                rem_heavy=pr["rem_heavy"],
                num_samples=samples_per_prompt,
                temperature=temperature,
                top_p=top_p,
                seed=seed + pidx * 1009,
            )
            for s in raw_list:
                n_samples += 1
                ms["n_samples"] += 1
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    continue
                # Reject disconnected fragments (unclosed SAFE ring digits)
                if len(Chem.GetMolFrags(mol)) != 1:
                    continue
                n_valid += 1
                ms["n_valid"] += 1
                fm = rdMolDescriptors.CalcMolFormula(mol)
                if fm != query_formula:
                    continue
                n_exact_formula += 1
                ms["n_exact_formula"] += 1
                can_smi = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
                ik = Chem.MolToInchiKey(mol)
                ik14 = ik[:14]
                if ik14 not in by_ik14:
                    by_ik14[ik14] = {
                        "smiles": can_smi,
                        "ik14": ik14,
                        "inchikey": ik,
                        "mode": mode,
                        "seed_rank": pr["seed_rank"],
                        "count": 1,
                    }
                else:
                    by_ik14[ik14]["count"] += 1

        candidates = sorted(by_ik14.values(), key=lambda x: (-x["count"], x["ik14"]))
        return {
            "n_prompts": len(prompts),
            "n_samples": n_samples,
            "n_valid": n_valid,
            "n_exact_formula": n_exact_formula,
            "n_unique": len(candidates),
            "mode_stats": mode_stats,
            "candidates": candidates,
        }

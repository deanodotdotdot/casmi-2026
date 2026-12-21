// High-throughput C++20 exact-formula molecular graph mutator for Tier-1 candidate generation.
//
// Implements 9 exact-formula unary chemical graph moves directly on RDKit::RWMol/ROMol:
//   0: relocate            (bit 0)
//   1: flip_ester          (bit 1)
//   2: flip_amide          (bit 2)
//   3: carbonyl_shift      (bit 3)
//   4: alkene_shift        (bit 4)
//   5: ring_hetero_swap    (bit 5)
//   6: cyclize_unsat       (bit 6)
//   7: ring_open_to_unsat  (bit 7)
//   8: ring_resize_56      (bit 8)
//
// Invariants enforced on EVERY emitted structure:
//   - 1 connected component (no '.' fragments)
//   - RDKit-sanitized and re-parse verified (0 invalid SMILES)
//   - Stereo-free canonical SMILES (no '@', '/', '\\')
//   - 100% exact molecular formula preserved (CalcMolFormula(product) == CalcMolFormula(parent))
//   - Deterministic per-seed generation and thread-count-independent output ordering.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <queue>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <GraphMol/Descriptors/MolDescriptors.h>
#include <GraphMol/GraphMol.h>
#include <GraphMol/MolOps.h>
#include <GraphMol/RingInfo.h>
#include <GraphMol/SmilesParse/SmilesParse.h>
#include <GraphMol/SmilesParse/SmilesWrite.h>

namespace fast_mutator {

using namespace RDKit;

enum MoveId : uint8_t {
  MOVE_RELOCATE = 0,
  MOVE_FLIP_ESTER = 1,
  MOVE_FLIP_AMIDE = 2,
  MOVE_CARBONYL_SHIFT = 3,
  MOVE_ALKENE_SHIFT = 4,
  MOVE_RING_HETERO_SWAP = 5,
  MOVE_CYCLIZE_UNSAT = 6,
  MOVE_RING_OPEN_TO_UNSAT = 7,
  MOVE_RING_RESIZE_56 = 8,
  NUM_MOVES = 9,
};

constexpr uint32_t ALL_MOVES_MASK = (1u << NUM_MOVES) - 1u;

struct MutatorConfig {
  uint32_t move_mask = ALL_MOVES_MASK;
  int max_products_per_seed = 600;
  int max_group = 12;
  int max_ring = 7;
  int carbonyl_reach = 2;
  bool keep_mol = false;  // When true, retains parsed canonical ROMol for fused featurization
};

struct MutatedProduct {
  std::string smiles;
  uint8_t move_id = 0;
  std::unique_ptr<ROMol> mol;  // Populated iff cfg.keep_mol == true
};

// Compact exact atom-count signature (atomic numbers 0..118 + total charge).
struct FormulaSig {
  std::array<int16_t, 120> elem{};
  int32_t total_charge = 0;

  bool operator==(const FormulaSig &o) const {
    return total_charge == o.total_charge && elem == o.elem;
  }
};

inline FormulaSig compute_formula_sig(const ROMol &mol) {
  FormulaSig sig;
  const unsigned int na = mol.getNumAtoms();
  for (unsigned int i = 0; i < na; ++i) {
    const Atom *a = mol.getAtomWithIdx(i);
    int z = a->getAtomicNum();
    if (z > 0 && z < 120) {
      sig.elem[z]++;
    }
    sig.elem[1] += static_cast<int16_t>(a->getTotalNumHs(false));
    sig.total_charge += a->getFormalCharge();
  }
  return sig;
}

inline bool is_single_component(const ROMol &mol) {
  const unsigned int na = mol.getNumAtoms();
  if (na <= 1) return na == 1;
  std::vector<uint8_t> vis(na, 0);
  std::vector<unsigned int> q;
  q.reserve(na);
  vis[0] = 1;
  q.push_back(0);
  size_t head = 0;
  while (head < q.size()) {
    unsigned int u = q[head++];
    for (const auto &nb : mol.atomNeighbors(mol.getAtomWithIdx(u))) {
      unsigned int v = nb->getIdx();
      if (!vis[v]) {
        vis[v] = 1;
        q.push_back(v);
      }
    }
  }
  return q.size() == na;
}

inline bool has_forbidden_smiles_token(const std::string &smi) {
  for (char c : smi) {
    if (c == '.' || c == '@' || c == '/' || c == '\\') {
      return true;
    }
  }
  return false;
}

inline std::unique_ptr<ROMol> prepare_seed_mol(const char *smiles, std::string &out_canon) {
  if (!smiles || !smiles[0]) return nullptr;
  std::unique_ptr<ROMol> m;
  try {
    m.reset(SmilesToMol(smiles));
  } catch (const std::bad_alloc &) {
    throw;
  } catch (...) {
    return nullptr;
  }
  if (!m || m->getNumAtoms() == 0 || !is_single_component(*m)) {
    return nullptr;
  }
  try {
    MolOps::removeStereochemistry(*m);
    out_canon = MolToSmiles(*m, false, false, -1, true);
  } catch (const std::bad_alloc &) {
    throw;
  } catch (...) {
    return nullptr;
  }
  if (out_canon.empty() || has_forbidden_smiles_token(out_canon)) {
    return nullptr;
  }
  std::unique_ptr<ROMol> m2;
  try {
    m2.reset(SmilesToMol(out_canon));
  } catch (const std::bad_alloc &) {
    throw;
  } catch (...) {
    return nullptr;
  }
  if (!m2 || !is_single_component(*m2)) {
    return nullptr;
  }
  return m2;
}

inline bool is_explicit_h_atom(const Atom *atom) {
  return atom->getNoImplicit() || (atom->getIsAromatic() && atom->getAtomicNum() != 6);
}

inline void give_h(Atom *atom) {
  if (is_explicit_h_atom(atom)) {
    atom->setNumExplicitHs(atom->getNumExplicitHs() + 1);
    atom->setNoImplicit(true);
  }
}

inline bool take_h(Atom *atom) {
  if (is_explicit_h_atom(atom)) {
    unsigned int n = atom->getNumExplicitHs();
    if (n < 1) return false;
    atom->setNumExplicitHs(n - 1);
  }
  return true;
}

inline bool is_saturated_carbon(const ROMol &mol, const Atom *atom, int min_h) {
  if (atom->getAtomicNum() != 6 || atom->getIsAromatic() ||
      atom->getFormalCharge() != 0 || atom->getNoImplicit() ||
      static_cast<int>(atom->getTotalNumHs()) < min_h) {
    return false;
  }
  for (const auto &b : mol.atomBonds(atom)) {
    if (b->getBondType() != Bond::SINGLE) return false;
  }
  return true;
}

inline bool site_ok(const Atom *anchor, const Atom *site) {
  if (site->getFormalCharge() != 0 || site->getTotalNumHs() < 1) return false;
  int zs = site->getAtomicNum();
  if (anchor->getAtomicNum() == 6) {
    return zs == 6 || zs == 7 || zs == 8 || zs == 16;
  }
  return zs == 6;
}

// Fast all-pairs shortest-path topological distance matrix (int16_t, n x n).
inline std::vector<int16_t> compute_dist_matrix(const ROMol &mol) {
  const unsigned int na = mol.getNumAtoms();
  constexpr int16_t INF = 10000;
  std::vector<int16_t> dm(static_cast<size_t>(na) * na, INF);
  std::vector<unsigned int> q(na);
  for (unsigned int src = 0; src < na; ++src) {
    int16_t *row = dm.data() + static_cast<size_t>(src) * na;
    row[src] = 0;
    size_t head = 0, tail = 0;
    q[tail++] = src;
    while (head < tail) {
      unsigned int u = q[head++];
      int16_t du = row[u];
      for (const auto &nb : mol.atomNeighbors(mol.getAtomWithIdx(u))) {
        unsigned int v = nb->getIdx();
        if (row[v] == INF) {
          row[v] = static_cast<int16_t>(du + 1);
          q[tail++] = v;
        }
      }
    }
  }
  return dm;
}

// Validate edited RWMol, verify 1 component + exact formula, and emit stereo-free canonical SMILES.
inline bool finish_product(RWMol &rw,
                           const FormulaSig &want_sig,
                           const std::string &want_formula,
                           bool keep_mol,
                           std::unordered_set<std::string> &seen,
                           uint8_t move_id,
                           std::vector<MutatedProduct> &out) {
  try {
    MolOps::sanitizeMol(rw);
  } catch (const std::bad_alloc &) {
    throw;
  } catch (...) {
    return false;
  }
  if (!is_single_component(rw)) return false;
  if (!(compute_formula_sig(rw) == want_sig)) return false;

  std::string smi;
  try {
    MolOps::removeStereochemistry(rw);
    smi = MolToSmiles(rw, false, false, -1, true);
  } catch (const std::bad_alloc &) {
    throw;
  } catch (...) {
    return false;
  }
  if (smi.empty() || has_forbidden_smiles_token(smi)) return false;
  if (seen.find(smi) != seen.end()) return false;

  // Re-parse verification guarantees 0 invalid SMILES and 0 CalcMolFormula mismatches
  std::unique_ptr<ROMol> m2;
  try {
    m2.reset(SmilesToMol(smi));
  } catch (const std::bad_alloc &) {
    throw;
  } catch (...) {
    return false;
  }
  if (!m2 || !is_single_component(*m2)) return false;
  if (!(compute_formula_sig(*m2) == want_sig)) return false;
  std::string form;
  try {
    form = Descriptors::calcMolFormula(*m2);
  } catch (const std::bad_alloc &) {
    throw;
  } catch (...) {
    return false;
  }
  if (form != want_formula) return false;

  std::string canon;
  try {
    canon = MolToSmiles(*m2, false, false, -1, true);
  } catch (const std::bad_alloc &) {
    throw;
  } catch (...) {
    return false;
  }
  if (canon.empty() || has_forbidden_smiles_token(canon)) return false;
  if (!seen.insert(canon).second) return false;

  MutatedProduct prod;
  prod.smiles = std::move(canon);
  prod.move_id = move_id;
  if (keep_mol) {
    prod.mol = std::move(m2);
  }
  out.push_back(std::move(prod));
  return true;
}

// -----------------------------------------------------------------------------
// Individual exact-formula moves (order matches operators.py::expand_parent)
// -----------------------------------------------------------------------------

inline void run_cyclize_unsat(const ROMol &mol,
                              const std::vector<int16_t> &dm,
                              const FormulaSig &want_sig,
                              const std::string &want_formula,
                              const MutatorConfig &cfg,
                              std::unordered_set<std::string> &seen,
                              std::vector<MutatedProduct> &out) {
  const unsigned int na = mol.getNumAtoms();
  const unsigned int nb = mol.getNumBonds();
  for (unsigned int bi = 0; bi < nb; ++bi) {
    if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
    const Bond *b = mol.getBondWithIdx(bi);
    if (b->getBondType() != Bond::DOUBLE || b->getIsAromatic()) continue;
    unsigned int u = b->getBeginAtomIdx();
    unsigned int v = b->getEndAtomIdx();
    unsigned int pairs[2][2] = {{u, v}, {v, u}};
    for (int p = 0; p < 2; ++p) {
      unsigned int a_idx = pairs[p][0];
      unsigned int b_idx = pairs[p][1];
      const Atom *aa = mol.getAtomWithIdx(a_idx);
      const Atom *ba = mol.getAtomWithIdx(b_idx);
      if (aa->getAtomicNum() != 6 || aa->getFormalCharge() != 0 || ba->getFormalCharge() != 0) continue;
      int zb = ba->getAtomicNum();
      if (zb != 6 && zb != 8) continue;
      const int16_t *drow = dm.data() + static_cast<size_t>(a_idx) * na;
      for (unsigned int d_idx = 0; d_idx < na; ++d_idx) {
        if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
        if (d_idx == a_idx || d_idx == b_idx) continue;
        int16_t dist = drow[d_idx];
        if (dist != 4 && dist != 5) continue;
        if (mol.getBondBetweenAtoms(a_idx, d_idx) != nullptr) continue;
        const Atom *da = mol.getAtomWithIdx(d_idx);
        if (da->getFormalCharge() != 0 || da->getTotalNumHs() < 1) continue;
        int zd = da->getAtomicNum();
        if (zd != 6 && zd != 7 && zd != 8 && zd != 16) continue;

        RWMol rw(mol);
        rw.getBondBetweenAtoms(a_idx, b_idx)->setBondType(Bond::SINGLE);
        give_h(rw.getAtomWithIdx(b_idx));
        if (!take_h(rw.getAtomWithIdx(d_idx))) continue;
        rw.addBond(a_idx, d_idx, Bond::SINGLE);
        finish_product(rw, want_sig, want_formula, cfg.keep_mol, seen, MOVE_CYCLIZE_UNSAT, out);
      }
    }
  }
}

inline void run_ring_open_to_unsat(const ROMol &mol,
                                   const FormulaSig &want_sig,
                                   const std::string &want_formula,
                                   const MutatorConfig &cfg,
                                   std::unordered_set<std::string> &seen,
                                   std::vector<MutatedProduct> &out) {
  const RingInfo *ri = mol.getRingInfo();
  const unsigned int nb = mol.getNumBonds();
  for (unsigned int bi = 0; bi < nb; ++bi) {
    if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
    const Bond *b = mol.getBondWithIdx(bi);
    if (ri->numBondRings(bi) == 0 || ri->isBondInRingOfSize(bi, 3) ||
        b->getIsAromatic() || b->getBondType() != Bond::SINGLE) {
      continue;
    }
    unsigned int u = b->getBeginAtomIdx();
    unsigned int v = b->getEndAtomIdx();
    const Atom *ua = mol.getAtomWithIdx(u);
    const Atom *va = mol.getAtomWithIdx(v);
    if (ua->getFormalCharge() != 0 || va->getFormalCharge() != 0) continue;

    unsigned int pairs[2][2] = {{u, v}, {v, u}};
    for (int p = 0; p < 2; ++p) {
      unsigned int a_idx = pairs[p][0];
      unsigned int other_idx = pairs[p][1];
      const Atom *aa = mol.getAtomWithIdx(a_idx);
      if (aa->getAtomicNum() != 6 || aa->getIsAromatic()) continue;
      for (const auto &nb_atom : mol.atomNeighbors(aa)) {
        if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
        unsigned int w_idx = nb_atom->getIdx();
        if (w_idx == other_idx) continue;
        const Bond *wb = mol.getBondBetweenAtoms(a_idx, w_idx);
        if (!wb || wb->getBondType() != Bond::SINGLE || wb->getIsAromatic()) continue;
        if (nb_atom->getFormalCharge() != 0 || nb_atom->getIsAromatic() ||
            nb_atom->getTotalNumHs() < 1) {
          continue;
        }
        int zw = nb_atom->getAtomicNum();
        if (zw != 6 && zw != 7 && zw != 8) continue;

        RWMol rw(mol);
        rw.removeBond(u, v);
        give_h(rw.getAtomWithIdx(other_idx));
        if (!take_h(rw.getAtomWithIdx(w_idx))) continue;
        rw.getBondBetweenAtoms(a_idx, w_idx)->setBondType(Bond::DOUBLE);
        finish_product(rw, want_sig, want_formula, cfg.keep_mol, seen, MOVE_RING_OPEN_TO_UNSAT, out);
      }
    }
  }
}

inline void run_ring_resize_56(const ROMol &mol,
                               const FormulaSig &want_sig,
                               const std::string &want_formula,
                               const MutatorConfig &cfg,
                               std::unordered_set<std::string> &seen,
                               std::vector<MutatedProduct> &out) {
  const RingInfo *ri = mol.getRingInfo();
  const auto &atom_rings = ri->atomRings();
  if (atom_rings.empty()) return;
  const unsigned int na = mol.getNumAtoms();

  // 1. 5-ring + exocyclic saturated carbon -> 6-ring expansion
  for (const auto &ring : atom_rings) {
    if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
    if (ring.size() != 5) continue;
    std::vector<uint8_t> in_r(na, 0);
    for (int idx : ring) in_r[idx] = 1;
    for (size_t i = 0; i < 5; ++i) {
      int u = ring[i];
      const Atom *ua = mol.getAtomWithIdx(u);
      if (ua->getIsAromatic() || ua->getFormalCharge() != 0) continue;
      std::vector<int> exo_xs;
      for (const auto &nb : mol.atomNeighbors(ua)) {
        int x = static_cast<int>(nb->getIdx());
        if (ri->numAtomRings(x) == 0 && !in_r[x] && is_saturated_carbon(mol, nb, 1)) {
          const Bond *ux = mol.getBondBetweenAtoms(u, x);
          if (ux && ux->getBondType() == Bond::SINGLE) {
            exo_xs.push_back(x);
          }
        }
      }
      if (exo_xs.empty()) continue;
      int vs[2] = {ring[(i + 4) % 5], ring[(i + 1) % 5]};
      for (int vi = 0; vi < 2; ++vi) {
        int v = vs[vi];
        const Bond *uv = mol.getBondBetweenAtoms(u, v);
        if (!uv || uv->getBondType() != Bond::SINGLE || uv->getIsAromatic()) continue;
        const Atom *va = mol.getAtomWithIdx(v);
        if (va->getFormalCharge() != 0 || va->getIsAromatic()) continue;
        for (int x : exo_xs) {
          if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
          if (mol.getBondBetweenAtoms(x, v) != nullptr) continue;
          RWMol rw(mol);
          rw.removeBond(u, v);
          give_h(rw.getAtomWithIdx(u));
          if (!take_h(rw.getAtomWithIdx(x))) continue;
          rw.addBond(x, v, Bond::SINGLE);
          finish_product(rw, want_sig, want_formula, cfg.keep_mol, seen, MOVE_RING_RESIZE_56, out);
        }
      }
    }
  }

  // 2. 6-ring -> 5-ring + exocyclic carbon contraction
  for (const auto &ring : atom_rings) {
    if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
    if (ring.size() != 6) continue;
    for (size_t i = 0; i < 6; ++i) {
      if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
      int u = ring[(i + 5) % 6];
      int x = ring[i];
      int v = ring[(i + 1) % 6];
      const Bond *ux = mol.getBondBetweenAtoms(u, x);
      const Bond *xv = mol.getBondBetweenAtoms(x, v);
      if (!ux || !xv) continue;
      if (ux->getBondType() != Bond::SINGLE || xv->getBondType() != Bond::SINGLE) continue;
      if (ux->getIsAromatic() || xv->getIsAromatic()) continue;
      if (mol.getBondBetweenAtoms(u, v) != nullptr) continue;
      const Atom *ua = mol.getAtomWithIdx(u);
      const Atom *xa = mol.getAtomWithIdx(x);
      const Atom *va = mol.getAtomWithIdx(v);
      if (ua->getFormalCharge() != 0 || xa->getFormalCharge() != 0 || va->getFormalCharge() != 0 ||
          ua->getTotalNumHs() < 1 || xa->getAtomicNum() != 6 ||
          ua->getIsAromatic() || va->getIsAromatic()) {
        continue;
      }
      RWMol rw(mol);
      rw.removeBond(x, v);
      give_h(rw.getAtomWithIdx(x));
      if (!take_h(rw.getAtomWithIdx(u))) continue;
      rw.addBond(u, v, Bond::SINGLE);
      finish_product(rw, want_sig, want_formula, cfg.keep_mol, seen, MOVE_RING_RESIZE_56, out);
    }
  }

  // 3. Fused 5+7 <-> 6+6 shared-bond shift
  const size_t n_rings = atom_rings.size();
  for (size_t r1_idx = 0; r1_idx < n_rings; ++r1_idx) {
    for (size_t r2_idx = r1_idx + 1; r2_idx < n_rings; ++r2_idx) {
      if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
      const auto &r1 = atom_rings[r1_idx];
      const auto &r2 = atom_rings[r2_idx];
      size_t s1 = std::min(r1.size(), r2.size());
      size_t s2 = std::max(r1.size(), r2.size());
      if (!((s1 == 5 && s2 == 7) || (s1 == 6 && s2 == 6))) continue;
      std::vector<int> shared;
      for (int a : r1) {
        if (std::find(r2.begin(), r2.end(), a) != r2.end()) {
          shared.push_back(a);
        }
      }
      if (shared.size() != 2) continue;
      std::sort(shared.begin(), shared.end());
      int a = shared[0], b = shared[1];
      const Bond *ab = mol.getBondBetweenAtoms(a, b);
      if (!ab || ab->getBondType() != Bond::SINGLE || ab->getIsAromatic()) continue;
      const Atom *aa = mol.getAtomWithIdx(a);
      const Atom *ba = mol.getAtomWithIdx(b);
      if (aa->getFormalCharge() != 0 || ba->getFormalCharge() != 0) continue;

      const std::vector<int> *targets[2] = {nullptr, nullptr};
      int n_targets = 0;
      if (s1 == 5 && s2 == 7) {
        targets[n_targets++] = (r1.size() == 7) ? &r1 : &r2;
      } else {
        targets[n_targets++] = &r1;
        targets[n_targets++] = &r2;
      }
      for (int ti = 0; ti < n_targets; ++ti) {
        const auto &tr = *targets[ti];
        std::vector<uint8_t> in_tr(na, 0);
        for (int idx : tr) in_tr[idx] = 1;
        int ends[2][2] = {{a, b}, {b, a}};
        for (int ei = 0; ei < 2; ++ei) {
          int end1 = ends[ei][0], end2 = ends[ei][1];
          for (const auto &nb : mol.atomNeighbors(mol.getAtomWithIdx(end2))) {
            if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
            int c = static_cast<int>(nb->getIdx());
            if (c == end1 || !in_tr[c]) continue;
            if (mol.getBondBetweenAtoms(end1, c) != nullptr) continue;
            if (nb->getFormalCharge() != 0 || nb->getIsAromatic() || nb->getTotalNumHs() < 1) continue;
            int zc = nb->getAtomicNum();
            if (zc != 6 && zc != 7) continue;
            RWMol rw(mol);
            rw.removeBond(a, b);
            give_h(rw.getAtomWithIdx(end2));
            if (!take_h(rw.getAtomWithIdx(c))) continue;
            rw.addBond(end1, c, Bond::SINGLE);
            finish_product(rw, want_sig, want_formula, cfg.keep_mol, seen, MOVE_RING_RESIZE_56, out);
          }
        }
      }
    }
  }
}

// Direct C++ matcher for ester & amide flip matching Python `mutator.py` order:
// enumerates ALL ester flips before ALL amide flips so `max_products_per_seed` caps
// produce 100% identical candidate sets between native C++ and Python fallback.
//   flip_ester: [#6:1]-[CX3:2](=[OX1])-[OX2:4]-[#6:5]
//   flip_amide: [#6:1]-[CX3:2](=[OX1])-[NX3;+0:4]-[#6:5]
inline void run_flips_of_kind(const ROMol &mol,
                              uint8_t target_move,
                              const FormulaSig &want_sig,
                              const std::string &want_formula,
                              const MutatorConfig &cfg,
                              std::unordered_set<std::string> &seen,
                              std::vector<MutatedProduct> &out) {
  const unsigned int na = mol.getNumAtoms();
  for (unsigned int c2 = 0; c2 < na; ++c2) {
    if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
    const Atom *ac2 = mol.getAtomWithIdx(c2);
    if (ac2->getAtomicNum() != 6 || ac2->getIsAromatic() || ac2->getTotalDegree() != 3) continue;

    bool has_carbonyl_o = false;
    int c1_list[4], n_c1 = 0;
    int x4_list[4], n_x4 = 0;

    for (const auto &b : mol.atomBonds(ac2)) {
      const Atom *other = b->getOtherAtom(ac2);
      auto bt = b->getBondType();
      int zo = other->getAtomicNum();
      if (bt == Bond::DOUBLE) {
        if (zo == 8 && !other->getIsAromatic() && other->getTotalDegree() == 1) {
          has_carbonyl_o = true;
        }
      } else if (bt == Bond::SINGLE) {
        if (zo == 6 && n_c1 < 4) {
          c1_list[n_c1++] = static_cast<int>(other->getIdx());
        } else if (target_move == MOVE_FLIP_ESTER && zo == 8 && !other->getIsAromatic() &&
                   other->getTotalDegree() == 2 && n_x4 < 4) {
          x4_list[n_x4++] = static_cast<int>(other->getIdx());
        } else if (target_move == MOVE_FLIP_AMIDE && zo == 7 && !other->getIsAromatic() &&
                   other->getTotalDegree() == 3 && other->getFormalCharge() == 0 && n_x4 < 4) {
          x4_list[n_x4++] = static_cast<int>(other->getIdx());
        }
      }
    }
    if (!has_carbonyl_o || n_c1 == 0 || n_x4 == 0) continue;

    // Sort neighbor lists by atom index for deterministic match ordering
    std::sort(c1_list, c1_list + n_c1);
    std::sort(x4_list, x4_list + n_x4);

    for (int ci = 0; ci < n_c1; ++ci) {
      int a1 = c1_list[ci];
      for (int xi = 0; xi < n_x4; ++xi) {
        int x4 = x4_list[xi];
        if (a1 == x4) continue;
        const Atom *ax4 = mol.getAtomWithIdx(x4);
        int c5_list[4], n_c5 = 0;
        for (const auto &bx : mol.atomBonds(ax4)) {
          if (bx->getBondType() != Bond::SINGLE) continue;
          const Atom *ac5 = bx->getOtherAtom(ax4);
          int c5 = static_cast<int>(ac5->getIdx());
          if (c5 != static_cast<int>(c2) && ac5->getAtomicNum() == 6 && n_c5 < 4) {
            c5_list[n_c5++] = c5;
          }
        }
        std::sort(c5_list, c5_list + n_c5);
        for (int c5i = 0; c5i < n_c5; ++c5i) {
          if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
          int c5 = c5_list[c5i];
          if (a1 == c5) continue;
          if (mol.getBondBetweenAtoms(a1, x4) != nullptr ||
              mol.getBondBetweenAtoms(c2, c5) != nullptr) {
            continue;
          }
          RWMol rw(mol);
          rw.removeBond(a1, c2);
          rw.removeBond(x4, c5);
          rw.addBond(a1, x4, Bond::SINGLE);
          rw.addBond(c2, c5, Bond::SINGLE);
          finish_product(rw, want_sig, want_formula, cfg.keep_mol, seen, target_move, out);
        }
      }
    }
  }
}

inline void run_flips(const ROMol &mol,
                      const FormulaSig &want_sig,
                      const std::string &want_formula,
                      const MutatorConfig &cfg,
                      std::unordered_set<std::string> &seen,
                      std::vector<MutatedProduct> &out) {
  if (cfg.move_mask & (1u << MOVE_FLIP_ESTER)) {
    run_flips_of_kind(mol, MOVE_FLIP_ESTER, want_sig, want_formula, cfg, seen, out);
  }
  if (cfg.move_mask & (1u << MOVE_FLIP_AMIDE)) {
    run_flips_of_kind(mol, MOVE_FLIP_AMIDE, want_sig, want_formula, cfg, seen, out);
  }
}

inline void run_carbonyl_shifts(const ROMol &mol,
                                const std::vector<int16_t> &dm,
                                const FormulaSig &want_sig,
                                const std::string &want_formula,
                                const MutatorConfig &cfg,
                                std::unordered_set<std::string> &seen,
                                std::vector<MutatedProduct> &out) {
  const unsigned int na = mol.getNumAtoms();
  const unsigned int nb = mol.getNumBonds();
  for (unsigned int bi = 0; bi < nb; ++bi) {
    if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
    const Bond *b = mol.getBondWithIdx(bi);
    if (b->getBondType() != Bond::DOUBLE) continue;
    unsigned int u = b->getBeginAtomIdx();
    unsigned int v = b->getEndAtomIdx();
    unsigned int pairs[2][2] = {{u, v}, {v, u}};
    for (int p = 0; p < 2; ++p) {
      unsigned int c1 = pairs[p][0];
      unsigned int o = pairs[p][1];
      const Atom *ca = mol.getAtomWithIdx(c1);
      const Atom *oa = mol.getAtomWithIdx(o);
      if (ca->getAtomicNum() != 6 || ca->getIsAromatic() ||
          oa->getAtomicNum() != 8 || oa->getDegree() != 1) {
        continue;
      }
      bool all_c_nbs = true;
      for (const auto &nb_atom : mol.atomNeighbors(ca)) {
        if (nb_atom->getIdx() != o && nb_atom->getAtomicNum() != 6) {
          all_c_nbs = false;
          break;
        }
      }
      if (!all_c_nbs) continue;
      const int16_t *drow = dm.data() + static_cast<size_t>(c1) * na;
      for (unsigned int c2 = 0; c2 < na; ++c2) {
        if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
        if (c2 == c1) continue;
        int16_t dist = drow[c2];
        if (dist < 1 || dist > cfg.carbonyl_reach) continue;
        if (!is_saturated_carbon(mol, mol.getAtomWithIdx(c2), 2)) continue;
        RWMol rw(mol);
        rw.removeBond(c1, o);
        rw.addBond(c2, o, Bond::DOUBLE);
        finish_product(rw, want_sig, want_formula, cfg.keep_mol, seen, MOVE_CARBONYL_SHIFT, out);
      }
    }
  }
}

inline void run_alkene_shifts(const ROMol &mol,
                              const FormulaSig &want_sig,
                              const std::string &want_formula,
                              const MutatorConfig &cfg,
                              std::unordered_set<std::string> &seen,
                              std::vector<MutatedProduct> &out) {
  const unsigned int nb = mol.getNumBonds();
  for (unsigned int bi = 0; bi < nb; ++bi) {
    if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
    const Bond *b = mol.getBondWithIdx(bi);
    if (b->getBondType() != Bond::DOUBLE || b->getIsAromatic()) continue;
    unsigned int u = b->getBeginAtomIdx();
    unsigned int v = b->getEndAtomIdx();
    unsigned int pairs[2][2] = {{u, v}, {v, u}};
    for (int p = 0; p < 2; ++p) {
      unsigned int a = pairs[p][0];
      unsigned int bb = pairs[p][1];
      const Atom *aa = mol.getAtomWithIdx(a);
      const Atom *ba = mol.getAtomWithIdx(bb);
      if (aa->getAtomicNum() != 6 || ba->getAtomicNum() != 6 ||
          aa->getNoImplicit() || ba->getNoImplicit()) {
        continue;
      }
      for (const auto &nb_atom : mol.atomNeighbors(ba)) {
        if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
        unsigned int c = nb_atom->getIdx();
        if (c == a || !is_saturated_carbon(mol, nb_atom, 1)) continue;
        RWMol rw(mol);
        rw.getBondBetweenAtoms(a, bb)->setBondType(Bond::SINGLE);
        rw.getBondBetweenAtoms(bb, c)->setBondType(Bond::DOUBLE);
        finish_product(rw, want_sig, want_formula, cfg.keep_mol, seen, MOVE_ALKENE_SHIFT, out);
      }
    }
  }
}

inline void run_ring_hetero_swaps(const ROMol &mol,
                                  const FormulaSig &want_sig,
                                  const std::string &want_formula,
                                  const MutatorConfig &cfg,
                                  std::unordered_set<std::string> &seen,
                                  std::vector<MutatedProduct> &out) {
  const unsigned int na = mol.getNumAtoms();
  const auto &atom_rings = mol.getRingInfo()->atomRings();
  std::vector<uint8_t> done(static_cast<size_t>(na) * na, 0);
  for (const auto &ring : atom_rings) {
    if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
    if (static_cast<int>(ring.size()) > cfg.max_ring) continue;
    for (int x : ring) {
      const Atom *xa = mol.getAtomWithIdx(x);
      int zx = xa->getAtomicNum();
      if ((zx != 7 && zx != 8 && zx != 16) || xa->getFormalCharge() != 0) continue;
      for (int y : ring) {
        if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
        if (y == x) continue;
        const Atom *ya = mol.getAtomWithIdx(y);
        if (ya->getAtomicNum() != 6 || ya->getFormalCharge() != 0) continue;
        size_t key = static_cast<size_t>(x) * na + static_cast<size_t>(y);
        if (done[key]) continue;
        done[key] = 1;
        RWMol rw(mol);
        Atom *nx = rw.getAtomWithIdx(x);
        Atom *ny = rw.getAtomWithIdx(y);
        unsigned int hx = xa->getNumExplicitHs();
        bool nix = xa->getNoImplicit();
        nx->setAtomicNum(6);
        nx->setNumExplicitHs(0);
        nx->setNoImplicit(false);
        ny->setAtomicNum(zx);
        ny->setNumExplicitHs(hx);
        ny->setNoImplicit(nix);
        finish_product(rw, want_sig, want_formula, cfg.keep_mol, seen, MOVE_RING_HETERO_SWAP, out);
      }
    }
  }
}

inline void run_relocate(const ROMol &mol,
                         const FormulaSig &want_sig,
                         const std::string &want_formula,
                         const MutatorConfig &cfg,
                         std::unordered_set<std::string> &seen,
                         std::vector<MutatedProduct> &out) {
  const RingInfo *ri = mol.getRingInfo();
  const unsigned int na = mol.getNumAtoms();
  const unsigned int nb = mol.getNumBonds();
  std::vector<uint8_t> side_u(na);
  std::vector<unsigned int> q(na);

  for (unsigned int bi = 0; bi < nb; ++bi) {
    if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
    const Bond *b = mol.getBondWithIdx(bi);
    if (ri->numBondRings(bi) > 0 || b->getBondType() != Bond::SINGLE) continue;
    unsigned int u = b->getBeginAtomIdx();
    unsigned int v = b->getEndAtomIdx();

    // BFS from u without crossing (u, v)
    std::fill(side_u.begin(), side_u.end(), 0);
    side_u[u] = 1;
    size_t head = 0, tail = 0;
    q[tail++] = u;
    while (head < tail) {
      unsigned int x = q[head++];
      for (const auto &nb_atom : mol.atomNeighbors(mol.getAtomWithIdx(x))) {
        unsigned int y = nb_atom->getIdx();
        if ((x == u && y == v) || (x == v && y == u)) continue;
        if (!side_u[y]) {
          side_u[y] = 1;
          q[tail++] = y;
        }
      }
    }
    int nu = static_cast<int>(tail);
    int nv = static_cast<int>(na) - nu;
    if (nu == static_cast<int>(na) || nv == 0) continue;

    auto try_side = [&](unsigned int anchor, unsigned int site0, bool group_is_u) {
      const Atom *a_atom = mol.getAtomWithIdx(anchor);
      const Atom *s0_atom = mol.getAtomWithIdx(site0);
      if (a_atom->getFormalCharge() != 0 || s0_atom->getFormalCharge() != 0) return;
      for (unsigned int site = 0; site < na; ++site) {
        if (static_cast<int>(out.size()) >= cfg.max_products_per_seed) return;
        if (site == site0) continue;
        bool in_grp = group_is_u ? (side_u[site] != 0) : (side_u[site] == 0);
        if (in_grp) continue;
        const Atom *s_atom = mol.getAtomWithIdx(site);
        if (!site_ok(a_atom, s_atom)) continue;
        RWMol rw(mol);
        rw.removeBond(anchor, site0);
        give_h(rw.getAtomWithIdx(site0));
        if (!take_h(rw.getAtomWithIdx(site))) continue;
        rw.addBond(anchor, site, Bond::SINGLE);
        finish_product(rw, want_sig, want_formula, cfg.keep_mol, seen, MOVE_RELOCATE, out);
      }
    };

    if (nu <= cfg.max_group && nu <= nv) {
      try_side(u, v, true);
    }
    if (nv <= cfg.max_group && nv <= nu) {
      try_side(v, u, false);
    }
  }
}

// Expand one seed SMILES into deterministic exact-formula unary neighbors.
inline void expand_seed_smiles(const char *seed_smiles,
                               const MutatorConfig &cfg,
                               std::vector<MutatedProduct> &out) {
  out.clear();
  if (cfg.max_products_per_seed <= 0 || cfg.move_mask == 0) return;
  std::string self_smi;
  auto mol = prepare_seed_mol(seed_smiles, self_smi);
  if (!mol) return;

  if (!mol->getRingInfo()->isInitialized()) {
    MolOps::symmetrizeSSSR(*mol);
  }
  const FormulaSig want_sig = compute_formula_sig(*mol);
  std::string want_formula;
  try {
    want_formula = Descriptors::calcMolFormula(*mol);
  } catch (const std::bad_alloc &) {
    throw;
  } catch (...) {
    return;
  }

  std::unordered_set<std::string> seen;
  seen.reserve(static_cast<size_t>(std::min(cfg.max_products_per_seed, 1024)) * 2);
  seen.insert(self_smi);

  const bool need_dm =
      (cfg.move_mask & ((1u << MOVE_CYCLIZE_UNSAT) | (1u << MOVE_CARBONYL_SHIFT))) != 0;
  std::vector<int16_t> dm;
  if (need_dm) {
    dm = compute_dist_matrix(*mol);
  }

  if (cfg.move_mask & (1u << MOVE_CYCLIZE_UNSAT)) {
    run_cyclize_unsat(*mol, dm, want_sig, want_formula, cfg, seen, out);
  }
  if (cfg.move_mask & (1u << MOVE_RING_OPEN_TO_UNSAT)) {
    run_ring_open_to_unsat(*mol, want_sig, want_formula, cfg, seen, out);
  }
  if (cfg.move_mask & (1u << MOVE_RING_RESIZE_56)) {
    run_ring_resize_56(*mol, want_sig, want_formula, cfg, seen, out);
  }
  if (cfg.move_mask & ((1u << MOVE_FLIP_ESTER) | (1u << MOVE_FLIP_AMIDE))) {
    run_flips(*mol, want_sig, want_formula, cfg, seen, out);
  }
  if (cfg.move_mask & (1u << MOVE_CARBONYL_SHIFT)) {
    run_carbonyl_shifts(*mol, dm, want_sig, want_formula, cfg, seen, out);
  }
  if (cfg.move_mask & (1u << MOVE_ALKENE_SHIFT)) {
    run_alkene_shifts(*mol, want_sig, want_formula, cfg, seen, out);
  }
  if (cfg.move_mask & (1u << MOVE_RING_HETERO_SWAP)) {
    run_ring_hetero_swaps(*mol, want_sig, want_formula, cfg, seen, out);
  }
  if (cfg.move_mask & (1u << MOVE_RELOCATE)) {
    run_relocate(*mol, want_sig, want_formula, cfg, seen, out);
  }
}

}  // namespace fast_mutator

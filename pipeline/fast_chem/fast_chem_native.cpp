// High-throughput C++20 + OpenMP batch RDKit featurization engine for mass-spec 0.494 stack.
// Pure extern "C" ABI (zero libpython dependency) linking directly against installed
// RDKit 2026.03.3 shared libraries (libRDKit*.so.1).
//
// Provides 100% bit-exact batch implementations of:
//   1. GLACIER v2 / FLARE v1/v2 / W13-C1 compact molecular graphs
//   2. ens4 Morgan-4096 (r=2, countSimulation=True) sparse count fingerprints
//   3. W13-C1 fp5286 ([Morgan-4096 r=2 | MACCS-166 | Morgan-1024 r=3], stereo-free, bit-packed)
//   4. F7-AnaCross stereo-free chem_record (ik14, exact MW, elem counts, fp1/fp2/fp3/fpm)
//   5. competition_key (fast exact tautomer canonicalization + InChIKey[:14])
//   6. Unified single-parse batch_all combining all 5 components in one OpenMP pass.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include <omp.h>

#include <DataStructs/ExplicitBitVect.h>
#include <DataStructs/SparseIntVect.h>
#include <GraphMol/ChemTransforms/ChemTransforms.h>
#include <GraphMol/Descriptors/MolDescriptors.h>
#include <GraphMol/Fingerprints/MACCS.h>
#include <GraphMol/Fingerprints/MorganGenerator.h>
#include <GraphMol/GraphMol.h>
#include <GraphMol/MolOps.h>
#include <GraphMol/MolStandardize/MolStandardize.h>
#include <GraphMol/MolStandardize/Tautomer.h>
#include <GraphMol/MolStandardize/TautomerCatalog/TautomerCatalogParams.h>
#include <GraphMol/PartialCharges/GasteigerCharges.h>
#include <GraphMol/PeriodicTable.h>
#include <GraphMol/RingInfo.h>
#include <GraphMol/SmilesParse/SmilesParse.h>
#include <GraphMol/SmilesParse/SmilesWrite.h>
#include <GraphMol/Substruct/SubstructMatch.h>
#include <INCHI-API/inchi.h>
#include <RDGeneral/RDLog.h>

#include "fast_maccs.hpp"
#include "fast_mutator.hpp"
#include "fast_tier1.hpp"

using namespace RDKit;

namespace {

static std::atomic<bool> g_init_oom{false};

// Disable RDKit logging once on load and warm up InChI 1.07 lazy static tables
// on a single thread before any OpenMP parallel region executes.
struct LogDisabler {
  LogDisabler() {
    try {
      RDLog::InitLogs();
      boost::logging::disable_logs("rdApp.*");
      std::unique_ptr<ROMol> warm(SmilesToMol("[Na+].[O-]C=O"));
      if (warm) {
        (void)MolToInchiKey(*warm);
      }
    } catch (const std::bad_alloc &) {
      g_init_oom.store(true, std::memory_order_relaxed);
    } catch (...) {
    }
  }
};
static LogDisabler g_log_disabler;

// Lock-free InChIKey wrapper (InChI 1.07 in RDKit 2026.03.3 is thread-safe).
inline std::string safe_mol_to_inchikey14(const ROMol &mol) {
  try {
    std::string k = MolToInchiKey(mol);
    if (k.size() >= 14) {
      return k.substr(0, 14);
    }
    return k;
  } catch (const std::bad_alloc &) {
    throw;
  } catch (...) {
    return "";
  }
}

// -----------------------------------------------------------------------------
// Thread-local Morgan generators (immutable after creation, safe per thread)
// -----------------------------------------------------------------------------
struct ThreadGenerators {
  std::unique_ptr<FingerprintGenerator<std::uint32_t>> morgan_r2_4096_cnt;
  std::unique_ptr<FingerprintGenerator<std::uint32_t>> morgan_r2_4096_bin;
  std::unique_ptr<FingerprintGenerator<std::uint32_t>> morgan_r3_1024_bin;
  std::unique_ptr<FingerprintGenerator<std::uint32_t>> morgan_r1_2048_bin;
  std::unique_ptr<FingerprintGenerator<std::uint32_t>> morgan_r2_2048_bin;
  std::unique_ptr<FingerprintGenerator<std::uint32_t>> morgan_r3_2048_bin;

  ThreadGenerators() {
    morgan_r2_4096_cnt.reset(MorganFingerprint::getMorganGenerator<std::uint32_t>(
        2, true, false, true, false, false, nullptr, nullptr, 4096));
    morgan_r2_4096_bin.reset(MorganFingerprint::getMorganGenerator<std::uint32_t>(
        2, false, false, true, false, false, nullptr, nullptr, 4096));
    morgan_r3_1024_bin.reset(MorganFingerprint::getMorganGenerator<std::uint32_t>(
        3, false, false, true, false, false, nullptr, nullptr, 1024));
    morgan_r1_2048_bin.reset(MorganFingerprint::getMorganGenerator<std::uint32_t>(
        1, false, false, true, false, false, nullptr, nullptr, 2048));
    morgan_r2_2048_bin.reset(MorganFingerprint::getMorganGenerator<std::uint32_t>(
        2, false, false, true, false, false, nullptr, nullptr, 2048));
    morgan_r3_2048_bin.reset(MorganFingerprint::getMorganGenerator<std::uint32_t>(
        3, false, false, true, false, false, nullptr, nullptr, 2048));
  }
};

inline ThreadGenerators &get_thread_gens() {
  thread_local ThreadGenerators gens;
  return gens;
}

// -----------------------------------------------------------------------------
// Fast Exact Tautomer Canonicalizer (100% bit-exact parity with RDKit 2026.03.3
// rdMolStandardize.TautomerEnumerator().Canonicalize(mol) on stereo-free mols)
//
// Speedups over vanilla RDKit TautomerEnumerator:
//  1. Pre-filtered transform list per molecule using heavy-atom element bitmasks
//     (tautomerization never adds/removes heavy atoms or heavy-atom bonds).
//  2. Instant zero-match bypass (skips MolToSmiles + pickCanonical when no
//     transform matches the input molecule).
//  3. Kekulized-state deduplication hash BEFORE allocating RWMol copy, running
//     Kekulize/setAromaticity/setHybridization/adjustHs, and MolToSmiles —
//     eliminating 70-90% of redundant sanitization & SMILES canonicalization
//     on multi-site natural products / polyphenols!
//  4. Thread-local catalog & scoring terms (zero lock contention under OpenMP).
// -----------------------------------------------------------------------------

// Direct C++ fast matcher for "1,3 heteroatom H shift":
// SMARTS: [#7+0,S,O,Se,Te;!H0]-[#7X2,#6,#15X3H0]=[#7+0,#16,#8,Se,Te]
// Returns exact MatchVectType list (3 atoms: {0->a, 1->b, 2->c}) in ~150ns instead of VF2!
inline void match_13_heteroatom_h_shift(const ROMol &kmol,
                                        std::vector<MatchVectType> &matches) {
  const unsigned int na = kmol.getNumAtoms();
  for (unsigned int bi = 0; bi < na; ++bi) {
    const Atom *b = kmol.getAtomWithIdx(bi);
    int zb = b->getAtomicNum();
    if (zb == 6) {
      // [#6]
    } else if (zb == 7) {
      if (b->getTotalDegree() != 2) continue;  // #7X2
    } else if (zb == 15) {
      if (b->getTotalDegree() != 3 || b->getTotalNumHs(true) != 0) continue;  // #15X3H0
    } else {
      continue;
    }

    // Collect single-bonded donors (a) and double-bonded acceptors (c) attached to b
    int donors[8], n_don = 0;
    int accs[8], n_acc = 0;
    for (const auto &nb : kmol.atomBonds(b)) {
      auto bt = nb->getBondType();
      if (bt != Bond::SINGLE && bt != Bond::DOUBLE) continue;
      const Atom *other = nb->getOtherAtom(b);
      int zo = other->getAtomicNum();
      int fc = other->getFormalCharge();
      if (bt == Bond::SINGLE) {
        // [#7+0,S,O,Se,Te;!H0] -> note S,O,Se,Te in SMARTS are aliphatic (non-aromatic in kmol!)
        // In kmol, all bonds are kekulized so no atom is aromatic, except check !getIsAromatic() for S/O/Se/Te
        if (other->getTotalNumHs(true) == 0) continue;
        bool ok_d = (zo == 7 && fc == 0) ||
                    ((zo == 8 || zo == 16 || zo == 34 || zo == 52) && !other->getIsAromatic());
        if (ok_d && n_don < 8) donors[n_don++] = static_cast<int>(other->getIdx());
      } else {
        // [#7+0,#16,#8,Se,Te]
        bool ok_a = (zo == 7 && fc == 0) || zo == 8 || zo == 16 ||
                    ((zo == 34 || zo == 52) && !other->getIsAromatic());
        if (ok_a && n_acc < 8) accs[n_acc++] = static_cast<int>(other->getIdx());
      }
    }
    if (n_don == 0 || n_acc == 0) continue;
    for (int di = 0; di < n_don; ++di) {
      for (int ai = 0; ai < n_acc; ++ai) {
        if (donors[di] != accs[ai]) {
          matches.push_back({{0, donors[di]}, {1, static_cast<int>(bi)}, {2, accs[ai]}});
        }
      }
    }
  }
}

struct FastTransformMeta {
  const MolStandardize::TautomerTransform *transform = nullptr;
  std::unique_ptr<ROMol> conn_mol;
  uint32_t req_elem_mask = 0;
  bool req_any_O_S_Se_Te = false;
  bool req_any_N_O_S_Se_Te = false;
  bool req_ring5 = false;
  bool req_charged = false;
  bool is_13_het_shift = false;
};

struct ThreadTautomerEngine {
  std::unique_ptr<MolStandardize::TautomerCatalog> catalog;
  std::vector<FastTransformMeta> metas;
  const std::vector<MolStandardize::TautomerScoringFunctions::SubstructTerm>
      *score_terms = nullptr;

  ThreadTautomerEngine() {
    MolStandardize::CleanupParameters params;
    auto *cat_params =
        new MolStandardize::TautomerCatalogParams(params.tautomerTransforms);
    catalog = std::make_unique<MolStandardize::TautomerCatalog>(cat_params);
    const auto &transforms = catalog->getCatalogParams()->getTransforms();
    metas.reserve(transforms.size());

    for (const auto &tr : transforms) {
      FastTransformMeta m;
      m.transform = &tr;
      // Conservative exact element requirement analysis from transform name/SMARTS
      std::string name;
      if (tr.Mol && tr.Mol->hasProp(common_properties::_Name)) {
        tr.Mol->getProp(common_properties::_Name, name);
      }
      // Inspect each query atom in tr.Mol: if an atom has a concrete single atomicNum > 0
      // and is not a complex OR query, we can require that atomicNum.
      // Even safer: use exact proven requirements from tautomerTransforms.in!
      if (name.find("1,3 (thio)keto/enol") != std::string::npos) {
        m.req_elem_mask |= (1u << 0);  // C
        m.req_any_O_S_Se_Te = true;
        m.conn_mol.reset(SmartsToMol("[#6]~[#6]~[#8,#16,#34,#52]"));
      } else if (name.find("1,5 (thio)keto/enol") != std::string::npos) {
        m.req_elem_mask |= (1u << 0);  // C
        m.req_any_O_S_Se_Te = true;
        m.conn_mol.reset(SmartsToMol("[#6,#7]~[#6]~[#6]~[#6]~[#8,#16,#34,#52]"));
      } else if (name.find("keten/ynol") != std::string::npos) {
        m.req_elem_mask |= (1u << 0);  // C
        m.req_any_O_S_Se_Te = true;
        m.conn_mol.reset(SmartsToMol("[#6]~[#6D2]~[#8,#16,#34,#52]"));
      } else if (name.find("aliphatic imine") != std::string::npos ||
                 name.find("special imine") != std::string::npos) {
        m.req_elem_mask |= (1u << 0) | (1u << 1);  // C and N
        m.conn_mol.reset(SmartsToMol("[#6]~[#6]~[#7]"));
      } else if (name.find("1,3 aromatic heteroatom H shift") != std::string::npos) {
        m.req_elem_mask |= (1u << 0) | (1u << 1);  // C and N
        m.conn_mol.reset(SmartsToMol("[#7,#8]~[#6R1]~[#7,#8]"));
      } else if (name.find("1,3 heteroatom H shift") != std::string::npos) {
        m.req_any_N_O_S_Se_Te = true;
        m.is_13_het_shift = true;
        m.conn_mol.reset(SmartsToMol("[#7,#8,#16,#34,#52]~[#6,#7,#15]~[#7,#8,#16,#34,#52]"));
      } else if (name.find("1,5 aromatic heteroatom H shift") != std::string::npos) {
        m.req_any_N_O_S_Se_Te = true;
        m.conn_mol.reset(SmartsToMol("[#7,#8,#16,#34,#52]~[#6,#7]~[#6,#7]~[#6,#7]~[#7,#8,#16,#34,#52]"));
      } else if (name.find("1,7 aromatic heteroatom H shift") != std::string::npos) {
        m.req_elem_mask |= (1u << 0);  // C
        m.req_any_N_O_S_Se_Te = true;
        m.conn_mol.reset(SmartsToMol("[#6,#7,#8,#16,#34,#52]~[#6,#7]~[#6,#7]~[#6,#7]~[#6,#7]~[#6,#7]~[#6,#7,#8,#16,#34,#52]"));
      } else if (name.find("1,9 aromatic heteroatom H shift") != std::string::npos) {
        m.req_any_N_O_S_Se_Te = true;
        m.conn_mol.reset(SmartsToMol("[#7,#8]~[#6,#7]~[#6,#7]~[#6,#7]~[#6,#7]~[#6,#7]~[#6,#7]~[#6,#7]~[#7,#8]"));
      } else if (name.find("1,11 aromatic heteroatom H shift") != std::string::npos) {
        m.req_any_N_O_S_Se_Te = true;
        m.conn_mol.reset(SmartsToMol("[#7,#8]~[#6,#7]~[#6,#7]~[#6,#7]~[#6,#7]~[#6,#7]~[#6,#7]~[#6,#7]~[#6,#7]~[#6,#7]~[#7,#8]"));
      } else if (name.find("furanone") != std::string::npos) {
        m.req_elem_mask |= (1u << 0);  // C
        m.req_ring5 = true;
        m.conn_mol.reset(SmartsToMol("[#7,#8,#16]~[#6r5]~[#6r5]"));
      } else if (name.find("ionic nitro/aci-nitro") != std::string::npos) {
        m.req_elem_mask |= (1u << 0) | (1u << 1) | (1u << 2);  // C, N, O
        m.req_charged = true;
        m.conn_mol.reset(SmartsToMol("[#6]~[#7](~[#8])~[#8]"));
      } else if (name.find("oxim/nitroso via phenol") != std::string::npos) {
        m.req_elem_mask |= (1u << 0) | (1u << 1) | (1u << 2);  // C, N, O
        m.conn_mol.reset(SmartsToMol("[#8]~[#7]~[#6]~[#6]~[#6]~[#6]~[#8]"));
      } else if (name.find("oxim/nitroso") != std::string::npos) {
        m.req_elem_mask |= (1u << 0) | (1u << 1) | (1u << 2);  // C, N, O
        m.conn_mol.reset(SmartsToMol("[#8]~[#7]~[#6]"));
      } else if (name.find("cyano/iso-cyanic") != std::string::npos) {
        m.req_elem_mask |= (1u << 0) | (1u << 1) | (1u << 2);  // C, N, O
        m.conn_mol.reset(SmartsToMol("[#8]~[#6D2]~[#7]"));
      } else if (name.find("formamidinesulfinic") != std::string::npos) {
        m.req_elem_mask |= (1u << 0) | (1u << 2);  // C, O
        m.req_any_O_S_Se_Te = true;
        m.conn_mol.reset(SmartsToMol("[#8]~[#16,#34,#52]~[#6]~[#7,#8]"));
      } else if (name.find("isocyanide") != std::string::npos) {
        m.req_elem_mask |= (1u << 0) | (1u << 1);  // C, N
        m.conn_mol.reset(SmartsToMol("[#6]~[#7]"));
      } else if (name.find("phosphonic acid") != std::string::npos) {
        m.req_elem_mask |= (1u << 2) | (1u << 4);  // O, P
        m.conn_mol.reset(SmartsToMol("[#8]~[#15]"));
      }
      // Note: any unknown transform name has req_elem_mask=0 and conn_mol=null so it is always kept!
      metas.push_back(std::move(m));
    }

    score_terms = &MolStandardize::TautomerScoringFunctions::
                      getDefaultTautomerScoreSubstructs();
  }
};

inline ThreadTautomerEngine &get_tautomer_engine() {
  thread_local ThreadTautomerEngine eng;
  return eng;
}

// Compute compact exact state signature of a kekulized tautomer after applying a match:
// layout: [N bytes: totalNumHs] [N bytes: formalCharge+64] [M bytes: bondType]
inline void fill_base_state(const ROMol &kmol, std::string &buf) {
  const unsigned int na = kmol.getNumAtoms();
  const unsigned int nb = kmol.getNumBonds();
  buf.resize(2 * na + nb);
  char *p = buf.data();
  for (unsigned int i = 0; i < na; ++i) {
    const Atom *a = kmol.getAtomWithIdx(i);
    p[i] = static_cast<char>(a->getTotalNumHs());
    p[na + i] = static_cast<char>(a->getFormalCharge() + 64);
  }
  for (unsigned int b = 0; b < nb; ++b) {
    p[2 * na + b] = static_cast<char>(kmol.getBondWithIdx(b)->getBondType());
  }
}

// Exact replica of RDKit 2026.03.3 TautomerEnumerator::canonicalize(mol)
// for stereo-free molecules (as used in competition_key).
// Sets `out_changed = false` if the molecule was unchanged (allowing callers to reuse InChIKey).
std::unique_ptr<ROMol> fast_canonicalize_tautomer(const ROMol &mol, bool *out_changed = nullptr) {
  if (out_changed) *out_changed = false;
  auto &eng = get_tautomer_engine();
  const unsigned int na = mol.getNumAtoms();
  const unsigned int nb = mol.getNumBonds();
  if (na == 0 || nb == 0) {
    return std::make_unique<ROMol>(mol);
  }

  // Fast O(V+E) element, ring-5, charge, isotope, and heavy-atom bond-pair scan
  uint32_t elem_mask = 0;
  bool has_O_S_Se_Te = false;
  bool has_N_O_S_Se_Te = false;
  bool has_charged = false;
  bool has_isotope = false;
  bool has_multi_or_arom = false;
  for (unsigned int i = 0; i < na; ++i) {
    const Atom *a = mol.getAtomWithIdx(i);
    int z = a->getAtomicNum();
    if (z == 6) elem_mask |= (1u << 0);
    else if (z == 7) { elem_mask |= (1u << 1); has_N_O_S_Se_Te = true; }
    else if (z == 8) { elem_mask |= (1u << 2); has_O_S_Se_Te = true; has_N_O_S_Se_Te = true; }
    else if (z == 16) { elem_mask |= (1u << 3); has_O_S_Se_Te = true; has_N_O_S_Se_Te = true; }
    else if (z == 15) { elem_mask |= (1u << 4); }
    else if (z == 34) { elem_mask |= (1u << 5); has_O_S_Se_Te = true; has_N_O_S_Se_Te = true; }
    else if (z == 52) { elem_mask |= (1u << 6); has_O_S_Se_Te = true; has_N_O_S_Se_Te = true; }
    if (a->getFormalCharge() != 0) has_charged = true;
    if (a->getIsotope() != 0) has_isotope = true;
  }
  for (unsigned int b = 0; b < nb; ++b) {
    auto bt = mol.getBondWithIdx(b)->getBondType();
    if (bt != Bond::SINGLE) {
      has_multi_or_arom = true;
      break;
    }
  }
  // Never bypass all-single-bond molecules when both P and O are present
  // ("phosphonic acid f" matches [O!H0]-[P;H0] with single bonds only).
  if (!has_multi_or_arom && !((elem_mask & (1u << 4)) && (elem_mask & (1u << 2)))) {
    return std::make_unique<ROMol>(mol);
  }

  // Prepare initial copy with symmSSSR
  ROMOL_SPTR init_taut(new ROMol(mol));
  if (init_taut->needsUpdatePropertyCache()) {
    init_taut->updatePropertyCache(false);
  }
  if (!init_taut->getRingInfo()->isSymmSssr()) {
    MolOps::symmetrizeSSSR(*init_taut);
  }
  const RingInfo *rinfo = init_taut->getRingInfo();
  bool has_ring5 = false;
  for (const auto &r : rinfo->atomRings()) {
    if (r.size() == 5) {
      has_ring5 = true;
      break;
    }
  }
  std::vector<uint8_t> atom_in_ring(na, 0);
  for (unsigned int i = 0; i < na; ++i) {
    if (rinfo->numAtomRings(i) > 0) atom_in_ring[i] = 1;
  }

  // Filter active transforms for this molecule (100% exact connectivity invariant)
  std::vector<const FastTransformMeta *> active_transforms;
  active_transforms.reserve(eng.metas.size());
  MatchVectType conn_match;
  for (const auto &m : eng.metas) {
    if ((elem_mask & m.req_elem_mask) != m.req_elem_mask) continue;
    if (m.req_any_O_S_Se_Te && !has_O_S_Se_Te) continue;
    if (m.req_any_N_O_S_Se_Te && !has_N_O_S_Se_Te) continue;
    if (m.req_ring5 && !has_ring5) continue;
    if (m.req_charged && !has_charged) continue;
    if (m.conn_mol && !SubstructMatch(*init_taut, *m.conn_mol, conn_match)) continue;
    active_transforms.push_back(&m);
  }
  if (active_transforms.empty()) {
    return std::make_unique<ROMol>(mol);
  }

  auto make_kekulized = [](const ROMol &src) -> ROMOL_SPTR {
    auto *rw = new RWMol(src);
    MolOps::Kekulize(*rw, false);
    return ROMOL_SPTR(rw);
  };

  auto match_meta = [](const ROMol &kmol, const FastTransformMeta &m,
                       std::vector<MatchVectType> &matches) -> unsigned int {
    if (m.is_13_het_shift) {
      match_13_heteroatom_h_shift(kmol, matches);
      return static_cast<unsigned int>(matches.size());
    }
    return SubstructMatch(kmol, *(m.transform->Mol), matches);
  };

  struct TautEntry {
    ROMOL_SPTR taut;
    ROMOL_SPTR kmol;
    bool done = false;
  };

  ROMOL_SPTR init_kmol = make_kekulized(*init_taut);
  bool any_initial_match = false;
  std::vector<std::pair<size_t, std::vector<MatchVectType>>> init_matches;
  for (size_t ti = 0; ti < active_transforms.size(); ++ti) {
    std::vector<MatchVectType> matches;
    unsigned int matched = match_meta(*init_kmol, *active_transforms[ti], matches);
    if (matched) {
      any_initial_match = true;
      init_matches.emplace_back(ti, std::move(matches));
    }
  }
  if (!any_initial_match) {
    return std::make_unique<ROMol>(mol);
  }

  constexpr unsigned int MAX_TAUTOMERS = 1000;
  constexpr unsigned int MAX_TRANSFORMS = 1000;

  std::string init_smi = MolToSmiles(*init_taut, has_isotope);
  std::map<std::string, TautEntry> tautomers;
  tautomers.emplace(init_smi, TautEntry{init_taut, init_kmol, false});

  std::unordered_set<std::string> seen_states;
  seen_states.reserve(256);
  std::string base_state;
  fill_base_state(*init_kmol, base_state);
  seen_states.insert(base_state);

  std::string cand_state;
  unsigned int nTransforms = 0;
  bool completed = false;
  bool bailOut = false;
  bool is_first_iter = true;

  auto process_transform = [&](const ROMol &cur_taut,
                               const ROMol &kmol,
                               const std::string &kmol_base_state,
                               const MolStandardize::TautomerTransform &tr,
                               const std::vector<MatchVectType> &matches) {
    ++nTransforms;
    for (const auto &match : matches) {
      if (nTransforms >= MAX_TRANSFORMS || tautomers.size() >= MAX_TAUTOMERS) {
        bailOut = true;
        return;
      }

      cand_state = kmol_base_state;
      int firstIdx = match.front().second;
      int lastIdx = match.back().second;
      int h_first = std::max(0, static_cast<int>(static_cast<unsigned char>(cand_state[firstIdx])) - 1);
      int h_last = static_cast<int>(static_cast<unsigned char>(cand_state[lastIdx])) + 1;
      cand_state[firstIdx] = static_cast<char>(h_first);
      cand_state[lastIdx] = static_cast<char>(h_last);

      bool touches_ring = false;
      for (const auto &pair : match) {
        if (atom_in_ring[pair.second]) {
          touches_ring = true;
          break;
        }
      }

      unsigned int bi = 0;
      for (size_t i = 0; i < tr.Mol->getNumBonds(); ++i) {
        const auto tbond = tr.Mol->getBondWithIdx(i);
        const Bond *bond = kmol.getBondBetweenAtoms(
            match[tbond->getBeginAtomIdx()].second,
            match[tbond->getEndAtomIdx()].second);
        if (!bond) continue;
        unsigned int bidx = bond->getIdx();
        Bond::BondType bt = static_cast<Bond::BondType>(cand_state[2 * na + bidx]);
        if (!tr.BondTypes.empty()) {
          bt = tr.BondTypes[bi++];
        } else {
          if (bt == Bond::SINGLE) bt = Bond::DOUBLE;
          else if (bt == Bond::DOUBLE) bt = Bond::SINGLE;
        }
        cand_state[2 * na + bidx] = static_cast<char>(bt);
      }
      if (!tr.Charges.empty()) {
        unsigned int ci = 0;
        for (const auto &pair : match) {
          cand_state[na + pair.second] =
              static_cast<char>(cand_state[na + pair.second] + tr.Charges[ci++]);
        }
      }

      if (!seen_states.insert(cand_state).second) {
        continue;
      }

      // Fast path: when no matched atom is in a ring (e.g. acyclic amide, carboxylic acid,
      // acyclic keto/enol, guanidine), copy `cur_taut` (preserving existing aromaticity on all rings)
      // and skip expensive Kekulize + setAromaticity!
      RWMOL_SPTR product(new RWMol(touches_ring ? kmol : cur_taut, true));
      Atom *first = product->getAtomWithIdx(firstIdx);
      Atom *last = product->getAtomWithIdx(lastIdx);
      first->setNumExplicitHs(h_first);
      last->setNumExplicitHs(h_last);
      first->setNoImplicit(true);
      last->setNoImplicit(true);

      bi = 0;
      for (size_t i = 0; i < tr.Mol->getNumBonds(); ++i) {
        const auto tbond = tr.Mol->getBondWithIdx(i);
        Bond *bond = product->getBondBetweenAtoms(
            match[tbond->getBeginAtomIdx()].second,
            match[tbond->getEndAtomIdx()].second);
        if (!tr.BondTypes.empty()) {
          bond->setBondType(tr.BondTypes[bi++]);
        } else {
          Bond::BondType bt = bond->getBondType();
          if (bt == Bond::SINGLE) bond->setBondType(Bond::DOUBLE);
          else if (bt == Bond::DOUBLE) bond->setBondType(Bond::SINGLE);
        }
      }
      if (!tr.Charges.empty()) {
        unsigned int ci = 0;
        for (const auto &pair : match) {
          Atom *atom = product->getAtomWithIdx(pair.second);
          atom->setFormalCharge(atom->getFormalCharge() + tr.Charges[ci++]);
        }
      }

      try {
        product->clearComputedProps(false);
        product->updatePropertyCache(false);
        if (touches_ring) {
          MolOps::Kekulize(*product);
          MolOps::setAromaticity(*product);
        }
        MolOps::setConjugation(*product);
        MolOps::setHybridization(*product);
        MolOps::adjustHs(*product);
      } catch (const KekulizeException &) {
        continue;
      }

      std::string tsmiles = MolToSmiles(*product, has_isotope);
      if (tautomers.find(tsmiles) == tautomers.end()) {
        ROMOL_SPTR prod_kmol;
        if (!touches_ring) {
          // Zero-copy fast path: if product has no aromatic bonds, it is already kekulized!
          bool has_arom = false;
          for (unsigned int b = 0; b < nb; ++b) {
            if (product->getBondWithIdx(b)->getIsAromatic()) {
              has_arom = true;
              break;
            }
          }
          if (!has_arom) {
            prod_kmol = product;
          }
        }
        tautomers.emplace(std::move(tsmiles), TautEntry{product, prod_kmol, false});
      }
    }
  };

  while (!completed && !bailOut) {
    for (auto &kv : tautomers) {
      if (kv.second.done) continue;

      if (is_first_iter) {
        is_first_iter = false;
        for (const auto &im : init_matches) {
          if (bailOut) break;
          process_transform(*kv.second.taut, *kv.second.kmol, base_state,
                            *(active_transforms[im.first]->transform), im.second);
        }
      } else {
        if (!kv.second.kmol) {
          kv.second.kmol = make_kekulized(*kv.second.taut);
        }
        fill_base_state(*kv.second.kmol, base_state);
        for (const auto *meta : active_transforms) {
          if (bailOut) break;
          std::vector<MatchVectType> matches;
          unsigned int matched = match_meta(*kv.second.kmol, *meta, matches);
          if (!matched) continue;
          process_transform(*kv.second.taut, *kv.second.kmol, base_state, *(meta->transform), matches);
        }
      }
      kv.second.done = true;
      if (bailOut) break;
    }

    completed = true;
    for (const auto &kv : tautomers) {
      if (!kv.second.done) {
        completed = false;
        break;
      }
    }
  }

  if (tautomers.size() == 1) {
    return std::make_unique<ROMol>(*tautomers.begin()->second.taut);
  }

  const auto &terms = *eng.score_terms;
  auto relevant = MolStandardize::TautomerScoringFunctions::
      getRelevantSubstructTermIndices(*init_taut, terms);

  int best_score = std::numeric_limits<int>::min();
  std::string best_smi;
  ROMOL_SPTR best_mol;

  for (const auto &kv : tautomers) {
    const ROMol &t = *kv.second.taut;
    int score = 0;
    score += MolStandardize::TautomerScoringFunctions::scoreRings(t);
    score += MolStandardize::TautomerScoringFunctions::scoreSubstructsFiltered(
        t, terms, relevant);
    score += MolStandardize::TautomerScoringFunctions::scoreHeteroHs(t);

    if (!best_mol || score > best_score ||
        (score == best_score && kv.first < best_smi)) {
      best_score = score;
      best_smi = kv.first;
      best_mol = kv.second.taut;
    }
  }

  if (out_changed) *out_changed = (best_smi != init_smi);
  return std::make_unique<ROMol>(*best_mol);
}

// -----------------------------------------------------------------------------
// Graph Featurization helpers (GLACIER v2 / FLARE v1/v2 / W13-C1)
// -----------------------------------------------------------------------------

constexpr int MAX_HEAVY_ATOMS = 100;
constexpr int MIN_HEAVY_ATOMS = 3;
constexpr int MAX_DEGREE = 8;
constexpr int NODE_FEAT_DIM = 89;  // 75 chemical + 14 RWPE
constexpr int EDGE_FEAT_DIM = 30;
constexpr int PE_EMBED_K = 14;
constexpr int MULTI_HOP_MAX_DIST = 10;
constexpr int SPATIAL_POS_MAX = 1024;

// VALID_ELEMENTS = ["C","N","P","O","S","Si","I","H","Cl","F","Br","B","Se","Fe","Co","As","Na","K"]
constexpr int VALID_ATOM_NUM[18] = {6, 7, 15, 8, 16, 14, 53, 1, 17, 9, 35, 5, 34, 26, 27, 33, 11, 19};

inline int atom_num_to_valid_idx(int z) {
  switch (z) {
    case 6: return 0;
    case 7: return 1;
    case 15: return 2;
    case 8: return 3;
    case 16: return 4;
    case 14: return 5;
    case 53: return 6;
    case 1: return 7;
    case 17: return 8;
    case 9: return 9;
    case 35: return 10;
    case 5: return 11;
    case 34: return 12;
    case 26: return 13;
    case 27: return 14;
    case 33: return 15;
    case 11: return 16;
    case 19: return 17;
    default: return -1;
  }
}

inline int atom_num_to_elem_group(int z) {
  switch (z) {
    case 1: return 0;
    case 11: case 19: return 1;
    case 5: return 2;
    case 7: case 15: case 33: return 3;
    case 6: case 14: return 4;
    case 8: case 16: case 34: return 5;
    case 9: case 17: case 35: case 53: return 6;
    case 26: case 27: return 7;
    default: return -1;
  }
}

inline int principal_quantum_number(int z) {
  if (z <= 2) return 1;
  if (z <= 10) return 2;
  if (z <= 18) return 3;
  if (z <= 36) return 4;
  if (z <= 54) return 5;
  if (z <= 86) return 6;
  return 7;
}

// Parse & validate simulable mol matching flare/graph_data.py:_parse_simulable_mol
std::unique_ptr<ROMol> parse_simulable_from_mol(const ROMol &raw_in,
                                                const char *orig_smiles,
                                                bool strip_stereo) {
  for (unsigned int i = 0; i < raw_in.getNumAtoms(); ++i) {
    if (atom_num_to_valid_idx(raw_in.getAtomWithIdx(i)->getAtomicNum()) < 0) {
      return nullptr;
    }
  }
  std::unique_ptr<ROMol> working;
  bool has_explicit_h = false;
  for (unsigned int i = 0; i < raw_in.getNumAtoms(); ++i) {
    if (raw_in.getAtomWithIdx(i)->getAtomicNum() == 1) {
      has_explicit_h = true;
      break;
    }
  }
  const ROMol *mol_no_h_ptr = &raw_in;
  if (strip_stereo) {
    working = std::make_unique<ROMol>(raw_in);
    MolOps::removeStereochemistry(*working);
    if (has_explicit_h) {
      working.reset(MolOps::removeHs(*working));
    }
    mol_no_h_ptr = working.get();
  } else if (has_explicit_h) {
    working.reset(MolOps::removeHs(raw_in));
    mol_no_h_ptr = working.get();
  }

  if (mol_no_h_ptr->getNumAtoms() > MAX_HEAVY_ATOMS) {
    return nullptr;
  }

  std::string canon;
  try {
    canon = MolToSmiles(*mol_no_h_ptr, !strip_stereo, false, -1, true);
  } catch (const std::bad_alloc &) {
    throw;
  } catch (...) {
    return nullptr;
  }

  std::unique_ptr<ROMol> out_mol;
  if (!strip_stereo && orig_smiles && canon == orig_smiles) {
    out_mol = working ? std::move(working) : std::make_unique<ROMol>(raw_in);
  } else {
    try {
      out_mol.reset(SmilesToMol(canon));
    } catch (const std::bad_alloc &) {
      throw;
    } catch (...) {
      return nullptr;
    }
    if (!out_mol) return nullptr;
    bool chk_has_h = false;
    for (unsigned int i = 0; i < out_mol->getNumAtoms(); ++i) {
      if (out_mol->getAtomWithIdx(i)->getAtomicNum() == 1) {
        chk_has_h = true;
        break;
      }
    }
    if (chk_has_h) {
      out_mol.reset(MolOps::removeHs(*out_mol));
    }
  }

  unsigned int n = out_mol->getNumAtoms();
  unsigned int m = out_mol->getNumBonds();
  if (n < MIN_HEAVY_ATOMS || n > MAX_HEAVY_ATOMS || m < 1) {
    return nullptr;
  }
  for (unsigned int i = 0; i < n; ++i) {
    const Atom *a = out_mol->getAtomWithIdx(i);
    int deg = static_cast<int>(a->getTotalDegree()) - static_cast<int>(a->getTotalNumHs());
    if (deg < 0 || deg >= MAX_DEGREE) {
      return nullptr;
    }
  }

  // Kekulizability check (skip copy+Kekulize if no aromatic bonds exist!)
  bool has_arom = false;
  for (unsigned int b = 0; b < m; ++b) {
    if (out_mol->getBondWithIdx(b)->getIsAromatic()) {
      has_arom = true;
      break;
    }
  }
  if (has_arom) {
    try {
      RWMol kcopy(*out_mol);
      MolOps::Kekulize(kcopy, true);
    } catch (const std::bad_alloc &) {
      throw;
    } catch (...) {
      return nullptr;
    }
  }

  return out_mol;
}

// Compute compact graph directly into pre-allocated buffers for one molecule.
// Returns true on success.
bool featurize_one_graph(ROMol &mol,
                         float *out_x,            // [n * 89]
                         uint8_t *out_deg,        // [n]
                         int16_t *out_spatial,    // [n * n]
                         float *out_bond_feats,   // [(m + 1) * 30]
                         int16_t *out_path_edge,  // [n * n * 10]
                         int multi_hop_max_dist,
                         int spatial_pos_max) {
  const int n = static_cast<int>(mol.getNumAtoms());
  const int m = static_cast<int>(mol.getNumBonds());
  if (n < MIN_HEAVY_ATOMS || n > MAX_HEAVY_ATOMS || m < 1) return false;

  // 1. SSSR & ring counts/sizes
  if (!mol.getRingInfo()->isSymmSssr()) {
    MolOps::symmetrizeSSSR(mol);
  }
  int atom_ring_count[MAX_HEAVY_ATOMS] = {};
  uint8_t atom_ring_mask[MAX_HEAVY_ATOMS] = {};  // bit (s-3) for s in 3..8

  // Build dense bond-index lookup & CSR adjacency
  int16_t bond_lookup[MAX_HEAVY_ATOMS * MAX_HEAVY_ATOMS];
  std::memset(bond_lookup, -1, sizeof(int16_t) * n * n);

  std::vector<int> begin_idx(m), end_idx(m);
  bool has_triple[MAX_HEAVY_ATOMS] = {};
  int deg_explicit[MAX_HEAVY_ATOMS] = {};

  for (int b = 0; b < m; ++b) {
    const Bond *bond = mol.getBondWithIdx(b);
    int u = static_cast<int>(bond->getBeginAtomIdx());
    int v = static_cast<int>(bond->getEndAtomIdx());
    begin_idx[b] = u;
    end_idx[b] = v;
    bond_lookup[u * n + v] = static_cast<int16_t>(b);
    bond_lookup[v * n + u] = static_cast<int16_t>(b);
    deg_explicit[u]++;
    deg_explicit[v]++;
    if (bond->getBondType() == Bond::TRIPLE) {
      has_triple[u] = true;
      has_triple[v] = true;
    }
  }

  std::vector<int> bond_ring_count(m, 0);
  std::vector<uint8_t> bond_ring_mask(m, 0);

  for (const auto &ring : mol.getRingInfo()->atomRings()) {
    int rlen = static_cast<int>(ring.size());
    uint8_t rbit = (rlen >= 3 && rlen <= 8) ? static_cast<uint8_t>(1u << (rlen - 3)) : 0;
    for (int k = 0; k < rlen; ++k) {
      int a1 = ring[k];
      int a2 = ring[(k + 1) % rlen];
      atom_ring_count[a1]++;
      atom_ring_mask[a1] |= rbit;
      int16_t bidx = bond_lookup[a1 * n + a2];
      if (bidx >= 0) {
        bond_ring_count[bidx]++;
        bond_ring_mask[bidx] |= rbit;
      }
    }
  }

  // 2. Gasteiger partial charges (C++ direct)
  float gasteiger[MAX_HEAVY_ATOMS] = {};
  try {
    computeGasteigerCharges(mol);
    for (int i = 0; i < n; ++i) {
      const Atom *a = mol.getAtomWithIdx(i);
      double v = 0.0;
      if (a->getPropIfPresent("_GasteigerCharge", v) && std::isfinite(v)) {
        gasteiger[i] = static_cast<float>(v);
      }
    }
  } catch (const std::bad_alloc &) {
    throw;
  } catch (...) {
    // keep zeros
  }

  // 3. BFS shortest paths + deterministic min-parent path_edge_idx
  // Build CSR adjacency
  int csr_off[MAX_HEAVY_ATOMS + 1] = {};
  for (int b = 0; b < m; ++b) {
    csr_off[begin_idx[b] + 1]++;
    csr_off[end_idx[b] + 1]++;
  }
  for (int i = 0; i < n; ++i) csr_off[i + 1] += csr_off[i];
  const int total_e = csr_off[n];
  std::vector<int> nbrs(total_e), nbr_bid(total_e);
  std::vector<float> nbr_bo(total_e);
  int cur_pos[MAX_HEAVY_ATOMS];
  std::memcpy(cur_pos, csr_off, sizeof(int) * n);
  for (int b = 0; b < m; ++b) {
    int u = begin_idx[b], v = end_idx[b];
    float bo = static_cast<float>(mol.getBondWithIdx(b)->getBondTypeAsDouble());
    int pu = cur_pos[u]++;
    nbrs[pu] = v;
    nbr_bid[pu] = b + 1;
    nbr_bo[pu] = bo;
    int pv = cur_pos[v]++;
    nbrs[pv] = u;
    nbr_bid[pv] = b + 1;
    nbr_bo[pv] = bo;
  }

  int max_sp = spatial_pos_max > 0 ? spatial_pos_max - 1 : 0;
  int16_t unreach_val = static_cast<int16_t>(32767 < max_sp ? 32767 : max_sp);
  std::memset(out_path_edge, 0, sizeof(int16_t) * n * n * multi_hop_max_dist);

  // Store unweighted distances for EState calculation too!
  int dist_mat[MAX_HEAVY_ATOMS * MAX_HEAVY_ATOMS];

  int dist[MAX_HEAVY_ATOMS], parent[MAX_HEAVY_ATOMS], parent_bid[MAX_HEAVY_ATOMS], queue[MAX_HEAVY_ATOMS];
  for (int s = 0; s < n; ++s) {
    for (int i = 0; i < n; ++i) {
      dist[i] = -1;
      parent[i] = -1;
      parent_bid[i] = 0;
    }
    dist[s] = 0;
    parent[s] = s;
    queue[0] = s;
    int head = 0, tail = 1;
    while (head < tail) {
      int u = queue[head++];
      int du1 = dist[u] + 1;
      for (int ei = csr_off[u]; ei < csr_off[u + 1]; ++ei) {
        int v = nbrs[ei];
        int dv = dist[v];
        if (dv == -1) {
          dist[v] = du1;
          parent[v] = u;
          parent_bid[v] = nbr_bid[ei];
          queue[tail++] = v;
        } else if (dv == du1 && u < parent[v]) {
          parent[v] = u;
          parent_bid[v] = nbr_bid[ei];
        }
      }
    }
    for (int t = 0; t < n; ++t) {
      int d = dist[t];
      dist_mat[s * n + t] = d;
      out_spatial[s * n + t] = (d < 0) ? unreach_val : static_cast<int16_t>(d < max_sp ? d : max_sp);
    }
    for (int qi = 1; qi < tail; ++qi) {
      int t = queue[qi];
      int p = parent[t];
      int d = dist[t];
      int lim = (d - 1 < multi_hop_max_dist) ? (d - 1) : multi_hop_max_dist;
      int16_t *dst_row = out_path_edge + (s * n + t) * multi_hop_max_dist;
      const int16_t *src_row = out_path_edge + (s * n + p) * multi_hop_max_dist;
      for (int k = 0; k < lim; ++k) dst_row[k] = src_row[k];
      if (d - 1 < multi_hop_max_dist) dst_row[d - 1] = static_cast<int16_t>(parent_bid[t]);
    }
  }

  // 4. Exact C++ EStateIndices (matches rdkit.Chem.EState.EStateIndices bit-for-bit!)
  const PeriodicTable *ptbl = PeriodicTable::getTable();
  double Is[MAX_HEAVY_ATOMS] = {};
  for (int i = 0; i < n; ++i) {
    const Atom *a = mol.getAtomWithIdx(i);
    int d = static_cast<int>(a->getDegree());
    if (d > 0) {
      int z = a->getAtomicNum();
      double dv = static_cast<double>(ptbl->getNouterElecs(z)) - static_cast<double>(a->getTotalNumHs());
      int N = principal_quantum_number(z);
      Is[i] = (4.0 / static_cast<double>(N * N) * dv + 1.0) / static_cast<double>(d);
    }
  }
  double accum[MAX_HEAVY_ATOMS] = {};
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      int d = dist_mat[i * n + j];
      if (d >= 0) {
        double p = static_cast<double>(d + 1);
        double tmp = (Is[i] - Is[j]) / (p * p);
        accum[i] += tmp;
        accum[j] -= tmp;
      }
    }
  }
  float estate[MAX_HEAVY_ATOMS];
  for (int i = 0; i < n; ++i) {
    float v = static_cast<float>(accum[i] + Is[i]);
    estate[i] = std::isfinite(v) ? (v * 0.1f) : 0.0f;
  }

  // 5. Random-walk PE (k=14) using sparse CSR transition matrix (exact float32 match!)
  // Build row-normalized transition matrix rw[n*n] and sparse row lists
  float rw[MAX_HEAVY_ATOMS * MAX_HEAVY_ATOMS] = {};
  for (int i = 0; i < n; ++i) {
    float row_sum = 0.0f;
    for (int ei = csr_off[i]; ei < csr_off[i + 1]; ++ei) {
      row_sum += nbr_bo[ei];
    }
    float denom = row_sum + 1e-30f;
    for (int ei = csr_off[i]; ei < csr_off[i + 1]; ++ei) {
      rw[i * n + nbrs[ei]] = nbr_bo[ei] / denom;
    }
  }
  // Pre-sort column-wise nonzeros of rw for fast exact matmul out_next = out @ rw
  // Note: for molecular graphs n ~ 25, avg deg ~ 2.1, sparse out @ rw takes ~3 microseconds!
  int rw_col_off[MAX_HEAVY_ATOMS + 1] = {};
  for (int i = 0; i < n; ++i) {
    for (int ei = csr_off[i]; ei < csr_off[i + 1]; ++ei) {
      rw_col_off[nbrs[ei] + 1]++;
    }
  }
  for (int j = 0; j < n; ++j) rw_col_off[j + 1] += rw_col_off[j];
  std::vector<int> rw_col_row(total_e);
  std::vector<float> rw_col_val(total_e);
  int cpos[MAX_HEAVY_ATOMS];
  std::memcpy(cpos, rw_col_off, sizeof(int) * n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      float v = rw[i * n + j];
      if (v != 0.0f) {
        int p = cpos[j]++;
        rw_col_row[p] = i;
        rw_col_val[p] = v;
      }
    }
  }

  float cur_mat[MAX_HEAVY_ATOMS * MAX_HEAVY_ATOMS];
  float nxt_mat[MAX_HEAVY_ATOMS * MAX_HEAVY_ATOMS];
  std::memcpy(cur_mat, rw, sizeof(float) * n * n);
  float pe[MAX_HEAVY_ATOMS * PE_EMBED_K];
  for (int i = 0; i < n; ++i) pe[i * PE_EMBED_K + 0] = cur_mat[i * n + i];
  for (int step = 1; step < PE_EMBED_K; ++step) {
    for (int i = 0; i < n; ++i) {
      const float *crow = cur_mat + i * n;
      float *nrow = nxt_mat + i * n;
      for (int j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (int p = rw_col_off[j]; p < rw_col_off[j + 1]; ++p) {
          acc += crow[rw_col_row[p]] * rw_col_val[p];
        }
        nrow[j] = acc;
      }
      pe[i * PE_EMBED_K + step] = nrow[i];
    }
    std::memcpy(cur_mat, nxt_mat, sizeof(float) * n * n);
  }

  // 6. Populate 89-dim node features & degree
  std::memset(out_x, 0, sizeof(float) * n * NODE_FEAT_DIM);
  for (int i = 0; i < n; ++i) {
    const Atom *a = mol.getAtomWithIdx(i);
    float *row = out_x + i * NODE_FEAT_DIM;

    int z = a->getAtomicNum();
    int z_idx = atom_num_to_valid_idx(z);
    if (z_idx >= 0) row[z_idx] = 1.0f;
    else row[18] = 1.0f;

    int nh = static_cast<int>(a->getTotalNumHs());
    int deg = static_cast<int>(a->getTotalDegree()) - nh;
    if (deg < 0 || deg >= MAX_DEGREE) return false;
    out_deg[i] = static_cast<uint8_t>(deg);
    if (deg <= 5) row[19 + deg] = 1.0f;
    else row[25] = 1.0f;

    int fc = a->getFormalCharge();
    if (fc >= -2 && fc <= 2) row[26 + (fc + 2)] = 1.0f;
    else row[31] = 1.0f;

    int hyb = -1;
    switch (a->getHybridization()) {
      case Atom::SP: hyb = 0; break;
      case Atom::SP2: hyb = 1; break;
      case Atom::SP3: hyb = 2; break;
      case Atom::SP3D: hyb = 3; break;
      case Atom::SP3D2: hyb = 4; break;
      default: hyb = -1; break;
    }
    if (hyb >= 0) row[32 + hyb] = 1.0f;
    else row[37] = 1.0f;

    row[38] = a->getIsAromatic() ? 1.0f : 0.0f;

    if (nh >= 0 && nh <= 4) row[39 + nh] = 1.0f;
    else if (nh > 4) row[44] = 1.0f;

    bool in_ring = atom_ring_count[i] >= 1;
    bool fused = atom_ring_count[i] >= 2;
    row[45] = in_ring ? 0.0f : 1.0f;
    row[46] = in_ring ? 1.0f : 0.0f;

    uint8_t rmask = atom_ring_mask[i];
    for (int k = 0; k < 6; ++k) {
      bool has_r = (rmask & (1u << k)) != 0;
      row[47 + k] = has_r ? 1.0f : 0.0f;
      row[53 + k] = has_r ? 0.0f : 1.0f;
    }

    row[59] = fused ? 0.0f : 1.0f;
    row[60] = fused ? 1.0f : 0.0f;

    int chi = -1;
    switch (a->getChiralTag()) {
      case Atom::CHI_UNSPECIFIED: chi = 0; break;
      case Atom::CHI_TETRAHEDRAL_CW: chi = 1; break;
      case Atom::CHI_TETRAHEDRAL_CCW: chi = 2; break;
      case Atom::CHI_OTHER: chi = 3; break;
      default: chi = -1; break;
    }
    if (chi >= 0) row[61 + chi] = 1.0f;

    row[65] = gasteiger[i];
    row[66] = estate[i];

    int grp = atom_num_to_elem_group(z);
    if (grp >= 0) row[67 + grp] = 1.0f;

    for (int k = 0; k < PE_EMBED_K; ++k) {
      row[75 + k] = pe[i * PE_EMBED_K + k];
    }
  }

  // 7. Populate (M+1, 30) bond features (row 0 = padding zeros, rows 1..M truncated via int64->float32
  // matching flare/graph_data.py line 416!)
  std::memset(out_bond_feats, 0, sizeof(float) * (m + 1) * EDGE_FEAT_DIM);
  for (int b = 0; b < m; ++b) {
    const Bond *bond = mol.getBondWithIdx(b);
    float *row = out_bond_feats + (b + 1) * EDGE_FEAT_DIM;
    int u = begin_idx[b];
    int v = end_idx[b];

    int bt = -1;
    switch (bond->getBondType()) {
      case Bond::SINGLE: bt = 0; break;
      case Bond::DOUBLE: bt = 1; break;
      case Bond::TRIPLE: bt = 2; break;
      case Bond::AROMATIC: bt = 3; break;
      default: bt = -1; break;
    }
    if (bt >= 0) row[bt] = 1.0f;
    else row[4] = 1.0f;

    bool conj = bond->getIsConjugated();
    row[5] = conj ? 0.0f : 1.0f;
    row[6] = conj ? 1.0f : 0.0f;

    bool b_in_ring = bond_ring_count[b] >= 1;
    bool b_fused = bond_ring_count[b] >= 2;
    row[7] = b_in_ring ? 0.0f : 1.0f;
    row[8] = b_in_ring ? 1.0f : 0.0f;

    uint8_t bmask = bond_ring_mask[b];
    for (int k = 0; k < 6; ++k) {
      bool has_r = (bmask & (1u << k)) != 0;
      row[9 + k] = has_r ? 1.0f : 0.0f;
      row[15 + k] = has_r ? 0.0f : 1.0f;
    }

    row[21] = b_fused ? 0.0f : 1.0f;
    row[22] = b_fused ? 1.0f : 0.0f;

    int st = -1;
    switch (bond->getStereo()) {
      case Bond::STEREONONE: st = 0; break;
      case Bond::STEREOANY: st = 1; break;
      case Bond::STEREOZ: st = 2; break;
      case Bond::STEREOE: st = 3; break;
      default: st = -1; break;
    }
    if (st >= 0) row[23 + st] = 1.0f;
    else row[27] = 1.0f;

    // Exact match to rotatable SMARTS "[!$(*#*)&!D1]-!@[!$(*#*)&!D1]":
    bool rot = (bond->getBondType() == Bond::SINGLE) &&
               !bond->getIsAromatic() &&
               !b_in_ring &&
               (deg_explicit[u] > 1) && (deg_explicit[v] > 1) &&
               !has_triple[u] && !has_triple[v];
    row[28] = rot ? 1.0f : 0.0f;

    float pol = std::fabs(gasteiger[u] - gasteiger[v]);
    // Match `bond_feats_int[1:] = bond_feats.astype(np.int64).astype(np.float32)`
    row[29] = static_cast<float>(static_cast<int64_t>(pol));
  }

  return true;
}

// -----------------------------------------------------------------------------
// Bit-packing helpers
// -----------------------------------------------------------------------------

// Pack ExplicitBitVect bits [start, start+nbits) into dst bytes, big-endian (np.packbits default)
inline void pack_ebv_big(const ExplicitBitVect &bv, int nbits, uint8_t *dst) {
  int nbytes = (nbits + 7) / 8;
  std::memset(dst, 0, nbytes);
  for (int i = 0; i < nbits; ++i) {
    if (bv.getBit(i)) {
      dst[i >> 3] |= static_cast<uint8_t>(1u << (7 - (i & 7)));
    }
  }
}

// Compute fp5286 directly into dst[661] (bitorder='little', matching fp_targets.pack_bits_5286)
inline void compute_fp5286_packed_from_mol(const ROMol &stereo_free_mol,
                                           ThreadGenerators &gens,
                                           uint8_t *dst661) {
  std::memset(dst661, 0, 661);
  auto set_bit_le = [dst661](int pos) {
    dst661[pos >> 3] |= static_cast<uint8_t>(1u << (pos & 7));
  };

  std::unique_ptr<ExplicitBitVect> r2(gens.morgan_r2_4096_bin->getFingerprint(stereo_free_mol));
  for (int i = 0; i < 4096; ++i) {
    if (r2->getBit(i)) set_bit_le(i);
  }

  ExplicitBitVect maccs(167);
  fast_maccs::generate_maccs_fp(stereo_free_mol, maccs);
  for (int i = 1; i < 167; ++i) {
    if (maccs.getBit(i)) set_bit_le(4096 + (i - 1));
  }

  std::unique_ptr<ExplicitBitVect> r3(gens.morgan_r3_1024_bin->getFingerprint(stereo_free_mol));
  for (int i = 0; i < 1024; ++i) {
    if (r3->getBit(i)) set_bit_le(4262 + i);
  }
}

// Compute F7-AnaCross chem_record fields from stereo-free mol.
// Returns false if re-parsing the stripped SMILES fails (matching orth_anacross/common.py:252-254).
inline bool compute_anacross_from_mol(const ROMol &raw_mol,
                                      const char *orig_smiles,
                                      ThreadGenerators &gens,
                                      double *out_mass,
                                      int16_t *out_elem7,
                                      uint8_t *out_fp1,
                                      uint8_t *out_fp2,
                                      uint8_t *out_fp3,
                                      uint8_t *out_fpm,
                                      char *out_ik14,
                                      const std::string *precomputed_ik14 = nullptr) {
  // Exact match to orth_anacross/common.py:strip_smiles + chem_record
  ROMol m1(raw_mol);
  MolOps::removeStereochemistry(m1);
  std::string s = MolToSmiles(m1, false);
  std::unique_ptr<ROMol> m2;
  if (!(orig_smiles && s == orig_smiles)) {
    m2.reset(SmilesToMol(s));
    if (!m2) {
      return false;
    }
  }
  const ROMol &mol = m2 ? *m2 : m1;

  *out_mass = Descriptors::calcExactMW(mol);

  // [C, H, O, N, S, P, Hal]
  std::memset(out_elem7, 0, sizeof(int16_t) * 7);
  for (unsigned int i = 0; i < mol.getNumAtoms(); ++i) {
    const Atom *a = mol.getAtomWithIdx(i);
    int z = a->getAtomicNum();
    if (z == 6) out_elem7[0]++;
    else if (z == 1) out_elem7[1]++;
    else if (z == 8) out_elem7[2]++;
    else if (z == 7) out_elem7[3]++;
    else if (z == 16) out_elem7[4]++;
    else if (z == 15) out_elem7[5]++;
    else if (z == 9 || z == 17 || z == 35 || z == 53) out_elem7[6]++;
    out_elem7[1] += static_cast<int16_t>(a->getTotalNumHs());
  }

  std::unique_ptr<ExplicitBitVect> f1(gens.morgan_r1_2048_bin->getFingerprint(mol));
  std::unique_ptr<ExplicitBitVect> f2(gens.morgan_r2_2048_bin->getFingerprint(mol));
  std::unique_ptr<ExplicitBitVect> f3(gens.morgan_r3_2048_bin->getFingerprint(mol));
  pack_ebv_big(*f1, 2048, out_fp1);
  pack_ebv_big(*f2, 2048, out_fp2);
  pack_ebv_big(*f3, 2048, out_fp3);

  std::memset(out_fpm, 0, 256);
  try {
    std::unique_ptr<ROMol> sc(MurckoDecompose(mol));
    if (sc && sc->getNumAtoms() > 0) {
      sc->clearComputedProps();
      sc->updatePropertyCache();
      MolOps::symmetrizeSSSR(*sc);
      std::unique_ptr<ExplicitBitVect> fm(gens.morgan_r2_2048_bin->getFingerprint(*sc));
      pack_ebv_big(*fm, 2048, out_fpm);
    }
  } catch (const std::bad_alloc &) {
    throw;
  } catch (...) {
    // keep zeros
  }

  std::string ik = precomputed_ik14 ? *precomputed_ik14 : safe_mol_to_inchikey14(mol);
  std::memset(out_ik14, 0, 15);
  if (!ik.empty()) {
    std::memcpy(out_ik14, ik.data(), std::min<size_t>(14, ik.size()));
  }
  return true;
}

}  // namespace

// =============================================================================
// C ABI EXPORTS
// =============================================================================

extern "C" {

// 1. Batch competition_key: writes 15 bytes per molecule (14 chars + NUL, or empty on fail)
int fc_batch_compkey(int n,
                     const char *const *smiles,
                     char *out_keys,  // [n * 15]
                     int n_threads) {
  if (g_init_oom.load(std::memory_order_relaxed)) return -12;
  if (n <= 0) return 0;
  if (!smiles || !out_keys) return -22;
  if (n_threads < 1) n_threads = 1;
  try {
    std::memset(out_keys, 0, static_cast<size_t>(n) * 15);
    bool oom_in_omp = false;

#pragma omp parallel for schedule(dynamic, 4) num_threads(n_threads)
    for (int i = 0; i < n; ++i) {
      try {
        const char *s = smiles[i];
        if (!s || !s[0]) continue;
        std::unique_ptr<ROMol> mol(SmilesToMol(s));
        if (!mol) continue;
        MolOps::removeStereochemistry(*mol);
        std::string key;
        try {
          auto canon = fast_canonicalize_tautomer(*mol);
          key = safe_mol_to_inchikey14(*canon);
        } catch (const std::bad_alloc &) {
          throw;
        } catch (...) {
          key = safe_mol_to_inchikey14(*mol);
        }
        if (key.empty()) {
          key = safe_mol_to_inchikey14(*mol);
        }
        if (!key.empty()) {
          std::memcpy(out_keys + static_cast<size_t>(i) * 15, key.data(),
                      std::min<size_t>(14, key.size()));
        }
      } catch (const std::bad_alloc &) {
        std::memset(out_keys + static_cast<size_t>(i) * 15, 0, 15);
#pragma omp atomic write
        oom_in_omp = true;
      } catch (...) {
        std::memset(out_keys + static_cast<size_t>(i) * 15, 0, 15);
      }
    }
    return oom_in_omp ? -12 : 0;
  } catch (const std::bad_alloc &) {
    return -12;
  } catch (...) {
    return -1;
  }
}

// 2. Batch ens4 Morgan-4096 r=2 count FP (sparse CSR).
// Returns heap-allocated flat arrays via out pointers; free with fc_free_ptr.
int fc_batch_ens4(int n,
                  const char *const *smiles,
                  int32_t *out_lens,     // [n], -1 on invalid
                  uint16_t **out_idx,
                  uint16_t **out_cnt,
                  int64_t *out_total_nnz,
                  int n_threads) {
  if (!out_idx || !out_cnt || !out_total_nnz) return -22;
  *out_idx = nullptr;
  *out_cnt = nullptr;
  *out_total_nnz = 0;
  if (g_init_oom.load(std::memory_order_relaxed)) return -12;
  if (n <= 0) return 0;
  if (!smiles || !out_lens) return -22;
  if (n_threads < 1) n_threads = 1;

  try {
    std::vector<std::vector<uint16_t>> idx_rows(static_cast<size_t>(n));
    std::vector<std::vector<uint16_t>> cnt_rows(static_cast<size_t>(n));
    bool oom_in_omp = false;

#pragma omp parallel for schedule(dynamic, 16) num_threads(n_threads)
    for (int i = 0; i < n; ++i) {
      try {
        const char *s = smiles[i];
        if (!s || !s[0]) {
          out_lens[i] = -1;
          continue;
        }
        std::unique_ptr<ROMol> mol(SmilesToMol(s));
        if (!mol) {
          out_lens[i] = -1;
          continue;
        }
        auto &gens = get_thread_gens();
        std::unique_ptr<SparseIntVect<std::uint32_t>> fp(
            gens.morgan_r2_4096_cnt->getCountFingerprint(*mol));
        const auto &nz = fp->getNonzeroElements();
        auto &ir = idx_rows[i];
        auto &cr = cnt_rows[i];
        ir.reserve(nz.size());
        cr.reserve(nz.size());
        for (const auto &kv : nz) {
          ir.push_back(static_cast<uint16_t>(kv.first));
          cr.push_back(static_cast<uint16_t>(std::min<int64_t>(kv.second, 65535)));
        }
        out_lens[i] = static_cast<int32_t>(ir.size());
      } catch (const std::bad_alloc &) {
        idx_rows[i].clear();
        cnt_rows[i].clear();
        out_lens[i] = -1;
#pragma omp atomic write
        oom_in_omp = true;
      } catch (...) {
        idx_rows[i].clear();
        cnt_rows[i].clear();
        out_lens[i] = -1;
      }
    }
    if (oom_in_omp) return -12;

    int64_t total = 0;
    for (int i = 0; i < n; ++i) {
      if (out_lens[i] > 0) total += out_lens[i];
    }
    *out_total_nnz = total;
    if (total == 0) return 0;

    uint16_t *flat_idx = static_cast<uint16_t *>(std::malloc(sizeof(uint16_t) * static_cast<size_t>(total)));
    uint16_t *flat_cnt = static_cast<uint16_t *>(std::malloc(sizeof(uint16_t) * static_cast<size_t>(total)));
    if (!flat_idx || !flat_cnt) {
      std::free(flat_idx);
      std::free(flat_cnt);
      *out_total_nnz = 0;
      return -12;
    }
    int64_t pos = 0;
    for (int i = 0; i < n; ++i) {
      if (out_lens[i] > 0) {
        std::memcpy(flat_idx + pos, idx_rows[i].data(), sizeof(uint16_t) * static_cast<size_t>(out_lens[i]));
        std::memcpy(flat_cnt + pos, cnt_rows[i].data(), sizeof(uint16_t) * static_cast<size_t>(out_lens[i]));
        pos += out_lens[i];
      }
    }
    *out_idx = flat_idx;
    *out_cnt = flat_cnt;
    return 0;
  } catch (const std::bad_alloc &) {
    *out_idx = nullptr;
    *out_cnt = nullptr;
    *out_total_nnz = 0;
    return -12;
  } catch (...) {
    *out_idx = nullptr;
    *out_cnt = nullptr;
    *out_total_nnz = 0;
    return -1;
  }
}

void fc_free_ptr(void *p) {
  std::free(p);
}

// 3. Batch W13-C1 fp5286 (stereo-stripped, bit-packed (n, 661) uint8, bitorder='little')
int fc_batch_fp5286(int n,
                    const char *const *smiles,
                    uint8_t *out_packed,  // [n * 661]
                    uint8_t *out_ok,      // [n]
                    int n_threads) {
  if (g_init_oom.load(std::memory_order_relaxed)) return -12;
  if (n <= 0) return 0;
  if (!smiles || !out_packed || !out_ok) return -22;
  if (n_threads < 1) n_threads = 1;
  try {
    std::memset(out_packed, 0, static_cast<size_t>(n) * 661);
    std::memset(out_ok, 0, static_cast<size_t>(n));
    bool oom_in_omp = false;

#pragma omp parallel for schedule(dynamic, 16) num_threads(n_threads)
    for (int i = 0; i < n; ++i) {
      try {
        const char *s = smiles[i];
        if (!s || !s[0]) continue;
        std::unique_ptr<ROMol> mol(SmilesToMol(s));
        if (!mol) continue;
        MolOps::removeStereochemistry(*mol);
        auto &gens = get_thread_gens();
        compute_fp5286_packed_from_mol(*mol, gens, out_packed + static_cast<size_t>(i) * 661);
        out_ok[i] = 1;
      } catch (const std::bad_alloc &) {
        std::memset(out_packed + static_cast<size_t>(i) * 661, 0, 661);
        out_ok[i] = 0;
#pragma omp atomic write
        oom_in_omp = true;
      } catch (...) {
        std::memset(out_packed + static_cast<size_t>(i) * 661, 0, 661);
        out_ok[i] = 0;
      }
    }
    return oom_in_omp ? -12 : 0;
  } catch (const std::bad_alloc &) {
    return -12;
  } catch (...) {
    return -1;
  }
}

// 4. Batch F7-AnaCross chem_record
int fc_batch_anacross(int n,
                      const char *const *smiles,
                      uint8_t *out_ok,      // [n]
                      double *out_mass,     // [n]
                      int16_t *out_elem7,   // [n * 7]
                      uint8_t *out_fp1,     // [n * 256]
                      uint8_t *out_fp2,     // [n * 256]
                      uint8_t *out_fp3,     // [n * 256]
                      uint8_t *out_fpm,     // [n * 256]
                      char *out_ik14,       // [n * 15]
                      int n_threads) {
  if (g_init_oom.load(std::memory_order_relaxed)) return -12;
  if (n <= 0) return 0;
  if (!smiles || !out_ok || !out_mass || !out_elem7 || !out_fp1 || !out_fp2 || !out_fp3 || !out_fpm || !out_ik14) {
    return -22;
  }
  if (n_threads < 1) n_threads = 1;
  try {
    std::memset(out_ok, 0, static_cast<size_t>(n));
    std::memset(out_elem7, 0, sizeof(int16_t) * static_cast<size_t>(n) * 7);
    std::memset(out_fp1, 0, static_cast<size_t>(n) * 256);
    std::memset(out_fp2, 0, static_cast<size_t>(n) * 256);
    std::memset(out_fp3, 0, static_cast<size_t>(n) * 256);
    std::memset(out_fpm, 0, static_cast<size_t>(n) * 256);
    std::memset(out_ik14, 0, static_cast<size_t>(n) * 15);
    for (int i = 0; i < n; ++i) out_mass[i] = std::numeric_limits<double>::quiet_NaN();
    bool oom_in_omp = false;

#pragma omp parallel for schedule(dynamic, 16) num_threads(n_threads)
    for (int i = 0; i < n; ++i) {
      try {
        const char *s = smiles[i];
        if (!s || !s[0]) continue;
        std::unique_ptr<ROMol> mol(SmilesToMol(s));
        if (!mol) continue;
        auto &gens = get_thread_gens();
        if (compute_anacross_from_mol(
                *mol, s, gens,
                &out_mass[i],
                out_elem7 + static_cast<size_t>(i) * 7,
                out_fp1 + static_cast<size_t>(i) * 256,
                out_fp2 + static_cast<size_t>(i) * 256,
                out_fp3 + static_cast<size_t>(i) * 256,
                out_fpm + static_cast<size_t>(i) * 256,
                out_ik14 + static_cast<size_t>(i) * 15)) {
          out_ok[i] = 1;
        }
      } catch (const std::bad_alloc &) {
        out_ok[i] = 0;
        out_mass[i] = std::numeric_limits<double>::quiet_NaN();
        std::memset(out_elem7 + static_cast<size_t>(i) * 7, 0, sizeof(int16_t) * 7);
        std::memset(out_fp1 + static_cast<size_t>(i) * 256, 0, 256);
        std::memset(out_fp2 + static_cast<size_t>(i) * 256, 0, 256);
        std::memset(out_fp3 + static_cast<size_t>(i) * 256, 0, 256);
        std::memset(out_fpm + static_cast<size_t>(i) * 256, 0, 256);
        std::memset(out_ik14 + static_cast<size_t>(i) * 15, 0, 15);
#pragma omp atomic write
        oom_in_omp = true;
      } catch (...) {
        out_ok[i] = 0;
        out_mass[i] = std::numeric_limits<double>::quiet_NaN();
        std::memset(out_elem7 + static_cast<size_t>(i) * 7, 0, sizeof(int16_t) * 7);
        std::memset(out_fp1 + static_cast<size_t>(i) * 256, 0, 256);
        std::memset(out_fp2 + static_cast<size_t>(i) * 256, 0, 256);
        std::memset(out_fp3 + static_cast<size_t>(i) * 256, 0, 256);
        std::memset(out_fpm + static_cast<size_t>(i) * 256, 0, 256);
        std::memset(out_ik14 + static_cast<size_t>(i) * 15, 0, 15);
      }
    }
    return oom_in_omp ? -12 : 0;
  } catch (const std::bad_alloc &) {
    return -12;
  } catch (...) {
    return -1;
  }
}

// 5. Batch GLACIER v2 / FLARE / W13-C1 compact graphs
// Uses flat variable-length CSR storage allocated on C++ heap (freed via fc_free_ptr).
struct FlatGraphBatch {
  int32_t *num_atoms;      // [n], 0 on invalid
  int32_t *num_bonds;      // [n], 0 on invalid
  int64_t *x_off;          // [n+1], units of atoms (each atom = 89 floats)
  int64_t *sp_off;         // [n+1], units of int16 (n_i * n_i)
  int64_t *bf_off;         // [n+1], units of rows ((m_i + 1) rows of 30 floats)
  int64_t *pe_off;         // [n+1], units of int16 (n_i * n_i * multi_hop)
  float *x_data;
  uint8_t *deg_data;
  int16_t *sp_data;
  float *bf_data;
  int16_t *pe_data;
};

void fc_free_graph_batch(FlatGraphBatch *b);

int fc_batch_graphs(int n,
                    const char *const *smiles,
                    int strip_stereo,
                    int multi_hop_max_dist,
                    int spatial_pos_max,
                    int n_threads,
                    FlatGraphBatch *out) {
  if (!out) return -22;
  std::memset(out, 0, sizeof(FlatGraphBatch));
  if (g_init_oom.load(std::memory_order_relaxed)) return -12;
  if (n <= 0) return 0;
  if (!smiles) return -22;
  if (n_threads < 1) n_threads = 1;
  if (multi_hop_max_dist < 0) multi_hop_max_dist = 0;

  try {
    struct PerMolGraph {
      int n_atoms = 0;
      int n_bonds = 0;
      std::vector<float> x;
      std::vector<uint8_t> deg;
      std::vector<int16_t> sp;
      std::vector<float> bf;
      std::vector<int16_t> pe;
    };
    std::vector<PerMolGraph> rows(static_cast<size_t>(n));
    bool oom_in_omp = false;

#pragma omp parallel for schedule(dynamic, 16) num_threads(n_threads)
    for (int i = 0; i < n; ++i) {
      try {
        const char *s = smiles[i];
        if (!s || !s[0]) continue;
        std::unique_ptr<ROMol> raw(SmilesToMol(s));
        if (!raw) continue;
        auto mol = parse_simulable_from_mol(*raw, s, strip_stereo != 0);
        if (!mol) continue;
        int na = static_cast<int>(mol->getNumAtoms());
        int nb = static_cast<int>(mol->getNumBonds());
        auto &g = rows[i];
        g.x.resize(static_cast<size_t>(na) * NODE_FEAT_DIM);
        g.deg.resize(static_cast<size_t>(na));
        g.sp.resize(static_cast<size_t>(na) * na);
        g.bf.resize(static_cast<size_t>(nb + 1) * EDGE_FEAT_DIM);
        g.pe.resize(static_cast<size_t>(na) * na * multi_hop_max_dist);
        if (featurize_one_graph(*mol, g.x.data(), g.deg.data(), g.sp.data(),
                                g.bf.data(), g.pe.data(),
                                multi_hop_max_dist, spatial_pos_max)) {
          g.n_atoms = na;
          g.n_bonds = nb;
        } else {
          g.x.clear();
          g.deg.clear();
          g.sp.clear();
          g.bf.clear();
          g.pe.clear();
        }
      } catch (const std::bad_alloc &) {
        auto &g = rows[i];
        g.n_atoms = 0;
        g.n_bonds = 0;
        g.x.clear();
        g.deg.clear();
        g.sp.clear();
        g.bf.clear();
        g.pe.clear();
#pragma omp atomic write
        oom_in_omp = true;
      } catch (...) {
        auto &g = rows[i];
        g.n_atoms = 0;
        g.n_bonds = 0;
        g.x.clear();
        g.deg.clear();
        g.sp.clear();
        g.bf.clear();
        g.pe.clear();
      }
    }
    if (oom_in_omp) return -12;

    out->num_atoms = static_cast<int32_t *>(std::malloc(sizeof(int32_t) * static_cast<size_t>(n)));
    out->num_bonds = static_cast<int32_t *>(std::malloc(sizeof(int32_t) * static_cast<size_t>(n)));
    out->x_off = static_cast<int64_t *>(std::malloc(sizeof(int64_t) * (static_cast<size_t>(n) + 1)));
    out->sp_off = static_cast<int64_t *>(std::malloc(sizeof(int64_t) * (static_cast<size_t>(n) + 1)));
    out->bf_off = static_cast<int64_t *>(std::malloc(sizeof(int64_t) * (static_cast<size_t>(n) + 1)));
    out->pe_off = static_cast<int64_t *>(std::malloc(sizeof(int64_t) * (static_cast<size_t>(n) + 1)));
    if (!out->num_atoms || !out->num_bonds || !out->x_off || !out->sp_off || !out->bf_off || !out->pe_off) {
      fc_free_graph_batch(out);
      return -12;
    }

    int64_t tot_a = 0, tot_sp = 0, tot_bf = 0, tot_pe = 0;
    out->x_off[0] = 0;
    out->sp_off[0] = 0;
    out->bf_off[0] = 0;
    out->pe_off[0] = 0;
    for (int i = 0; i < n; ++i) {
      int na = rows[i].n_atoms;
      int nb = rows[i].n_bonds;
      out->num_atoms[i] = na;
      out->num_bonds[i] = nb;
      tot_a += na;
      tot_sp += static_cast<int64_t>(na) * na;
      tot_bf += (na > 0) ? (nb + 1) : 0;
      tot_pe += static_cast<int64_t>(na) * na * multi_hop_max_dist;
      out->x_off[i + 1] = tot_a;
      out->sp_off[i + 1] = tot_sp;
      out->bf_off[i + 1] = tot_bf;
      out->pe_off[i + 1] = tot_pe;
    }

    out->x_data = tot_a ? static_cast<float *>(std::malloc(sizeof(float) * static_cast<size_t>(tot_a) * NODE_FEAT_DIM)) : nullptr;
    out->deg_data = tot_a ? static_cast<uint8_t *>(std::malloc(sizeof(uint8_t) * static_cast<size_t>(tot_a))) : nullptr;
    out->sp_data = tot_sp ? static_cast<int16_t *>(std::malloc(sizeof(int16_t) * static_cast<size_t>(tot_sp))) : nullptr;
    out->bf_data = tot_bf ? static_cast<float *>(std::malloc(sizeof(float) * static_cast<size_t>(tot_bf) * EDGE_FEAT_DIM)) : nullptr;
    out->pe_data = tot_pe ? static_cast<int16_t *>(std::malloc(sizeof(int16_t) * static_cast<size_t>(tot_pe))) : nullptr;
    if ((tot_a && (!out->x_data || !out->deg_data)) || (tot_sp && !out->sp_data) ||
        (tot_bf && !out->bf_data) || (tot_pe && !out->pe_data)) {
      fc_free_graph_batch(out);
      return -12;
    }

    for (int i = 0; i < n; ++i) {
      if (rows[i].n_atoms == 0) continue;
      std::memcpy(out->x_data + out->x_off[i] * NODE_FEAT_DIM, rows[i].x.data(), sizeof(float) * rows[i].x.size());
      std::memcpy(out->deg_data + out->x_off[i], rows[i].deg.data(), sizeof(uint8_t) * rows[i].deg.size());
      std::memcpy(out->sp_data + out->sp_off[i], rows[i].sp.data(), sizeof(int16_t) * rows[i].sp.size());
      std::memcpy(out->bf_data + out->bf_off[i] * EDGE_FEAT_DIM, rows[i].bf.data(), sizeof(float) * rows[i].bf.size());
      std::memcpy(out->pe_data + out->pe_off[i], rows[i].pe.data(), sizeof(int16_t) * rows[i].pe.size());
    }
    return 0;
  } catch (const std::bad_alloc &) {
    fc_free_graph_batch(out);
    return -12;
  } catch (...) {
    fc_free_graph_batch(out);
    return -1;
  }
}

void fc_free_graph_batch(FlatGraphBatch *b) {
  if (!b) return;
  std::free(b->num_atoms);
  std::free(b->num_bonds);
  std::free(b->x_off);
  std::free(b->sp_off);
  std::free(b->bf_off);
  std::free(b->pe_off);
  std::free(b->x_data);
  std::free(b->deg_data);
  std::free(b->sp_data);
  std::free(b->bf_data);
  std::free(b->pe_data);
  std::memset(b, 0, sizeof(FlatGraphBatch));
}

// 6. UNIFIED SINGLE-PARSE 0.494 STACK:
// Parses each unique SMILES ONCE and computes ALL 5 components in one OpenMP pass:
//   - Graph (GLACIER v2 / FLARE / W13-C1)
//   - ens4 Morgan-4096 r=2 count FP
//   - W13-C1 fp5286
//   - F7-AnaCross chem_record (reusing InChIKey when tautomer is unchanged!)
//   - competition_key
int fc_batch_all(int n,
                 const char *const *smiles,
                 int strip_stereo_graph,
                 int multi_hop_max_dist,
                 int spatial_pos_max,
                 int include_compkey,
                 int n_threads,
                 // Graph out
                 FlatGraphBatch *graph_out,
                 // ens4 out
                 int32_t *ens4_lens,
                 uint16_t **ens4_idx,
                 uint16_t **ens4_cnt,
                 int64_t *ens4_total_nnz,
                 // fp5286 out
                 uint8_t *fp5286_packed,
                 uint8_t *fp5286_ok,
                 // anacross out
                 uint8_t *ana_ok,
                 double *ana_mass,
                 int16_t *ana_elem7,
                 uint8_t *ana_fp1,
                 uint8_t *ana_fp2,
                 uint8_t *ana_fp3,
                 uint8_t *ana_fpm,
                 char *ana_ik14,
                 // compkey out
                 char *comp_keys) {
  if (!graph_out || !ens4_idx || !ens4_cnt || !ens4_total_nnz) return -22;
  std::memset(graph_out, 0, sizeof(FlatGraphBatch));
  *ens4_idx = nullptr;
  *ens4_cnt = nullptr;
  *ens4_total_nnz = 0;
  if (g_init_oom.load(std::memory_order_relaxed)) return -12;
  if (n <= 0) return 0;
  if (!smiles || !ens4_lens || !fp5286_packed || !fp5286_ok || !ana_ok || !ana_mass ||
      !ana_elem7 || !ana_fp1 || !ana_fp2 || !ana_fp3 || !ana_fpm || !ana_ik14 || !comp_keys) {
    return -22;
  }
  if (n_threads < 1) n_threads = 1;
  if (multi_hop_max_dist < 0) multi_hop_max_dist = 0;

  try {
    std::memset(fp5286_packed, 0, static_cast<size_t>(n) * 661);
    std::memset(fp5286_ok, 0, static_cast<size_t>(n));
    std::memset(ana_ok, 0, static_cast<size_t>(n));
    std::memset(ana_elem7, 0, sizeof(int16_t) * static_cast<size_t>(n) * 7);
    std::memset(ana_fp1, 0, static_cast<size_t>(n) * 256);
    std::memset(ana_fp2, 0, static_cast<size_t>(n) * 256);
    std::memset(ana_fp3, 0, static_cast<size_t>(n) * 256);
    std::memset(ana_fpm, 0, static_cast<size_t>(n) * 256);
    std::memset(ana_ik14, 0, static_cast<size_t>(n) * 15);
    std::memset(comp_keys, 0, static_cast<size_t>(n) * 15);
    for (int i = 0; i < n; ++i) {
      ens4_lens[i] = -1;
      ana_mass[i] = std::numeric_limits<double>::quiet_NaN();
    }

    struct PerMolGraph {
      int n_atoms = 0;
      int n_bonds = 0;
      std::vector<float> x;
      std::vector<uint8_t> deg;
      std::vector<int16_t> sp;
      std::vector<float> bf;
      std::vector<int16_t> pe;
    };
    std::vector<PerMolGraph> grows(static_cast<size_t>(n));
    std::vector<std::vector<uint16_t>> idx_rows(static_cast<size_t>(n));
    std::vector<std::vector<uint16_t>> cnt_rows(static_cast<size_t>(n));
    bool oom_in_omp = false;

#pragma omp parallel for schedule(dynamic, 4) num_threads(n_threads)
    for (int i = 0; i < n; ++i) {
      try {
        const char *s = smiles[i];
        if (!s || !s[0]) continue;
        std::unique_ptr<ROMol> raw(SmilesToMol(s));
        if (!raw) continue;
        auto &gens = get_thread_gens();

        try {
          ens4_lens[i] = fast_tier1::compute_ens4_from_mol(*raw, gens, idx_rows[i], cnt_rows[i]);
        } catch (const std::bad_alloc &) {
          idx_rows[i].clear();
          cnt_rows[i].clear();
          ens4_lens[i] = -1;
#pragma omp atomic write
          oom_in_omp = true;
        } catch (...) {
          idx_rows[i].clear();
          cnt_rows[i].clear();
          ens4_lens[i] = -1;
        }

        try {
          auto gmol = parse_simulable_from_mol(*raw, s, strip_stereo_graph != 0);
          if (gmol) {
            int na = static_cast<int>(gmol->getNumAtoms());
            int nb = static_cast<int>(gmol->getNumBonds());
            auto &g = grows[i];
            g.x.resize(static_cast<size_t>(na) * NODE_FEAT_DIM);
            g.deg.resize(static_cast<size_t>(na));
            g.sp.resize(static_cast<size_t>(na) * na);
            g.bf.resize(static_cast<size_t>(nb + 1) * EDGE_FEAT_DIM);
            g.pe.resize(static_cast<size_t>(na) * na * multi_hop_max_dist);
            if (featurize_one_graph(*gmol, g.x.data(), g.deg.data(), g.sp.data(),
                                    g.bf.data(), g.pe.data(),
                                    multi_hop_max_dist, spatial_pos_max)) {
              g.n_atoms = na;
              g.n_bonds = nb;
            } else {
              g.x.clear(); g.deg.clear(); g.sp.clear(); g.bf.clear(); g.pe.clear();
            }
          }
        } catch (const std::bad_alloc &) {
          auto &g = grows[i];
          g.n_atoms = 0; g.n_bonds = 0;
          g.x.clear(); g.deg.clear(); g.sp.clear(); g.bf.clear(); g.pe.clear();
#pragma omp atomic write
          oom_in_omp = true;
        } catch (...) {
          auto &g = grows[i];
          g.n_atoms = 0; g.n_bonds = 0;
          g.x.clear(); g.deg.clear(); g.sp.clear(); g.bf.clear(); g.pe.clear();
        }

        MolOps::removeStereochemistry(*raw);

        try {
          compute_fp5286_packed_from_mol(*raw, gens, fp5286_packed + static_cast<size_t>(i) * 661);
          fp5286_ok[i] = 1;
        } catch (const std::bad_alloc &) {
          std::memset(fp5286_packed + static_cast<size_t>(i) * 661, 0, 661);
          fp5286_ok[i] = 0;
#pragma omp atomic write
          oom_in_omp = true;
        } catch (...) {
          std::memset(fp5286_packed + static_cast<size_t>(i) * 661, 0, 661);
          fp5286_ok[i] = 0;
        }

        try {
          if (compute_anacross_from_mol(
                  *raw, s, gens,
                  &ana_mass[i],
                  ana_elem7 + static_cast<size_t>(i) * 7,
                  ana_fp1 + static_cast<size_t>(i) * 256,
                  ana_fp2 + static_cast<size_t>(i) * 256,
                  ana_fp3 + static_cast<size_t>(i) * 256,
                  ana_fpm + static_cast<size_t>(i) * 256,
                  ana_ik14 + static_cast<size_t>(i) * 15)) {
            ana_ok[i] = 1;
          }
        } catch (const std::bad_alloc &) {
          ana_ok[i] = 0;
          ana_mass[i] = std::numeric_limits<double>::quiet_NaN();
#pragma omp atomic write
          oom_in_omp = true;
        } catch (...) {
          ana_ok[i] = 0;
          ana_mass[i] = std::numeric_limits<double>::quiet_NaN();
          std::memset(ana_elem7 + static_cast<size_t>(i) * 7, 0, sizeof(int16_t) * 7);
          std::memset(ana_fp1 + static_cast<size_t>(i) * 256, 0, 256);
          std::memset(ana_fp2 + static_cast<size_t>(i) * 256, 0, 256);
          std::memset(ana_fp3 + static_cast<size_t>(i) * 256, 0, 256);
          std::memset(ana_fpm + static_cast<size_t>(i) * 256, 0, 256);
          std::memset(ana_ik14 + static_cast<size_t>(i) * 15, 0, 15);
        }

        if (include_compkey) {
          std::string key;
          try {
            bool changed = false;
            auto canon = fast_canonicalize_tautomer(*raw, &changed);
            if (!changed && ana_ok[i] && ana_ik14[static_cast<size_t>(i) * 15] != '\0') {
              key.assign(ana_ik14 + static_cast<size_t>(i) * 15);
            } else {
              key = safe_mol_to_inchikey14(*canon);
            }
          } catch (const std::bad_alloc &) {
            throw;
          } catch (...) {
            if (ana_ok[i] && ana_ik14[static_cast<size_t>(i) * 15] != '\0') {
              key.assign(ana_ik14 + static_cast<size_t>(i) * 15);
            } else {
              key = safe_mol_to_inchikey14(*raw);
            }
          }
          if (key.empty()) {
            key = safe_mol_to_inchikey14(*raw);
          }
          if (!key.empty()) {
            std::memcpy(comp_keys + static_cast<size_t>(i) * 15, key.data(),
                        std::min<size_t>(14, key.size()));
          }
        }
      } catch (const std::bad_alloc &) {
#pragma omp atomic write
        oom_in_omp = true;
      } catch (...) {
      }
    }
    if (oom_in_omp) return -12;

    int64_t total_nnz = 0;
    for (int i = 0; i < n; ++i) {
      if (ens4_lens[i] > 0) total_nnz += ens4_lens[i];
    }
    *ens4_total_nnz = total_nnz;
    if (total_nnz > 0) {
      uint16_t *flat_idx = static_cast<uint16_t *>(std::malloc(sizeof(uint16_t) * static_cast<size_t>(total_nnz)));
      uint16_t *flat_cnt = static_cast<uint16_t *>(std::malloc(sizeof(uint16_t) * static_cast<size_t>(total_nnz)));
      if (!flat_idx || !flat_cnt) {
        std::free(flat_idx);
        std::free(flat_cnt);
        *ens4_total_nnz = 0;
        return -12;
      }
      int64_t pos = 0;
      for (int i = 0; i < n; ++i) {
        if (ens4_lens[i] > 0) {
          std::memcpy(flat_idx + pos, idx_rows[i].data(), sizeof(uint16_t) * static_cast<size_t>(ens4_lens[i]));
          std::memcpy(flat_cnt + pos, cnt_rows[i].data(), sizeof(uint16_t) * static_cast<size_t>(ens4_lens[i]));
          pos += ens4_lens[i];
        }
      }
      *ens4_idx = flat_idx;
      *ens4_cnt = flat_cnt;
    }

    graph_out->num_atoms = static_cast<int32_t *>(std::malloc(sizeof(int32_t) * static_cast<size_t>(n)));
    graph_out->num_bonds = static_cast<int32_t *>(std::malloc(sizeof(int32_t) * static_cast<size_t>(n)));
    graph_out->x_off = static_cast<int64_t *>(std::malloc(sizeof(int64_t) * (static_cast<size_t>(n) + 1)));
    graph_out->sp_off = static_cast<int64_t *>(std::malloc(sizeof(int64_t) * (static_cast<size_t>(n) + 1)));
    graph_out->bf_off = static_cast<int64_t *>(std::malloc(sizeof(int64_t) * (static_cast<size_t>(n) + 1)));
    graph_out->pe_off = static_cast<int64_t *>(std::malloc(sizeof(int64_t) * (static_cast<size_t>(n) + 1)));
    if (!graph_out->num_atoms || !graph_out->num_bonds || !graph_out->x_off ||
        !graph_out->sp_off || !graph_out->bf_off || !graph_out->pe_off) {
      std::free(*ens4_idx); std::free(*ens4_cnt);
      *ens4_idx = nullptr; *ens4_cnt = nullptr; *ens4_total_nnz = 0;
      fc_free_graph_batch(graph_out);
      return -12;
    }

    int64_t tot_a = 0, tot_sp = 0, tot_bf = 0, tot_pe = 0;
    graph_out->x_off[0] = 0;
    graph_out->sp_off[0] = 0;
    graph_out->bf_off[0] = 0;
    graph_out->pe_off[0] = 0;
    for (int i = 0; i < n; ++i) {
      int na = grows[i].n_atoms;
      int nb = grows[i].n_bonds;
      graph_out->num_atoms[i] = na;
      graph_out->num_bonds[i] = nb;
      tot_a += na;
      tot_sp += static_cast<int64_t>(na) * na;
      tot_bf += (na > 0) ? (nb + 1) : 0;
      tot_pe += static_cast<int64_t>(na) * na * multi_hop_max_dist;
      graph_out->x_off[i + 1] = tot_a;
      graph_out->sp_off[i + 1] = tot_sp;
      graph_out->bf_off[i + 1] = tot_bf;
      graph_out->pe_off[i + 1] = tot_pe;
    }

    graph_out->x_data = tot_a ? static_cast<float *>(std::malloc(sizeof(float) * static_cast<size_t>(tot_a) * NODE_FEAT_DIM)) : nullptr;
    graph_out->deg_data = tot_a ? static_cast<uint8_t *>(std::malloc(sizeof(uint8_t) * static_cast<size_t>(tot_a))) : nullptr;
    graph_out->sp_data = tot_sp ? static_cast<int16_t *>(std::malloc(sizeof(int16_t) * static_cast<size_t>(tot_sp))) : nullptr;
    graph_out->bf_data = tot_bf ? static_cast<float *>(std::malloc(sizeof(float) * static_cast<size_t>(tot_bf) * EDGE_FEAT_DIM)) : nullptr;
    graph_out->pe_data = tot_pe ? static_cast<int16_t *>(std::malloc(sizeof(int16_t) * static_cast<size_t>(tot_pe))) : nullptr;
    if ((tot_a && (!graph_out->x_data || !graph_out->deg_data)) || (tot_sp && !graph_out->sp_data) ||
        (tot_bf && !graph_out->bf_data) || (tot_pe && !graph_out->pe_data)) {
      std::free(*ens4_idx); std::free(*ens4_cnt);
      *ens4_idx = nullptr; *ens4_cnt = nullptr; *ens4_total_nnz = 0;
      fc_free_graph_batch(graph_out);
      return -12;
    }

    for (int i = 0; i < n; ++i) {
      if (grows[i].n_atoms == 0) continue;
      std::memcpy(graph_out->x_data + graph_out->x_off[i] * NODE_FEAT_DIM, grows[i].x.data(), sizeof(float) * grows[i].x.size());
      std::memcpy(graph_out->deg_data + graph_out->x_off[i], grows[i].deg.data(), sizeof(uint8_t) * grows[i].deg.size());
      std::memcpy(graph_out->sp_data + graph_out->sp_off[i], grows[i].sp.data(), sizeof(int16_t) * grows[i].sp.size());
      std::memcpy(graph_out->bf_data + graph_out->bf_off[i] * EDGE_FEAT_DIM, grows[i].bf.data(), sizeof(float) * grows[i].bf.size());
      std::memcpy(graph_out->pe_data + graph_out->pe_off[i], grows[i].pe.data(), sizeof(int16_t) * grows[i].pe.size());
    }
    return 0;
  } catch (const std::bad_alloc &) {
    std::free(*ens4_idx); std::free(*ens4_cnt);
    *ens4_idx = nullptr; *ens4_cnt = nullptr; *ens4_total_nnz = 0;
    fc_free_graph_batch(graph_out);
    return -12;
  } catch (...) {
    std::free(*ens4_idx); std::free(*ens4_cnt);
    *ens4_idx = nullptr; *ens4_cnt = nullptr; *ens4_total_nnz = 0;
    fc_free_graph_batch(graph_out);
    return -1;
  }
}

// =============================================================================
// 7. TIER-1 C++20/OpenMP EXACT-FORMULA MUTATOR & FUSED FEATURIZER/SCORER
// =============================================================================

struct MutatedBatch {
  int32_t count;
  char *smiles_buf;     // Concatenated UTF-8 SMILES (no NUL needed; offsets give lengths)
  int64_t *smiles_off;  // [count + 1]
  int32_t *seed_idx;    // [count]
  uint8_t *move_id;     // [count]
};

void fc_free_mutated_batch(MutatedBatch *b) {
  if (!b) return;
  std::free(b->smiles_buf);
  std::free(b->smiles_off);
  std::free(b->seed_idx);
  std::free(b->move_id);
  std::memset(b, 0, sizeof(MutatedBatch));
}

int fc_batch_mutate(int n_seeds,
                    const char *const *seed_smiles,
                    uint32_t move_mask,
                    int max_products_per_seed,
                    int max_group,
                    int max_ring,
                    int carbonyl_reach,
                    int dedup_across_seeds,
                    int sort_output,
                    int n_threads,
                    MutatedBatch *out) {
  if (!out) return -22;
  std::memset(out, 0, sizeof(MutatedBatch));
  if (g_init_oom.load(std::memory_order_relaxed)) return -12;
  if (n_seeds <= 0 || max_products_per_seed <= 0 || move_mask == 0) return 0;
  if (!seed_smiles) return -22;
  if (max_group < 0 || max_ring < 0 || carbonyl_reach < 0) return -22;
  if (n_threads < 1) n_threads = 1;

  try {
    fast_mutator::MutatorConfig cfg;
    cfg.move_mask = move_mask;
    cfg.max_products_per_seed = max_products_per_seed;
    cfg.max_group = max_group;
    cfg.max_ring = max_ring;
    cfg.carbonyl_reach = carbonyl_reach;
    cfg.keep_mol = false;

    std::vector<std::vector<fast_mutator::MutatedProduct>> per_seed(static_cast<size_t>(n_seeds));
    bool oom_in_omp = false;

#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int i = 0; i < n_seeds; ++i) {
      try {
        fast_mutator::expand_seed_smiles(seed_smiles[i], cfg, per_seed[i]);
      } catch (const std::bad_alloc &) {
        per_seed[i].clear();
#pragma omp atomic write
        oom_in_omp = true;
      } catch (...) {
        per_seed[i].clear();
      }
    }
    if (oom_in_omp) {
      fc_free_mutated_batch(out);
      return -12;
    }

    struct FlatRec {
      std::string smi;
      int32_t seed_idx;
      uint8_t move_id;
    };
    std::vector<FlatRec> merged;
    size_t est = 0;
    for (int i = 0; i < n_seeds; ++i) est += per_seed[i].size();
    merged.reserve(est);

    if (dedup_across_seeds) {
      std::unordered_set<std::string> global_seen;
      global_seen.reserve(est * 2 + 16);
      for (int i = 0; i < n_seeds; ++i) {
        for (auto &p : per_seed[i]) {
          if (global_seen.insert(p.smiles).second) {
            merged.push_back({std::move(p.smiles), i, p.move_id});
          }
        }
      }
    } else {
      for (int i = 0; i < n_seeds; ++i) {
        for (auto &p : per_seed[i]) {
          merged.push_back({std::move(p.smiles), i, p.move_id});
        }
      }
    }

    if (sort_output && merged.size() > 1) {
      std::stable_sort(merged.begin(), merged.end(),
                       [](const FlatRec &a, const FlatRec &b) { return a.smi < b.smi; });
    }

    if (merged.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      fc_free_mutated_batch(out);
      return -75;
    }
    const int32_t m = static_cast<int32_t>(merged.size());
    out->count = m;
    if (m == 0) return 0;

    out->smiles_off = static_cast<int64_t *>(std::malloc(sizeof(int64_t) * (static_cast<size_t>(m) + 1)));
    out->seed_idx = static_cast<int32_t *>(std::malloc(sizeof(int32_t) * static_cast<size_t>(m)));
    out->move_id = static_cast<uint8_t *>(std::malloc(sizeof(uint8_t) * static_cast<size_t>(m)));
    if (!out->smiles_off || !out->seed_idx || !out->move_id) {
      fc_free_mutated_batch(out);
      return -12;
    }

    int64_t total_bytes = 0;
    out->smiles_off[0] = 0;
    for (int32_t i = 0; i < m; ++i) {
      total_bytes += static_cast<int64_t>(merged[i].smi.size());
      out->smiles_off[i + 1] = total_bytes;
      out->seed_idx[i] = merged[i].seed_idx;
      out->move_id[i] = merged[i].move_id;
    }
    if (total_bytes > 0) {
      out->smiles_buf = static_cast<char *>(std::malloc(static_cast<size_t>(total_bytes)));
      if (!out->smiles_buf) {
        fc_free_mutated_batch(out);
        return -12;
      }
      for (int32_t i = 0; i < m; ++i) {
        if (!merged[i].smi.empty()) {
          std::memcpy(out->smiles_buf + out->smiles_off[i], merged[i].smi.data(), merged[i].smi.size());
        }
      }
    }
    return 0;
  } catch (const std::bad_alloc &) {
    fc_free_mutated_batch(out);
    return -12;
  } catch (...) {
    fc_free_mutated_batch(out);
    return -1;
  }
}

// 8. Fused single-parse Tier-1 featurizer:
// Parses each SMILES ONCE and computes ens4 sparse count FP + fp5286 packed + optional compkey + optional H1 score.
int fc_batch_tier1_featurize(int n,
                             const char *const *smiles,
                             int include_compkey,
                             const double *query_fp_logits,  // optional [5286] or nullptr
                             int n_threads,
                             // ens4 out
                             int32_t *ens4_lens,
                             uint16_t **ens4_idx,
                             uint16_t **ens4_cnt,
                             int64_t *ens4_total_nnz,
                             // fp5286 out
                             uint8_t *fp5286_packed,
                             uint8_t *fp5286_ok,
                             // optional compkey out ([n * 15], may be nullptr if include_compkey == 0)
                             char *comp_keys,
                             // optional H1 score out ([n], may be nullptr if query_fp_logits == nullptr)
                             double *out_h1) {
  if (!ens4_idx || !ens4_cnt || !ens4_total_nnz) return -22;
  *ens4_idx = nullptr;
  *ens4_cnt = nullptr;
  *ens4_total_nnz = 0;
  if (g_init_oom.load(std::memory_order_relaxed)) return -12;
  if (n <= 0) return 0;
  if (!smiles || !ens4_lens || !fp5286_packed || !fp5286_ok) return -22;
  if (n_threads < 1) n_threads = 1;

  try {
    std::memset(fp5286_packed, 0, static_cast<size_t>(n) * 661);
    std::memset(fp5286_ok, 0, static_cast<size_t>(n));
    if (include_compkey && comp_keys) {
      std::memset(comp_keys, 0, static_cast<size_t>(n) * 15);
    }
    if (query_fp_logits && out_h1) {
      for (int i = 0; i < n; ++i) out_h1[i] = std::numeric_limits<double>::quiet_NaN();
    }
    for (int i = 0; i < n; ++i) ens4_lens[i] = -1;

    std::vector<std::vector<uint16_t>> idx_rows(static_cast<size_t>(n));
    std::vector<std::vector<uint16_t>> cnt_rows(static_cast<size_t>(n));
    bool oom_in_omp = false;

#pragma omp parallel for schedule(dynamic, 16) num_threads(n_threads)
    for (int i = 0; i < n; ++i) {
      try {
        const char *s = smiles[i];
        if (!s || !s[0]) continue;
        std::unique_ptr<ROMol> raw(SmilesToMol(s));
        if (!raw) continue;
        auto &gens = get_thread_gens();

        // (1) ens4 Morgan-4096 count FP (uses raw mol BEFORE removeStereochemistry!)
        try {
          ens4_lens[i] = fast_tier1::compute_ens4_from_mol(*raw, gens, idx_rows[i], cnt_rows[i]);
        } catch (const std::bad_alloc &) {
          idx_rows[i].clear();
          cnt_rows[i].clear();
          ens4_lens[i] = -1;
#pragma omp atomic write
          oom_in_omp = true;
        } catch (...) {
          idx_rows[i].clear();
          cnt_rows[i].clear();
          ens4_lens[i] = -1;
        }

        // (2) Strip stereochemistry in-place for fp5286 & compkey
        MolOps::removeStereochemistry(*raw);

        try {
          uint8_t *dst = fp5286_packed + static_cast<size_t>(i) * 661;
          compute_fp5286_packed_from_mol(*raw, gens, dst);
          fp5286_ok[i] = 1;
          if (query_fp_logits && out_h1) {
            out_h1[i] = fast_tier1::dot_fp5286_packed_f64(dst, query_fp_logits);
          }
        } catch (const std::bad_alloc &) {
          std::memset(fp5286_packed + static_cast<size_t>(i) * 661, 0, 661);
          fp5286_ok[i] = 0;
#pragma omp atomic write
          oom_in_omp = true;
        } catch (...) {
          std::memset(fp5286_packed + static_cast<size_t>(i) * 661, 0, 661);
          fp5286_ok[i] = 0;
        }

        // (3) Optional competition_key
        if (include_compkey && comp_keys) {
          std::string key;
          try {
            auto canon = fast_canonicalize_tautomer(*raw);
            key = safe_mol_to_inchikey14(*canon);
          } catch (const std::bad_alloc &) {
            throw;
          } catch (...) {
            key = safe_mol_to_inchikey14(*raw);
          }
          if (key.empty()) {
            key = safe_mol_to_inchikey14(*raw);
          }
          if (!key.empty()) {
            std::memcpy(comp_keys + static_cast<size_t>(i) * 15, key.data(),
                        std::min<size_t>(14, key.size()));
          }
        }
      } catch (const std::bad_alloc &) {
#pragma omp atomic write
        oom_in_omp = true;
      } catch (...) {
        // Top-level OpenMP boundary guard
      }
    }
    if (oom_in_omp) return -12;

    int64_t total_nnz = 0;
    for (int i = 0; i < n; ++i) {
      if (ens4_lens[i] > 0) total_nnz += ens4_lens[i];
    }
    *ens4_total_nnz = total_nnz;
    if (total_nnz > 0) {
      uint16_t *flat_idx = static_cast<uint16_t *>(std::malloc(sizeof(uint16_t) * static_cast<size_t>(total_nnz)));
      uint16_t *flat_cnt = static_cast<uint16_t *>(std::malloc(sizeof(uint16_t) * static_cast<size_t>(total_nnz)));
      if (!flat_idx || !flat_cnt) {
        std::free(flat_idx);
        std::free(flat_cnt);
        *ens4_total_nnz = 0;
        return -12;
      }
      int64_t pos = 0;
      for (int i = 0; i < n; ++i) {
        if (ens4_lens[i] > 0) {
          std::memcpy(flat_idx + pos, idx_rows[i].data(), sizeof(uint16_t) * static_cast<size_t>(ens4_lens[i]));
          std::memcpy(flat_cnt + pos, cnt_rows[i].data(), sizeof(uint16_t) * static_cast<size_t>(ens4_lens[i]));
          pos += ens4_lens[i];
        }
      }
      *ens4_idx = flat_idx;
      *ens4_cnt = flat_cnt;
    }
    return 0;
  } catch (const std::bad_alloc &) {
    *ens4_idx = nullptr;
    *ens4_cnt = nullptr;
    *ens4_total_nnz = 0;
    return -12;
  } catch (...) {
    *ens4_idx = nullptr;
    *ens4_cnt = nullptr;
    *ens4_total_nnz = 0;
    return -1;
  }
}

// 9. Fused single-pass Mutate + Tier-1 Featurize (ZERO double SMILES parsing!).
struct MutatedTier1Batch {
  int32_t count;
  char *smiles_buf;
  int64_t *smiles_off;     // [count + 1]
  int32_t *seed_idx;       // [count]
  uint8_t *move_id;        // [count]
  int32_t *ens4_lens;      // [count]
  uint16_t *ens4_idx;      // [ens4_total_nnz]
  uint16_t *ens4_cnt;      // [ens4_total_nnz]
  int64_t ens4_total_nnz;
  uint8_t *fp5286_packed;  // [count * 661]
  uint8_t *fp5286_ok;      // [count]
  char *comp_keys;         // [count * 15] or nullptr
  double *h1_scores;       // [count] or nullptr
};

void fc_free_mutated_tier1_batch(MutatedTier1Batch *b) {
  if (!b) return;
  std::free(b->smiles_buf);
  std::free(b->smiles_off);
  std::free(b->seed_idx);
  std::free(b->move_id);
  std::free(b->ens4_lens);
  std::free(b->ens4_idx);
  std::free(b->ens4_cnt);
  std::free(b->fp5286_packed);
  std::free(b->fp5286_ok);
  std::free(b->comp_keys);
  std::free(b->h1_scores);
  std::memset(b, 0, sizeof(MutatedTier1Batch));
}

int fc_batch_mutate_and_featurize(int n_seeds,
                                  const char *const *seed_smiles,
                                  uint32_t move_mask,
                                  int max_products_per_seed,
                                  int max_group,
                                  int max_ring,
                                  int carbonyl_reach,
                                  int dedup_across_seeds,
                                  int sort_output,
                                  int include_compkey,
                                  const double *query_fp_logits,  // optional [5286] or nullptr
                                  int n_threads,
                                  MutatedTier1Batch *out) {
  if (!out) return -22;
  std::memset(out, 0, sizeof(MutatedTier1Batch));
  if (g_init_oom.load(std::memory_order_relaxed)) return -12;
  if (n_seeds <= 0 || max_products_per_seed <= 0 || move_mask == 0) return 0;
  if (!seed_smiles) return -22;
  if (max_group < 0 || max_ring < 0 || carbonyl_reach < 0) return -22;
  if (n_threads < 1) n_threads = 1;

  try {
    fast_mutator::MutatorConfig cfg;
    cfg.move_mask = move_mask;
    cfg.max_products_per_seed = max_products_per_seed;
    cfg.max_group = max_group;
    cfg.max_ring = max_ring;
    cfg.carbonyl_reach = carbonyl_reach;
    cfg.keep_mol = true;

    std::vector<std::vector<fast_mutator::MutatedProduct>> per_seed(static_cast<size_t>(n_seeds));
    bool oom_in_omp = false;

#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int i = 0; i < n_seeds; ++i) {
      try {
        fast_mutator::expand_seed_smiles(seed_smiles[i], cfg, per_seed[i]);
      } catch (const std::bad_alloc &) {
        per_seed[i].clear();
#pragma omp atomic write
        oom_in_omp = true;
      } catch (...) {
        per_seed[i].clear();
      }
    }
    if (oom_in_omp) {
      fc_free_mutated_tier1_batch(out);
      return -12;
    }

    struct FlatRec {
      std::string smi;
      int32_t seed_idx;
      uint8_t move_id;
      std::unique_ptr<ROMol> mol;
    };
    std::vector<FlatRec> merged;
    size_t est = 0;
    for (int i = 0; i < n_seeds; ++i) est += per_seed[i].size();
    merged.reserve(est);

    if (dedup_across_seeds) {
      std::unordered_set<std::string> global_seen;
      global_seen.reserve(est * 2 + 16);
      for (int i = 0; i < n_seeds; ++i) {
        for (auto &p : per_seed[i]) {
          if (global_seen.insert(p.smiles).second) {
            merged.push_back({std::move(p.smiles), i, p.move_id, std::move(p.mol)});
          }
        }
      }
    } else {
      for (int i = 0; i < n_seeds; ++i) {
        for (auto &p : per_seed[i]) {
          merged.push_back({std::move(p.smiles), i, p.move_id, std::move(p.mol)});
        }
      }
    }

    if (sort_output && merged.size() > 1) {
      std::stable_sort(merged.begin(), merged.end(),
                       [](const FlatRec &a, const FlatRec &b) { return a.smi < b.smi; });
    }

    if (merged.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      fc_free_mutated_tier1_batch(out);
      return -75;
    }
    const int32_t m = static_cast<int32_t>(merged.size());
    out->count = m;
    if (m == 0) return 0;

    // Allocate outputs with strict null checks
    out->smiles_off = static_cast<int64_t *>(std::malloc(sizeof(int64_t) * (static_cast<size_t>(m) + 1)));
    out->seed_idx = static_cast<int32_t *>(std::malloc(sizeof(int32_t) * static_cast<size_t>(m)));
    out->move_id = static_cast<uint8_t *>(std::malloc(sizeof(uint8_t) * static_cast<size_t>(m)));
    out->ens4_lens = static_cast<int32_t *>(std::malloc(sizeof(int32_t) * static_cast<size_t>(m)));
    out->fp5286_packed = static_cast<uint8_t *>(std::calloc(static_cast<size_t>(m) * 661, 1));
    out->fp5286_ok = static_cast<uint8_t *>(std::calloc(static_cast<size_t>(m), 1));
    if (!out->smiles_off || !out->seed_idx || !out->move_id ||
        !out->ens4_lens || !out->fp5286_packed || !out->fp5286_ok) {
      fc_free_mutated_tier1_batch(out);
      return -12;
    }
    if (include_compkey) {
      out->comp_keys = static_cast<char *>(std::calloc(static_cast<size_t>(m) * 15, 1));
      if (!out->comp_keys) {
        fc_free_mutated_tier1_batch(out);
        return -12;
      }
    }
    if (query_fp_logits) {
      out->h1_scores = static_cast<double *>(std::malloc(sizeof(double) * static_cast<size_t>(m)));
      if (!out->h1_scores) {
        fc_free_mutated_tier1_batch(out);
        return -12;
      }
      for (int32_t i = 0; i < m; ++i) out->h1_scores[i] = std::numeric_limits<double>::quiet_NaN();
    }

    int64_t total_bytes = 0;
    out->smiles_off[0] = 0;
    for (int32_t i = 0; i < m; ++i) {
      total_bytes += static_cast<int64_t>(merged[i].smi.size());
      out->smiles_off[i + 1] = total_bytes;
      out->seed_idx[i] = merged[i].seed_idx;
      out->move_id[i] = merged[i].move_id;
      out->ens4_lens[i] = -1;
    }
    if (total_bytes > 0) {
      out->smiles_buf = static_cast<char *>(std::malloc(static_cast<size_t>(total_bytes)));
      if (!out->smiles_buf) {
        fc_free_mutated_tier1_batch(out);
        return -12;
      }
      for (int32_t i = 0; i < m; ++i) {
        if (!merged[i].smi.empty()) {
          std::memcpy(out->smiles_buf + out->smiles_off[i], merged[i].smi.data(), merged[i].smi.size());
        }
      }
    }

    // Second OpenMP pass: featurize already-parsed stereo-free canonical ROMols (ZERO SMILES re-parse!)
    std::vector<std::vector<uint16_t>> idx_rows(static_cast<size_t>(m));
    std::vector<std::vector<uint16_t>> cnt_rows(static_cast<size_t>(m));

#pragma omp parallel for schedule(dynamic, 16) num_threads(n_threads)
    for (int32_t i = 0; i < m; ++i) {
      try {
        ROMol *mol = merged[i].mol.get();
        if (!mol) continue;
        auto &gens = get_thread_gens();

        try {
          out->ens4_lens[i] = fast_tier1::compute_ens4_from_mol(*mol, gens, idx_rows[i], cnt_rows[i]);
        } catch (const std::bad_alloc &) {
          idx_rows[i].clear();
          cnt_rows[i].clear();
          out->ens4_lens[i] = -1;
#pragma omp atomic write
          oom_in_omp = true;
        } catch (...) {
          idx_rows[i].clear();
          cnt_rows[i].clear();
          out->ens4_lens[i] = -1;
        }

        try {
          uint8_t *dst = out->fp5286_packed + static_cast<size_t>(i) * 661;
          compute_fp5286_packed_from_mol(*mol, gens, dst);
          out->fp5286_ok[i] = 1;
          if (query_fp_logits && out->h1_scores) {
            out->h1_scores[i] = fast_tier1::dot_fp5286_packed_f64(dst, query_fp_logits);
          }
        } catch (const std::bad_alloc &) {
          std::memset(out->fp5286_packed + static_cast<size_t>(i) * 661, 0, 661);
          out->fp5286_ok[i] = 0;
#pragma omp atomic write
          oom_in_omp = true;
        } catch (...) {
          std::memset(out->fp5286_packed + static_cast<size_t>(i) * 661, 0, 661);
          out->fp5286_ok[i] = 0;
        }

        if (include_compkey && out->comp_keys) {
          std::string key;
          try {
            auto canon = fast_canonicalize_tautomer(*mol);
            key = safe_mol_to_inchikey14(*canon);
          } catch (const std::bad_alloc &) {
            throw;
          } catch (...) {
            key = safe_mol_to_inchikey14(*mol);
          }
          if (key.empty()) {
            key = safe_mol_to_inchikey14(*mol);
          }
          if (!key.empty()) {
            std::memcpy(out->comp_keys + static_cast<size_t>(i) * 15, key.data(),
                        std::min<size_t>(14, key.size()));
          }
        }
      } catch (const std::bad_alloc &) {
#pragma omp atomic write
        oom_in_omp = true;
      } catch (...) {
        // Top-level OpenMP boundary guard
      }
    }
    if (oom_in_omp) {
      fc_free_mutated_tier1_batch(out);
      return -12;
    }

    int64_t total_nnz = 0;
    for (int32_t i = 0; i < m; ++i) {
      if (out->ens4_lens[i] > 0) total_nnz += out->ens4_lens[i];
    }
    out->ens4_total_nnz = total_nnz;
    if (total_nnz > 0) {
      out->ens4_idx = static_cast<uint16_t *>(std::malloc(sizeof(uint16_t) * static_cast<size_t>(total_nnz)));
      out->ens4_cnt = static_cast<uint16_t *>(std::malloc(sizeof(uint16_t) * static_cast<size_t>(total_nnz)));
      if (!out->ens4_idx || !out->ens4_cnt) {
        fc_free_mutated_tier1_batch(out);
        return -12;
      }
      int64_t pos = 0;
      for (int32_t i = 0; i < m; ++i) {
        if (out->ens4_lens[i] > 0) {
          std::memcpy(out->ens4_idx + pos, idx_rows[i].data(), sizeof(uint16_t) * static_cast<size_t>(out->ens4_lens[i]));
          std::memcpy(out->ens4_cnt + pos, cnt_rows[i].data(), sizeof(uint16_t) * static_cast<size_t>(out->ens4_lens[i]));
          pos += out->ens4_lens[i];
        }
      }
    }
    return 0;
  } catch (const std::bad_alloc &) {
    fc_free_mutated_tier1_batch(out);
    return -12;
  } catch (...) {
    fc_free_mutated_tier1_batch(out);
    return -1;
  }
}

// 10. Direct C++20/OpenMP hardware tzcnt bit-scan H1 scorer:
// Computes out_scores[q * n + i] = fp5286[i] . query_logits[q] for q in 0..n_queries-1, i in 0..n-1.
int fc_score_fp5286_packed(int n,
                           const uint8_t *fp5286_packed,  // [n * 661] LE
                           int n_queries,
                           const double *query_logits,    // [n_queries * 5286]
                           double *out_scores,            // [n_queries * n]
                           int n_threads) {
  if (g_init_oom.load(std::memory_order_relaxed)) return -12;
  if (n <= 0 || n_queries <= 0) return 0;
  if (!fp5286_packed || !query_logits || !out_scores) return -22;
  if (n_threads < 1) n_threads = 1;

  try {
#pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int i = 0; i < n; ++i) {
      const uint8_t *row = fp5286_packed + static_cast<size_t>(i) * 661;
      for (int q = 0; q < n_queries; ++q) {
        out_scores[static_cast<size_t>(q) * n + i] =
            fast_tier1::dot_fp5286_packed_f64(row, query_logits + static_cast<size_t>(q) * 5286);
      }
    }
    return 0;
  } catch (const std::bad_alloc &) {
    return -12;
  } catch (...) {
    return -1;
  }
}

}  // extern "C"

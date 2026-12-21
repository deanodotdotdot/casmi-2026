// Fused C++20 + OpenMP Tier-1 featurization, mutation+featurization, and bit-scan H1 scoring helpers.
// Included by `fast_chem_native.cpp` after `ThreadGenerators`, `compute_fp5286_packed_from_mol`,
// `fast_canonicalize_tautomer`, and `safe_mol_to_inchikey14` are defined.
#pragma once

#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include <omp.h>

#include "fast_mutator.hpp"

namespace fast_tier1 {

using namespace RDKit;

// Fast hardware tzcnt (ctzll) dot product of a 661-byte little-endian packed 5286-bit vector
// against a float64[5286] weight vector.
inline double dot_fp5286_packed_f64(const uint8_t *packed661, const double *w5286) {
  double acc = 0.0;
  // 82 full 64-bit words = 656 bytes = 5248 bits
  const int n_words = 82;
  for (int wi = 0; wi < n_words; ++wi) {
    uint64_t word = 0;
    std::memcpy(&word, packed661 + wi * 8, sizeof(uint64_t));
    int base = wi * 64;
    while (word != 0) {
      int tz = std::countr_zero(word);
      acc += w5286[base + tz];
      word &= (word - 1);
    }
  }
  // Remaining 5 bytes: bytes 656..660 cover bits 5248..5285 (38 bits)
  uint64_t tail = 0;
  std::memcpy(&tail, packed661 + 656, 5);
  // Mask to 38 bits (5286 - 5248 = 38)
  tail &= ((uint64_t(1) << 38) - 1u);
  while (tail != 0) {
    int tz = std::countr_zero(tail);
    acc += w5286[5248 + tz];
    tail &= (tail - 1);
  }
  return acc;
}

// Compute ens4 sparse count FP from an already-parsed ROMol into (ir, cr).
template <typename GensT>
inline int32_t compute_ens4_from_mol(const ROMol &mol,
                                     GensT &gens,
                                     std::vector<uint16_t> &ir,
                                     std::vector<uint16_t> &cr) {
  ir.clear();
  cr.clear();
  std::unique_ptr<SparseIntVect<std::uint32_t>> fp(
      gens.morgan_r2_4096_cnt->getCountFingerprint(mol));
  const auto &nz = fp->getNonzeroElements();
  ir.reserve(nz.size());
  cr.reserve(nz.size());
  for (const auto &kv : nz) {
    ir.push_back(static_cast<uint16_t>(kv.first));
    cr.push_back(static_cast<uint16_t>(std::min<int64_t>(kv.second, 65535)));
  }
  return static_cast<int32_t>(ir.size());
}

}  // namespace fast_tier1

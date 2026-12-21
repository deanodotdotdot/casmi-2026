#pragma once
// Thread-local, element/ring/bond-prefiltered + 74 direct O(V+E) keys exact replica of RDKit 2026.03.3 MACCS.cpp.
// 100% bit-exact with RDKit::MACCSFingerprints::getFingerprintAsBitVect(mol) with ZERO global locks.
#include <algorithm>
#include <DataStructs/ExplicitBitVect.h>
#include <GraphMol/GraphMol.h>
#include <GraphMol/MolOps.h>
#include <GraphMol/SmilesParse/SmilesParse.h>
#include <GraphMol/Substruct/SubstructMatch.h>
#include <memory>
#include <vector>

namespace fast_maccs {

struct Patterns {
  std::unique_ptr<RDKit::ROMol> bit_8 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!#6!#1]1~*~*~*~1"));
  std::unique_ptr<RDKit::ROMol> bit_11 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*1~*~*~*~1"));
  std::unique_ptr<RDKit::ROMol> bit_13 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#8]~[#7](~[#6])~[#6]"));
  std::unique_ptr<RDKit::ROMol> bit_14 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#16]-[#16]"));
  std::unique_ptr<RDKit::ROMol> bit_15 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#8]~[#6](~[#8])~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_16 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!#6!#1]1~*~*~1"));
  std::unique_ptr<RDKit::ROMol> bit_17 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#6]#[#6]"));
  std::unique_ptr<RDKit::ROMol> bit_19 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*1~*~*~*~*~*~*~1"));
  std::unique_ptr<RDKit::ROMol> bit_20 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#14]"));
  std::unique_ptr<RDKit::ROMol> bit_21 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#6]=[#6](~[!#6!#1])~[!#6!#1]"));
  std::unique_ptr<RDKit::ROMol> bit_22 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*1~*~*~1"));
  std::unique_ptr<RDKit::ROMol> bit_23 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#7]~[#6](~[#8])~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_24 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]-[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_25 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#7]~[#6](~[#7])~[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_26 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#6]=@[#6](@*)@*"));
  std::unique_ptr<RDKit::ROMol> bit_28 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[!#6!#1]~[CH2]~[!#6!#1]"));
  std::unique_ptr<RDKit::ROMol> bit_30 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#6]~[!#6!#1](~[#6])(~[#6])~*"));
  std::unique_ptr<RDKit::ROMol> bit_31 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!#6!#1]~[F,Cl,Br,I]"));
  std::unique_ptr<RDKit::ROMol> bit_32 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#6]~[#16]~[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_33 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]~[#16]"));
  std::unique_ptr<RDKit::ROMol> bit_34 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[CH2]=*"));
  std::unique_ptr<RDKit::ROMol> bit_36 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#16R]"));
  std::unique_ptr<RDKit::ROMol> bit_37 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#7]~[#6](~[#8])~[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_38 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#7]~[#6](~[#6])~[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_39 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#8]~[#16](~[#8])~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_40 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#16]-[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_41 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#6]#[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_43 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[!#6!#1!H0]~*~[!#6!#1!H0]"));
  std::unique_ptr<RDKit::ROMol> bit_44 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol(
          "[!#1;!#6;!#7;!#8;!#9;!#14;!#15;!#16;!#17;!#35;!#53]"));
  std::unique_ptr<RDKit::ROMol> bit_45 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#6]=[#6]~[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_47 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#16]~*~[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_48 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#8]~[!#6!#1](~[#8])~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_49 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!+0]"));
  std::unique_ptr<RDKit::ROMol> bit_50 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#6]=[#6](~[#6])~[#6]"));
  std::unique_ptr<RDKit::ROMol> bit_51 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#6]~[#16]~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_52 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]~[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_53 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[!#6!#1!H0]~*~*~*~[!#6!#1!H0]"));
  std::unique_ptr<RDKit::ROMol> bit_54 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[!#6!#1!H0]~*~*~[!#6!#1!H0]"));
  std::unique_ptr<RDKit::ROMol> bit_55 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#8]~[#16]~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_56 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#8]~[#7](~[#8])~[#6]"));
  std::unique_ptr<RDKit::ROMol> bit_57 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#8R]"));
  std::unique_ptr<RDKit::ROMol> bit_58 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[!#6!#1]~[#16]~[!#6!#1]"));
  std::unique_ptr<RDKit::ROMol> bit_59 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#16]!:*:*"));
  std::unique_ptr<RDKit::ROMol> bit_60 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#16]=[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_61 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*~[#16](~*)~*"));
  std::unique_ptr<RDKit::ROMol> bit_62 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*@*!@*@*"));
  std::unique_ptr<RDKit::ROMol> bit_63 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]=[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_64 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*@*!@[#16]"));
  std::unique_ptr<RDKit::ROMol> bit_65 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("c:n"));
  std::unique_ptr<RDKit::ROMol> bit_66 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#6]~[#6](~[#6])(~[#6])~*"));
  std::unique_ptr<RDKit::ROMol> bit_67 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!#6!#1]~[#16]"));
  std::unique_ptr<RDKit::ROMol> bit_68 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[!#6!#1!H0]~[!#6!#1!H0]"));
  std::unique_ptr<RDKit::ROMol> bit_69 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!#6!#1]~[!#6!#1!H0]"));
  std::unique_ptr<RDKit::ROMol> bit_70 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[!#6!#1]~[#7]~[!#6!#1]"));
  std::unique_ptr<RDKit::ROMol> bit_71 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_72 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#8]~*~*~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_73 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#16]=*"));
  std::unique_ptr<RDKit::ROMol> bit_74 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[CH3]~*~[CH3]"));
  std::unique_ptr<RDKit::ROMol> bit_75 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*!@[#7]@*"));
  std::unique_ptr<RDKit::ROMol> bit_76 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#6]=[#6](~*)~*"));
  std::unique_ptr<RDKit::ROMol> bit_77 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]~*~[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_78 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#6]=[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_79 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]~*~*~[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_80 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]~*~*~*~[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_81 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#16]~*(~*)~*"));
  std::unique_ptr<RDKit::ROMol> bit_82 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*~[CH2]~[!#6!#1!H0]"));
  std::unique_ptr<RDKit::ROMol> bit_83 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!#6!#1]1~*~*~*~*~1"));
  std::unique_ptr<RDKit::ROMol> bit_84 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[NH2]"));
  std::unique_ptr<RDKit::ROMol> bit_85 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#6]~[#7](~[#6])~[#6]"));
  std::unique_ptr<RDKit::ROMol> bit_86 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[C;H2,H3][!#6!#1][C;H2,H3]"));
  std::unique_ptr<RDKit::ROMol> bit_87 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[F,Cl,Br,I]!@*@*"));
  std::unique_ptr<RDKit::ROMol> bit_89 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#8]~*~*~*~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_90 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[$([!#6!#1!H0]~*~*~[CH2]~*),$([!#6!#1!H0R]1@[R]@[R]@["
                         "CH2R]1),$([!#6!#1!H0]~[R]1@[R]@[CH2R]1)]"));
  std::unique_ptr<RDKit::ROMol> bit_91 = std::unique_ptr<
      RDKit::ROMol>(RDKit::SmartsToMol(
      "[$([!#6!#1!H0]~*~*~*~[CH2]~*),$([!#6!#1!H0R]1@[R]@[R]@[R]@[CH2R]1),$([!#"
      "6!#1!H0]~[R]1@[R]@[R]@[CH2R]1),$([!#6!#1!H0]~*~[R]1@[R]@[CH2R]1)]"));
  std::unique_ptr<RDKit::ROMol> bit_92 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#8]~[#6](~[#7])~[#6]"));
  std::unique_ptr<RDKit::ROMol> bit_93 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!#6!#1]~[CH3]"));
  std::unique_ptr<RDKit::ROMol> bit_94 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!#6!#1]~[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_95 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]~*~*~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_96 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*1~*~*~*~*~1"));
  std::unique_ptr<RDKit::ROMol> bit_97 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]~*~*~*~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_98 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[!#6!#1]1~*~*~*~*~*~1"));
  std::unique_ptr<RDKit::ROMol> bit_99 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#6]=[#6]"));
  std::unique_ptr<RDKit::ROMol> bit_100 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*~[CH2]~[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_101 = std::unique_ptr<
      RDKit::ROMol>(RDKit::SmartsToMol(
      "[$([R]1@[R]@[R]@[R]@[R]@[R]@[R]@[R]@1),$([R]1@[R]@[R]@[R]@[R]@[R]@[R]@["
      "R]@[R]@1),$([R]1@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@1),$([R]1@[R]@[R]@["
      "R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@1),$([R]1@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]"
      "@[R]@[R]@[R]@1),$([R]1@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@"
      "1),$([R]1@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@[R]@1)]"));
  std::unique_ptr<RDKit::ROMol> bit_102 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!#6!#1]~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_104 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[!#6!#1!H0]~*~[CH2]~*"));
  std::unique_ptr<RDKit::ROMol> bit_105 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*@*(@*)@*"));
  std::unique_ptr<RDKit::ROMol> bit_106 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[!#6!#1]~*(~[!#6!#1])~[!#6!#1]"));
  std::unique_ptr<RDKit::ROMol> bit_107 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[F,Cl,Br,I]~*(~*)~*"));
  std::unique_ptr<RDKit::ROMol> bit_108 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[CH3]~*~*~*~[CH2]~*"));
  std::unique_ptr<RDKit::ROMol> bit_109 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*~[CH2]~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_110 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]~[#6]~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_111 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]~*~[CH2]~*"));
  std::unique_ptr<RDKit::ROMol> bit_112 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*~*(~*)(~*)~*"));
  std::unique_ptr<RDKit::ROMol> bit_113 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#8]!:*:*"));
  std::unique_ptr<RDKit::ROMol> bit_114 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[CH3]~[CH2]~*"));
  std::unique_ptr<RDKit::ROMol> bit_115 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[CH3]~*~[CH2]~*"));
  std::unique_ptr<RDKit::ROMol> bit_116 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[$([CH3]~*~*~[CH2]~*),$([CH3]~*1~*~[CH2]1)]"));
  std::unique_ptr<RDKit::ROMol> bit_117 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]~*~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_118 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[$(*~[CH2]~[CH2]~*),$(*1~[CH2]~[CH2]1)]"));
  std::unique_ptr<RDKit::ROMol> bit_119 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]=*"));
  std::unique_ptr<RDKit::ROMol> bit_120 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!#6R]"));
  std::unique_ptr<RDKit::ROMol> bit_121 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7R]"));
  std::unique_ptr<RDKit::ROMol> bit_122 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*~[#7](~*)~*"));
  std::unique_ptr<RDKit::ROMol> bit_123 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#8]~[#6]~[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_124 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!#6!#1]~[!#6!#1]"));
  std::unique_ptr<RDKit::ROMol> bit_126 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*!@[#8]!@*"));
  std::unique_ptr<RDKit::ROMol> bit_127 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*@*!@[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_128 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol(
          "[$(*~[CH2]~*~*~*~[CH2]~*),$([R]1@[CH2R]@[R]@[R]@[R]@[CH2R]1),$(*~["
          "CH2]~[R]1@[R]@[R]@[CH2R]1),$(*~[CH2]~*~[R]1@[R]@[CH2R]1)]"));
  std::unique_ptr<RDKit::ROMol> bit_129 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[$(*~[CH2]~*~*~[CH2]~*),$([R]1@[CH2]@[R]@[R]@[CH2R]1)"
                         ",$(*~[CH2]~[R]1@[R]@[CH2R]1)]"));
  std::unique_ptr<RDKit::ROMol> bit_131 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!#6!#1!H0]"));
  std::unique_ptr<RDKit::ROMol> bit_132 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#8]~*~[CH2]~*"));
  std::unique_ptr<RDKit::ROMol> bit_133 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*@*!@[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_135 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]!:*:*"));
  std::unique_ptr<RDKit::ROMol> bit_136 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#8]=*"));
  std::unique_ptr<RDKit::ROMol> bit_137 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!C!cR]"));
  std::unique_ptr<RDKit::ROMol> bit_138 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[!#6!#1]~[CH2]~*"));
  std::unique_ptr<RDKit::ROMol> bit_139 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[O!H0]"));
  std::unique_ptr<RDKit::ROMol> bit_140 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_141 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[CH3]"));
  std::unique_ptr<RDKit::ROMol> bit_142 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_144 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*!:*:*!:*"));
  std::unique_ptr<RDKit::ROMol> bit_145 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*1~*~*~*~*~*~1"));
  std::unique_ptr<RDKit::ROMol> bit_147 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[$(*~[CH2]~[CH2]~*),$([R]1@[CH2R]@[CH2R]1)]"));
  std::unique_ptr<RDKit::ROMol> bit_148 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*~[!#6!#1](~*)~*"));
  std::unique_ptr<RDKit::ROMol> bit_149 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[C;H3,H4]"));
  std::unique_ptr<RDKit::ROMol> bit_150 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*!@*@*!@*"));
  std::unique_ptr<RDKit::ROMol> bit_151 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7!H0]"));
  std::unique_ptr<RDKit::ROMol> bit_152 = std::unique_ptr<RDKit::ROMol>(
      RDKit::SmartsToMol("[#8]~[#6](~[#6])~[#6]"));
  std::unique_ptr<RDKit::ROMol> bit_154 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#6]=[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_155 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("*!@[CH2]!@*"));
  std::unique_ptr<RDKit::ROMol> bit_156 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#7]~*(~*)~*"));
  std::unique_ptr<RDKit::ROMol> bit_157 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#6]-[#8]"));
  std::unique_ptr<RDKit::ROMol> bit_158 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[#6]-[#7]"));
  std::unique_ptr<RDKit::ROMol> bit_162 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("a"));
  std::unique_ptr<RDKit::ROMol> bit_165 =
      std::unique_ptr<RDKit::ROMol>(RDKit::SmartsToMol("[R]"));
};

inline void generate_maccs_fp(const RDKit::ROMol &mol, ExplicitBitVect &fp) {
  
  thread_local Patterns pats;

  int cnt_O = 0, cnt_N = 0, cnt_CH3_34 = 0, cnt_CH3_exact = 0, cnt_hetH = 0;
  int cnt_nonC_ring = 0, cnt_het_het = 0, cnt_O_dbl = 0;
  bool has_C = false, has_N = false, has_O = false, has_S = false, has_P = false, has_Si = false;
  bool has_Hal = false, has_het = false, has_hetH = false, has_charge = false;
  bool has_CH3_exact = false, has_CH2 = false, has_ring = false;
  bool has_double = false, has_triple = false, has_arom = false;
  bool has_arom_atom = false, has_N_H = false, has_O_H = false, has_NH2 = false;
  bool has_O_ring = false, has_S_ring = false, has_N_ring = false;
  bool has_C_triple_C = false, has_C_triple_N = false, has_S_single_S = false;
  bool has_N_single_O = false, has_S_single_O = false, has_S_double_O = false;
  bool has_N_double_O = false, has_N_any_N = false, has_N_any_S = false;
  bool has_C_double_O = false, has_C_single_O = false, has_C_single_N = false;
  bool has_c_arom_n = false, has_hetH_hetH = false, has_het_hetH = false;
  bool has_N_any_O = false, has_C_dbl_N = false, has_het_CH3 = false;
  bool has_het_N = false, has_C_dbl_C = false, has_het_O = false;
  bool has_N_dbl = false, has_CH2_dbl = false;

  // Star-center flags (computed in 1-hop neighbor pass)
  bool b13 = false, b15 = false, b23 = false, b25 = false, b28 = false;
  bool b30 = false, b37 = false, b38 = false, b48 = false, b56 = false;
  bool b66 = false, b70 = false, b74 = false, b75 = false, b82 = false;
  bool b85 = false, b92 = false, b100 = false, b105 = false, b106 = false;
  bool b109 = false, b110 = false, b112 = false, b114 = false, b117 = false;
  bool b122 = false, b123 = false, b126 = false, b148 = false, b152 = false;
  bool b155 = false, b156 = false;

  const unsigned int _na = mol.getNumAtoms();
  const unsigned int _nb = mol.getNumBonds();
  if (!mol.getRingInfo()->isInitialized()) {
    RDKit::MolOps::fastFindRings(mol);
  }
  const RDKit::RingInfo *_ri = mol.getRingInfo();
  has_ring = (_ri->numRings() > 0);

  // Per-atom cached flags for fast O(1) neighbor lookups
  std::vector<uint8_t> _z(_na), _is_ch3(_na, 0), _is_ch2(_na, 0), _is_het(_na, 0), _is_hetH(_na, 0);
  for (unsigned int _i = 0; _i < _na; ++_i) {
    const RDKit::Atom *_a = mol.getAtomWithIdx(_i);
    int z = _a->getAtomicNum();
    bool arom = _a->getIsAromatic();
    bool inr = _ri->numAtomRings(_i) > 0;
    unsigned int nh = _a->getTotalNumHs(true);
    _z[_i] = static_cast<uint8_t>(z < 255 ? z : 255);
    if (arom) has_arom_atom = true;
    if (z != 6 && inr) cnt_nonC_ring++;
    if (z == 6) {
      has_C = true;
      if (!arom) {
        if (nh == 3) { has_CH3_exact = true; cnt_CH3_exact++; cnt_CH3_34++; _is_ch3[_i] = 1; }
        else if (nh == 4) { cnt_CH3_34++; }
        else if (nh == 2) { has_CH2 = true; _is_ch2[_i] = 1; }
      }
    } else if (z != 1) {
      has_het = true;
      _is_het[_i] = 1;
      if (nh > 0) { has_hetH = true; cnt_hetH++; _is_hetH[_i] = 1; }
      if (z == 7) {
        has_N = true; cnt_N++;
        if (inr) has_N_ring = true;
        if (nh > 0) has_N_H = true;
        if (!arom && nh == 2) has_NH2 = true;
      } else if (z == 8) {
        has_O = true; cnt_O++;
        if (inr) has_O_ring = true;
        if (!arom && nh > 0) has_O_H = true;
      } else if (z == 16) { has_S = true; if (inr) has_S_ring = true; }
      else if (z == 15) has_P = true;
      else if (z == 14) has_Si = true;
      else if (z == 9 || z == 17 || z == 35 || z == 53) has_Hal = true;
    }
    if (_a->getFormalCharge() != 0) has_charge = true;
  }

  for (unsigned int _b = 0; _b < _nb; ++_b) {
    const RDKit::Bond *_bnd = mol.getBondWithIdx(_b);
    auto _bt = _bnd->getBondType();
    unsigned int u = _bnd->getBeginAtomIdx();
    unsigned int v = _bnd->getEndAtomIdx();
    int z1 = _z[u], z2 = _z[v];
    if (_is_het[u] && _is_het[v]) cnt_het_het++;
    if (_is_hetH[u] && _is_hetH[v]) has_hetH_hetH = true;
    if ((_is_het[u] && _is_hetH[v]) || (_is_het[v] && _is_hetH[u])) has_het_hetH = true;
    if ((_is_het[u] && _is_ch3[v]) || (_is_het[v] && _is_ch3[u])) has_het_CH3 = true;
    if ((_is_het[u] && z2 == 7) || (_is_het[v] && z1 == 7)) has_het_N = true;
    if ((_is_het[u] && z2 == 8) || (_is_het[v] && z1 == 8)) has_het_O = true;

    int lo = z1 < z2 ? z1 : z2;
    int hi = z1 < z2 ? z2 : z1;
    if (lo == 7 && hi == 7) has_N_any_N = true;
    if (lo == 7 && hi == 16) has_N_any_S = true;
    if (lo == 7 && hi == 8) has_N_any_O = true;

    if (_bt == RDKit::Bond::DOUBLE) {
      has_double = true;
      if (lo == 6 && hi == 6) has_C_dbl_C = true;
      else if (lo == 6 && hi == 8) has_C_double_O = true;
      else if (lo == 6 && hi == 7) has_C_dbl_N = true;
      else if (lo == 7 && hi == 8) has_N_double_O = true;
      else if (lo == 8 && hi == 16) has_S_double_O = true;
      if (z1 == 7 || z2 == 7) has_N_dbl = true;
      if (z1 == 8 || z2 == 8) cnt_O_dbl++;
      if (_is_ch2[u] || _is_ch2[v]) has_CH2_dbl = true;
    } else if (_bt == RDKit::Bond::TRIPLE) {
      has_triple = true;
      if (lo == 6 && hi == 6) has_C_triple_C = true;
      else if (lo == 6 && hi == 7) has_C_triple_N = true;
    } else if (_bt == RDKit::Bond::AROMATIC) {
      has_arom = true;
      if (lo == 6 && hi == 7 &&
          mol.getAtomWithIdx(u)->getIsAromatic() &&
          mol.getAtomWithIdx(v)->getIsAromatic()) {
        has_c_arom_n = true;
      }
    } else if (_bt == RDKit::Bond::SINGLE) {
      if (lo == 6 && hi == 8) has_C_single_O = true;
      else if (lo == 6 && hi == 7) has_C_single_N = true;
      else if (lo == 7 && hi == 8) has_N_single_O = true;
      else if (lo == 8 && hi == 16) has_S_single_O = true;
      else if (lo == 16 && hi == 16) has_S_single_S = true;
    }
  }

  // Single 1-hop star-center pass over all atoms
  for (unsigned int _i = 0; _i < _na; ++_i) {
    const RDKit::Atom *_a = mol.getAtomWithIdx(_i);
    int z = _z[_i];
    int deg = 0, nC = 0, nN = 0, nO = 0, nHet = 0, nHetH = 0, nCH3 = 0, nRingB = 0, nNonRingB = 0;
    for (const auto &nb : mol.atomBonds(_a)) {
      deg++;
      unsigned int j = nb->getOtherAtomIdx(_i);
      int zj = _z[j];
      if (zj == 6) nC++;
      else if (zj == 7) nN++;
      else if (zj == 8) nO++;
      if (_is_het[j]) nHet++;
      if (_is_hetH[j]) nHetH++;
      if (_is_ch3[j]) nCH3++;
      if (_ri->numBondRings(nb->getIdx()) > 0) nRingB++;
      else nNonRingB++;
    }
    if (deg >= 4) b112 = true;
    if (nCH3 >= 2) b74 = true;
    if (nRingB >= 3) b105 = true;
    if (nHet >= 3) b106 = true;
    if (nN >= 1 && nO >= 1) b117 = true;
    if (deg >= 3 && nN >= 1) b156 = true;
    if (z == 6) {
      if (nO >= 3) b15 = true;
      if (nN >= 1 && nO >= 2) b23 = true;
      if (nN >= 3) b25 = true;
      if (nN >= 2 && nO >= 1) b37 = true;
      if (nN >= 2 && nC >= 1) b38 = true;
      if (deg >= 4 && nC >= 3) b66 = true;
      if (nO >= 1 && nN >= 1 && nC >= 1) b92 = true;
      if (nN >= 1 && nO >= 1) b110 = true;
      if (nO >= 2) b123 = true;
      if (nO >= 1 && nC >= 2) b152 = true;
      if (_is_ch2[_i]) {
        if (nHet >= 2) b28 = true;
        if (deg >= 2 && nHetH >= 1) b82 = true;
        if (deg >= 2 && nN >= 1) b100 = true;
        if (deg >= 2 && nO >= 1) b109 = true;
        if (deg >= 2 && nCH3 >= 1) b114 = true;
        if (nNonRingB >= 2) b155 = true;
      }
    } else if (z == 7) {
      if (nO >= 1 && nC >= 2) b13 = true;
      if (nO >= 2 && nC >= 1) b56 = true;
      if (nHet >= 2) b70 = true;
      if (nRingB >= 1 && nNonRingB >= 1) b75 = true;
      if (nC >= 3) b85 = true;
      if (deg >= 3) b122 = true;
    } else if (z == 8) {
      if (nNonRingB >= 2) b126 = true;
    }
    if (_is_het[_i]) {
      if (deg >= 4 && nC >= 3) b30 = true;
      if (nO >= 3) b48 = true;
      if (deg >= 3) b148 = true;
    }
  }

  PRECONDITION(fp.size() == 167, "bad fingerprint");
  fp.clearBits();

  if (!mol.getNumAtoms()) {
    return;
  }

  std::vector<RDKit::MatchVectType> matches;
  RDKit::RWMol::ConstAtomIterator atom;
  RDKit::MatchVectType match;
  unsigned int count;

  for (const auto atom : mol.atoms()) {
    switch (atom->getAtomicNum()) {
      case 3:
      case 11:
      case 19:
      case 37:
      case 55:
      case 87:
        fp.setBit(35);
        break;
      case 4:
      case 12:
      case 20:
      case 38:
      case 56:
      case 88:
        fp.setBit(10);
        break;
      case 5:
      case 13:
      case 31:
      case 49:
      case 81:
        fp.setBit(18);
        break;
      case 9:
        fp.setBit(42);
        fp.setBit(134);
        break;
      case 15:
        fp.setBit(29);
        break;
      case 16:
        fp.setBit(88);
        break;
      case 17:
        fp.setBit(103);
        fp.setBit(134);
        break;
      case 21:
      case 22:
      case 39:
      case 40:
      case 72:
        fp.setBit(5);
        break;
      case 23:
      case 24:
      case 25:
      case 41:
      case 42:
      case 43:
      case 73:
      case 74:
      case 75:
        fp.setBit(7);
        break;
      case 26:
      case 27:
      case 28:
      case 44:
      case 45:
      case 46:
      case 76:
      case 77:
      case 78:
        fp.setBit(9);
        break;
      case 29:
      case 30:
      case 47:
      case 48:
      case 79:
      case 80:
        fp.setBit(12);
        break;
      case 32:
      case 33:
      case 34:
      case 50:
      case 51:
      case 52:
      case 82:
      case 83:
      case 84:
        fp.setBit(3);
        break;
      case 35:
        fp.setBit(46);
        fp.setBit(134);
        break;
      case 53:
        fp.setBit(27);
        fp.setBit(134);
        break;
      case 57:
      case 58:
      case 59:
      case 60:
      case 61:
      case 62:
      case 63:
      case 64:
      case 65:
      case 66:
      case 67:
      case 68:
      case 69:
      case 70:
      case 71:
        fp.setBit(6);
        break;
      case 89:
      case 90:
      case 91:
      case 92:
      case 93:
      case 94:
      case 95:
      case 96:
      case 97:
      case 98:
      case 99:
      case 100:
      case 101:
      case 102:
      case 103:
        fp.setBit(4);
        break;
      case 104:
        fp.setBit(2);
        break;
    }
  }

  if ((has_het && has_ring) && RDKit::SubstructMatch(mol, *pats.bit_8, match, true)) {
    fp.setBit(8);
  }
  if ((has_ring) && RDKit::SubstructMatch(mol, *pats.bit_11, match, true)) {
    fp.setBit(11);
  }
  if (b13) {
    fp.setBit(13);
  }
  if (has_S_single_S) {
    fp.setBit(14);
  }
  if (b15) {
    fp.setBit(15);
  }
  if ((has_het && has_ring) && RDKit::SubstructMatch(mol, *pats.bit_16, match, true)) {
    fp.setBit(16);
  }
  if (has_C_triple_C) {
    fp.setBit(17);
  }
  if ((has_ring) && RDKit::SubstructMatch(mol, *pats.bit_19, match, true)) {
    fp.setBit(19);
  }
  if (has_Si) {
    fp.setBit(20);
  }
  if ((has_C && has_het && has_double) && RDKit::SubstructMatch(mol, *pats.bit_21, match, true)) {
    fp.setBit(21);
  }
  if ((has_ring) && RDKit::SubstructMatch(mol, *pats.bit_22, match, true)) {
    fp.setBit(22);
  }
  if (b23) {
    fp.setBit(23);
  }
  if (has_N_single_O) {
    fp.setBit(24);
  }
  if (b25) {
    fp.setBit(25);
  }
  if ((has_C && has_ring && has_double) && RDKit::SubstructMatch(mol, *pats.bit_26, match, true)) {
    fp.setBit(26);
  }
  if (b28) {
    fp.setBit(28);
  }
  if (b30) {
    fp.setBit(30);
  }
  if ((has_het && has_Hal) && RDKit::SubstructMatch(mol, *pats.bit_31, match, true)) {
    fp.setBit(31);
  }
  if ((has_C && has_S && has_N) && RDKit::SubstructMatch(mol, *pats.bit_32, match, true)) {
    fp.setBit(32);
  }
  if (has_N_any_S) {
    fp.setBit(33);
  }
  if (has_CH2_dbl) {
    fp.setBit(34);
  }
  if (has_S_ring) {
    fp.setBit(36);
  }
  if (b37) {
    fp.setBit(37);
  }
  if (b38) {
    fp.setBit(38);
  }
  if ((has_O && has_S) && RDKit::SubstructMatch(mol, *pats.bit_39, match, true)) {
    fp.setBit(39);
  }
  if (has_S_single_O) {
    fp.setBit(40);
  }
  if (has_C_triple_N) {
    fp.setBit(41);
  }
  if ((has_hetH) && RDKit::SubstructMatch(mol, *pats.bit_43, match, true)) {
    fp.setBit(43);
  }
  if (RDKit::SubstructMatch(mol, *pats.bit_44, match, true)) {
    fp.setBit(44);
  }
  if ((has_C && has_N && has_double) && RDKit::SubstructMatch(mol, *pats.bit_45, match, true)) {
    fp.setBit(45);
  }
  if ((has_S && has_N) && RDKit::SubstructMatch(mol, *pats.bit_47, match, true)) {
    fp.setBit(47);
  }
  if (b48) {
    fp.setBit(48);
  }
  if (has_charge) {
    fp.setBit(49);
  }
  if ((has_C && has_double) && RDKit::SubstructMatch(mol, *pats.bit_50, match, true)) {
    fp.setBit(50);
  }
  if ((has_C && has_S && has_O) && RDKit::SubstructMatch(mol, *pats.bit_51, match, true)) {
    fp.setBit(51);
  }
  if (has_N_any_N) {
    fp.setBit(52);
  }
  if ((has_hetH) && RDKit::SubstructMatch(mol, *pats.bit_53, match, true)) {
    fp.setBit(53);
  }
  if ((has_hetH) && RDKit::SubstructMatch(mol, *pats.bit_54, match, true)) {
    fp.setBit(54);
  }
  if ((has_O && has_S) && RDKit::SubstructMatch(mol, *pats.bit_55, match, true)) {
    fp.setBit(55);
  }
  if (b56) {
    fp.setBit(56);
  }
  if (has_O_ring) {
    fp.setBit(57);
  }
  if ((has_het && has_S) && RDKit::SubstructMatch(mol, *pats.bit_58, match, true)) {
    fp.setBit(58);
  }
  if ((has_S) && RDKit::SubstructMatch(mol, *pats.bit_59, match, true)) {
    fp.setBit(59);
  }
  if (has_S_double_O) {
    fp.setBit(60);
  }
  if ((has_S) && RDKit::SubstructMatch(mol, *pats.bit_61, match, true)) {
    fp.setBit(61);
  }
  if (RDKit::SubstructMatch(mol, *pats.bit_62, match, true)) {
    fp.setBit(62);
  }
  if (has_N_double_O) {
    fp.setBit(63);
  }
  if ((has_S) && RDKit::SubstructMatch(mol, *pats.bit_64, match, true)) {
    fp.setBit(64);
  }
  if (has_c_arom_n) {
    fp.setBit(65);
  }
  if (b66) {
    fp.setBit(66);
  }
  if ((has_het && has_S) && RDKit::SubstructMatch(mol, *pats.bit_67, match, true)) {
    fp.setBit(67);
  }
  if (has_hetH_hetH) {
    fp.setBit(68);
  }
  if (has_het_hetH) {
    fp.setBit(69);
  }
  if (b70) {
    fp.setBit(70);
  }
  if (has_N_any_O) {
    fp.setBit(71);
  }
  if ((has_O) && RDKit::SubstructMatch(mol, *pats.bit_72, match, true)) {
    fp.setBit(72);
  }
  if ((has_S && has_double) && RDKit::SubstructMatch(mol, *pats.bit_73, match, true)) {
    fp.setBit(73);
  }
  if (b74) {
    fp.setBit(74);
  }
  if (b75) {
    fp.setBit(75);
  }
  if ((has_C && has_double) && RDKit::SubstructMatch(mol, *pats.bit_76, match, true)) {
    fp.setBit(76);
  }
  if ((has_N) && RDKit::SubstructMatch(mol, *pats.bit_77, match, true)) {
    fp.setBit(77);
  }
  if (has_C_dbl_N) {
    fp.setBit(78);
  }
  if ((has_N) && RDKit::SubstructMatch(mol, *pats.bit_79, match, true)) {
    fp.setBit(79);
  }
  if ((has_N) && RDKit::SubstructMatch(mol, *pats.bit_80, match, true)) {
    fp.setBit(80);
  }
  if ((has_S) && RDKit::SubstructMatch(mol, *pats.bit_81, match, true)) {
    fp.setBit(81);
  }
  if (b82) {
    fp.setBit(82);
  }
  if ((has_het && has_ring) && RDKit::SubstructMatch(mol, *pats.bit_83, match, true)) {
    fp.setBit(83);
  }
  if (has_NH2) {
    fp.setBit(84);
  }
  if (b85) {
    fp.setBit(85);
  }
  if ((has_het) && RDKit::SubstructMatch(mol, *pats.bit_86, match, true)) {
    fp.setBit(86);
  }
  if ((has_Hal) && RDKit::SubstructMatch(mol, *pats.bit_87, match, true)) {
    fp.setBit(87);
  }
  if ((has_O) && RDKit::SubstructMatch(mol, *pats.bit_89, match, true)) {
    fp.setBit(89);
  }
  if ((has_CH2) && RDKit::SubstructMatch(mol, *pats.bit_90, match, true)) {
    fp.setBit(90);
  }
  if (RDKit::SubstructMatch(mol, *pats.bit_91, match, true)) {
    fp.setBit(91);
  }
  if (b92) {
    fp.setBit(92);
  }
  if (has_het_CH3) {
    fp.setBit(93);
  }
  if (has_het_N) {
    fp.setBit(94);
  }
  if ((has_N && has_O) && RDKit::SubstructMatch(mol, *pats.bit_95, match, true)) {
    fp.setBit(95);
  }
  if ((has_ring) && RDKit::SubstructMatch(mol, *pats.bit_96, match, true)) {
    fp.setBit(96);
  }
  if ((has_N && has_O) && RDKit::SubstructMatch(mol, *pats.bit_97, match, true)) {
    fp.setBit(97);
  }
  if ((has_het && has_ring) && RDKit::SubstructMatch(mol, *pats.bit_98, match, true)) {
    fp.setBit(98);
  }
  if (has_C_dbl_C) {
    fp.setBit(99);
  }
  if (b100) {
    fp.setBit(100);
  }
  if (RDKit::SubstructMatch(mol, *pats.bit_101, match, true)) {
    fp.setBit(101);
  }
  if (has_het_O) {
    fp.setBit(102);
  }
  if ((has_hetH && has_CH2) && RDKit::SubstructMatch(mol, *pats.bit_104, match, true)) {
    fp.setBit(104);
  }
  if (b105) {
    fp.setBit(105);
  }
  if (b106) {
    fp.setBit(106);
  }
  if ((has_Hal) && RDKit::SubstructMatch(mol, *pats.bit_107, match, true)) {
    fp.setBit(107);
  }
  if ((has_CH3_exact && has_CH2) && RDKit::SubstructMatch(mol, *pats.bit_108, match, true)) {
    fp.setBit(108);
  }
  if (b109) {
    fp.setBit(109);
  }
  if (b110) {
    fp.setBit(110);
  }
  if ((has_N && has_CH2) && RDKit::SubstructMatch(mol, *pats.bit_111, match, true)) {
    fp.setBit(111);
  }
  if (b112) {
    fp.setBit(112);
  }
  if ((has_O) && RDKit::SubstructMatch(mol, *pats.bit_113, match, true)) {
    fp.setBit(113);
  }
  if (b114) {
    fp.setBit(114);
  }
  if ((has_CH3_exact && has_CH2) && RDKit::SubstructMatch(mol, *pats.bit_115, match, true)) {
    fp.setBit(115);
  }
  if ((has_CH2) && RDKit::SubstructMatch(mol, *pats.bit_116, match, true)) {
    fp.setBit(116);
  }
  if (b117) {
    fp.setBit(117);
  }
  if ((has_CH2) && RDKit::SubstructMatch(mol, *pats.bit_118, matches, true, true) > 1) {
    fp.setBit(118);
  }
  if (has_N_dbl) {
    fp.setBit(119);
  }
  if (cnt_nonC_ring > 1) {
    fp.setBit(120);
  }
  if (has_N_ring) {
    fp.setBit(121);
  }
  if (b122) {
    fp.setBit(122);
  }
  if (b123) {
    fp.setBit(123);
  }
  count = cnt_het_het;
  if (count > 0) {
    fp.setBit(124);
  }
  if (count > 1) {
    fp.setBit(130);
  }
  if (b126) {
    fp.setBit(126);
  }
  count = (has_O) ? RDKit::SubstructMatch(mol, *pats.bit_127, matches, true, true) : 0;
  if (count > 1) {
    fp.setBit(127);
  }
  if (count > 0) {
    fp.setBit(143);
  }
  if ((has_CH2) && RDKit::SubstructMatch(mol, *pats.bit_128, match, true)) {
    fp.setBit(128);
  }
  if ((has_CH2) && RDKit::SubstructMatch(mol, *pats.bit_129, match, true)) {
    fp.setBit(129);
  }
  if (cnt_hetH > 1) {
    fp.setBit(131);
  }
  if ((has_O && has_CH2) && RDKit::SubstructMatch(mol, *pats.bit_132, match, true)) {
    fp.setBit(132);
  }
  if ((has_N) && RDKit::SubstructMatch(mol, *pats.bit_133, match, true)) {
    fp.setBit(133);
  }
  if ((has_N) && RDKit::SubstructMatch(mol, *pats.bit_135, match, true)) {
    fp.setBit(135);
  }
  if (cnt_O_dbl > 1) {
    fp.setBit(136);
  }
  if ((cnt_nonC_ring > 0)) {
    fp.setBit(137);
  }
  count = (has_het && has_CH2) ? RDKit::SubstructMatch(mol, *pats.bit_138, matches, true, true) : 0;
  if (count > 1) {
    fp.setBit(138);
  }
  if (count > 0) {
    fp.setBit(153);
  }
  if (has_O_H) {
    fp.setBit(139);
  }
  count = cnt_O;
  if (count > 3) {
    fp.setBit(140);
  }
  if (count > 2) {
    fp.setBit(146);
  }
  if (count > 1) {
    fp.setBit(159);
  }
  if (count > 0) {
    fp.setBit(164);
  }
  if (cnt_CH3_exact > 2) {
    fp.setBit(141);
  }
  count = cnt_N;
  if (count > 1) {
    fp.setBit(142);
  }
  if (count > 0) {
    fp.setBit(161);
  }
  if (RDKit::SubstructMatch(mol, *pats.bit_144, match, true)) {
    fp.setBit(144);
  }
  count = (has_ring) ? RDKit::SubstructMatch(mol, *pats.bit_145, matches, true, true) : 0;
  if (count > 1) {
    fp.setBit(145);
  }
  if (count > 0) {
    fp.setBit(163);
  }
  if ((has_CH2) && RDKit::SubstructMatch(mol, *pats.bit_147, match, true)) {
    fp.setBit(147);
  }
  if (b148) {
    fp.setBit(148);
  }
  count = cnt_CH3_34;
  if (count > 1) {
    fp.setBit(149);
  }
  if (count > 0) {
    fp.setBit(160);
  }
  if (RDKit::SubstructMatch(mol, *pats.bit_150, match, true)) {
    fp.setBit(150);
  }
  if (has_N_H) {
    fp.setBit(151);
  }
  if (b152) {
    fp.setBit(152);
  }
  if (has_C_double_O) {
    fp.setBit(154);
  }
  if (b155) {
    fp.setBit(155);
  }
  if (b156) {
    fp.setBit(156);
  }
  if (has_C_single_O) {
    fp.setBit(157);
  }
  if (has_C_single_N) {
    fp.setBit(158);
  }
  if (has_arom_atom) {
    fp.setBit(162);
  }
  if (has_ring) {
    fp.setBit(165);
  }

  /* BIT 125 */
  RDKit::RingInfo *info = mol.getRingInfo();
  unsigned int ringcount = info->numRings();
  unsigned int nArom = 0;
  for (unsigned int i = 0; i < ringcount; i++) {
    bool isArom = true;
    const std::vector<int> *ring = &info->bondRings()[i];
    std::vector<int>::const_iterator iter;
    for (iter = ring->begin(); iter != ring->end(); ++iter) {
      if (!mol.getBondWithIdx(*iter)->getIsAromatic()) {
        isArom = false;
        break;
      }
    }
    if (isArom) {
      if (nArom) {
        fp.setBit(125);
        break;
      } else {
        nArom++;
      }
    }
  }

  /* BIT 166 */
  std::vector<int> mapping;
  if (RDKit::MolOps::getMolFrags(mol, mapping) > 1) {
    fp.setBit(166);
  }
}

}  // namespace fast_maccs

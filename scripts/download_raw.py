"""Download the raw spectral libraries catalogued in other_data.md into data/<name>/, one directory per source.

Each directory gets the files exactly as served plus a SOURCE.md (source URL, date, licence, sizes, sha256,
and the provider's md5 when one was published and verified). Nothing downloaded is executed, imported or
unpickled here; this script only fetches and checksums. Downloads resume and are skipped when complete.
Files are fetched with aria2c when it is installed (`brew install aria2`: several connections per file, which
is what makes Zenodo usable), else with curl.

Run: .venv/bin/python scripts/download_raw.py [--only name,name] [--skip name,name] [--list]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
ZEN = "https://zenodo.org/api/records/{rec}/files/{name}/content"
GNPS_EXT = "https://external.gnps2.org/gnpslibrary/{name}.mgf"
GNPS_API = "https://library.gnps2.org/api/libraries/{name}/mgf"
MONA_LIST = "https://mona.fiehnlab.ucdavis.edu/rest/downloads/predefined"
MONA_GET = "https://mona.fiehnlab.ucdavis.edu/rest/downloads/retrieve/{id}"


def zf(rec: int, name: str, md5: str | None = None) -> dict:
    """A Zenodo file entry."""
    return {"url": ZEN.format(rec=rec, name=urllib.parse.quote(name)), "filename": name, "md5": md5}


# Smallest first; TIMS-Bench (9.1 GB) last. `files` are fetched as listed; `gnps`, `mona` and `github_dir`
# entries are resolved at run time.
SOURCES: list[dict] = [
    {"name": "casmi2022", "title": "CASMI 2022 challenge spectra and answer key (MassFormer's processed copy)",
     "page": "https://zenodo.org/records/8399738", "licence": "CC BY 4.0 (Zenodo record); CASMI site: no licence stated",
     "notes": "casmi_2022.tgz only: per-run MSP plus all_meta_results.csv. The record's NIST-derived files are not taken.",
     "files": [zf(8399738, "casmi_2022.tgz", "a49055f71d4a6983c20f665c41c59eb6")]},
    {"name": "casmi2017", "title": "CASMI 2017 corrected challenge spectra, metadata and solutions",
     "page": "http://www.casmi-contest.org/2017/", "licence": "not stated (public organiser challenge release)",
     "notes": "243 challenges. Corrected 1-45 MS and MS/MS MGF archives dated 20170908, and 46-243 MS/MS MGF dated 20170522. "
              "The July 2017 intensity correction concerns TSV only; MGF intensities were correct. Challenge 15 was corrected "
              "but excluded from the original contest evaluation. Source HTML is retained for acquisition and correction provenance. "
              "HTTP is the organiser's working endpoint; HTTPS fails hostname verification. No provider checksum is published. "
              "Recovered for a separate identity/overlap audit; not admitted to training or the reference library.",
     "files": [{"url": "http://www.casmi-contest.org/2017/CASMI-solutions.csv", "filename": "CASMI-solutions.csv"},
               {"url": "http://www.casmi-contest.org/2017/challenges/Chal1to45Summary.csv", "filename": "Chal1to45Summary.csv"},
               *[{"url": f"http://www.casmi-contest.org/2017/challenges/{name}", "filename": name} for name in
                 ("challenges-001-045-ms-mgf-20170908.zip", "challenges-001-045-msms-mgf-20170908.zip",
                  "challenges-046-243-msms-mgf-20170522.zip")],
               {"url": "http://www.casmi-contest.org/2017/challenges_1-45.shtml", "filename": "challenges_1-45.html"},
               {"url": "http://www.casmi-contest.org/2017/challenges_46-243.shtml", "filename": "challenges_46-243.html"}]},
    {"name": "massbank_2026.03", "title": "MassBank release 2026.03", "page": "https://github.com/MassBank/MassBank-data/releases/tag/2026.03",
     "licence": "CC BY-SA 4.0 (most records; per-record licence field in the JSON)",
     "notes": "NIST-format MSP and the full JSON export (all metadata, SMILES, InChI).",
     "files": [{"url": "https://github.com/MassBank/MassBank-data/releases/download/2026.03/MassBank_NISTformat.msp", "filename": "MassBank_NISTformat.msp"},
               {"url": "https://github.com/MassBank/MassBank-data/releases/download/2026.03/MassBank.json", "filename": "MassBank.json"}]},
    {"name": "gnps_library", "title": "GNPS-LIBRARY (community deposits, current MGF)", "page": "https://external.gnps2.org/gnpslibrary/",
     "licence": "CC0 for direct GNPS deposits; third-party imports keep their own licences",
     "notes": "Whole library; deposits after the train snapshot are the new part.",
     "files": [{"url": GNPS_EXT.format(name="GNPS-LIBRARY"), "filename": "GNPS-LIBRARY.mgf"}]},
    {"name": "gnps_reframe_orbitrap", "title": "GNPS REFRAME positive and negative libraries (Orbitrap)", "page": "https://external.gnps2.org/gnpslibrary/",
     "licence": "CC0 (GNPS default)", "notes": "Same plates as train's timsTOF REFRAME data, measured on an Orbitrap.",
     "files": [{"url": GNPS_EXT.format(name="REFRAME-POSITIVE-LIBRARY"), "filename": "REFRAME-POSITIVE-LIBRARY.mgf"},
               {"url": GNPS_EXT.format(name="REFRAME-NEGATIVE-LIBRARY"), "filename": "REFRAME-NEGATIVE-LIBRARY.mgf"}]},
    {"name": "gnps_small_libraries", "title": "Smaller GNPS libraries: N-acyl dipeptides, LIPID MAPS standards, SUMNER, Tuebingen natural products, NIH pharmacologically active, carnitines, drugs of abuse",
     "page": "https://library.gnps2.org/", "licence": "CC0 unless the import says otherwise (LIPID MAPS: CC BY 4.0; SUMNER: CC BY-NC-SA 4.0)",
     "notes": "Fetched from external.gnps2.org when present, else from the GNPS2 library API.",
     "gnps": ["N-ACYL-DIPEPTIDES", "GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB", "SUMNER", "TUEBINGEN-NATURAL-PRODUCT-COLLECTION",
              "GNPS-NIH-SMALLMOLECULEPHARMACOLOGICALLYACTIVE", "GNPS-SYNTHESIS-CARNITINES", "DRUGS-OF-ABUSE-LIBRARY"]},
    {"name": "gnps_multiplex", "title": "GNPS multiplex synthesis libraries, FILTERED partitions 1 to 4 (reverse-metabolomics conjugates)",
     "page": "https://external.gnps2.org/gnpslibrary/", "licence": "CC0 (GNPS default for direct deposits)",
     "notes": "MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1..4 (270,891 spectra by the GNPS2 API) plus the GNPS2 API's library listing "
              "(gnps2_libraries.json, the spectra_count per library the parsed counts are checked against). GNPS publishes no checksum "
              "(no .md5 file, no Content-MD5 header; the ETag is mtime-size-inode) and regenerates the files daily, so the sha256 below "
              "is of the copy fetched; aria2c checks the size against Content-Length. Labels are isomer-ambiguous (other_data.md 5.4).",
     "files": [{"url": GNPS_EXT.format(name=f"MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-{i}"), "filename": f"MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-{i}.mgf"}
               for i in (1, 2, 3, 4)] + [{"url": "https://library.gnps2.org/api/libraries", "filename": "gnps2_libraries.json"}]},
    {"name": "multims2", "title": "MultiMS2 curated spectra (Zamboni lab)", "page": "https://github.com/zamboni-lab/MultiMS2",
     "licence": "CC0 (data, Zenodo 17250693); MIT (workflow)", "notes": "43.7k beam-type QTOF spectra at 20/40/60 eV.",
     "files": [{"url": "https://raw.githubusercontent.com/zamboni-lab/MultiMS2/main/data/multims2_spectra.mgf", "filename": "multims2_spectra.mgf"}]},
    {"name": "boku_flavonoids", "title": "BOKU in-house MS/MS library of flavonoids and prenylated flavonoids", "page": "https://zenodo.org/records/16762591",
     "licence": "CC BY 4.0", "notes": "", "files": [zf(16762591, "in-house_MSMS_library.mgf", "cfd02785d4c7400fdd06f59fb4580112")]},
    {"name": "cembio_oxylipins", "title": "CEMBIO oxylipin IIMN MS/MS libraries", "page": "https://zenodo.org/records/17176662",
     "licence": "CC BY 4.0", "notes": "MSMS_libraries.zip only (not the 1.4 GB raw files).",
     "files": [zf(17176662, "MSMS_libraries.zip", "9b81ba5fadc98f00a5bb484b5d338045")]},
    {"name": "utrecht_endogenous", "title": "Utrecht endogenous metabolite spectral library (QE-HF)", "page": "https://zenodo.org/records/21394919",
     "licence": "CC BY 4.0", "notes": "MGF and compound list; the cleaning script is not taken.",
     "files": [zf(21394919, "UU_QE_Metabolomics_Standards_Lib_noRT_public.mgf", "fdc4f78a3f913c9b84e4895a7678aaa6"),
               zf(21394919, "UU_QE_Metabolomics_Standards_Lib_noRT_unique_compounds.csv", "00acd98743f1b185a541764b9d9bc4e0")]},
    {"name": "expolib", "title": "ExpoLib 1.0 (toxicants on ZenoTOF, 20-70 V)", "page": "https://zenodo.org/records/20715576",
     "licence": "CC BY 4.0", "notes": "Library files only (not the 12 GB raw tars).",
     "files": [zf(20715576, "ExpoLib1.0_ESI+.msp", "c08dcc4dc3c11eef188dff1eb1f2bc1d"), zf(20715576, "ExpoLib1.0_ESI+.json", "880f079caef098aa799900538efa0dde"),
               zf(20715576, "ExpoLib1.0_ESI+.SDF", "bcbc28a406319aa8272b5830850b1471"), zf(20715576, "ExpoLib1.0_ESI-.msp", "3a7544d71bf9ee3564243095b3134d3d"),
               zf(20715576, "ExpoLib1.0_ESI-.json", "1ab5b8f25c1bce033d8c5f57716097ea"), zf(20715576, "ExpoLib1.0_ESI-.SDF", "f739869575136189f2c0a44fc3693537"),
               zf(20715576, "Library Overview - ESI+.xlsx", "87d7544d7af44e4cd74b438aedfd80d0"), zf(20715576, "Library Overview - ESI-.xlsx", "fb9d4442929fa0c7e1c2d39b9855f813")]},
    {"name": "snyder_ms2", "title": "Snyder lab in-house MS2 libraries (HILIC and RPLC, Q Exactive Plus)", "page": "https://www.shen-lab.org/ms2_data/",
     "licence": "not stated (packaged with GPL-3 R packages)", "notes": "R .rda files; read with a parser, never load in R blindly.",
     "files": [{"url": "https://www.shen-lab.org/ms2_data/mpsnyder_hilic_ms2.rda", "filename": "mpsnyder_hilic_ms2.rda"},
               {"url": "https://www.shen-lab.org/ms2_data/mpsnyder_rplc_ms2.rda", "filename": "mpsnyder_rplc_ms2.rda"}]},
    {"name": "margherita", "title": "margheRita R package with its bundled MS2 library (inst/extdata)", "page": "https://zenodo.org/records/20429563",
     "licence": "GPL-3.0-or-later", "notes": "Source tarball; only the data files under inst/extdata matter.",
     "files": [zf(20429563, "margheRita-0.6.tar.gz", "94e8381a4cf0a46ae0f810606227267c")]},
    {"name": "luebeck_ms2", "title": "Luebeck MS2 library (506 metabolites, Q Exactive HCD, six NCEs)", "page": "https://data.mendeley.com/datasets/9m89d3wjj5/1",
     "licence": "CC BY 4.0", "notes": "mzVault SQLite database plus the compound spreadsheet.",
     "files": [{"url": "https://data.mendeley.com/public-files/datasets/9m89d3wjj5/files/ccd0f011-e208-4339-b327-f952a8b6e35e/file_downloaded", "filename": "MS2_library.db"},
               {"url": "https://data.mendeley.com/public-files/datasets/9m89d3wjj5/files/b1ff47a8-4bb7-42b0-b81f-4f8c9405da64/file_downloaded", "filename": "LC_library.xlsx"}]},
    {"name": "plant_metabolite_library", "title": "Plant Metabolite Spectral Library (LTQ Orbitrap Elite, mzVault)", "page": "https://zenodo.org/records/6916522",
     "licence": "CC BY 4.0", "notes": "",
     "files": [zf(6916522, "Creation of a Plant Metabolite Spectral Library for Untargeted and targeted Metabolomics.db", "993ad3bf4fa6f24b4547b999893f57b2")]},
    {"name": "cbio_inhouse", "title": "CBIO in-house library (Bruker maXis HD)", "page": "https://github.com/RuibingS/inhouse-mass-spectral-library",
     "licence": "CC0", "notes": "Every file of the repository's library/ directory, plus LICENSE and README.",
     "github_dir": ("RuibingS/inhouse-mass-spectral-library", "library"),
     "files": [{"url": "https://raw.githubusercontent.com/RuibingS/inhouse-mass-spectral-library/main/LICENSE", "filename": "LICENSE"},
               {"url": "https://raw.githubusercontent.com/RuibingS/inhouse-mass-spectral-library/main/README.md", "filename": "README.md"}]},
    {"name": "mona_natural_products", "title": "MoNA predefined exports: Vaniya/Fiehn Natural Products Library, UC Davis natural-product libraries, MetaboBASE, dipeptides",
     "page": "https://mona.fiehnlab.ucdavis.edu/downloads", "licence": "not stated per record (host: unspecified licences are acceptable); MetaboBASE CC BY-NC-SA",
     "notes": "JSON and MSP exports of every predefined library whose label matches the list below.",
     "mona": ["=Libraries - Vaniya/Fiehn Natural Products Library", "HCD_natural_product_library", "Dipeptide_pos", "Dipeptide_neg",
              "BEH C18 2_1 mm Natural Products", "MetaboBASE", "alkaloid", "UVPD", "PFP"]},
    {"name": "ornl_metasci", "title": "ORNL MetaSci tandem mass spectrometry library (QE-HF and SCIEX 5600, six energies)", "page": "https://doi.org/10.25983/3011933",
     "licence": "not stated (US DOE / OSTI); confirm before use", "notes": "OSTI rate-limits downloads; this may fail.",
     "files": [{"url": "https://www.osti.gov/servlets/purl/3011933", "filename": "osti_3011933_download"}]},
    {"name": "enveda180_public", "title": "Enveda-180 public release, filtered parquet", "page": "https://zenodo.org/records/21346580",
     "licence": "CC BY 4.0", "notes": "Same spectra as train's enveda-180 plus columns train lacks (CCS, RT, Enamine ID, PubChem CID). Filtered parquet only.",
     "files": [zf(21346580, "enveda-180-filtered.parquet.gz", "8a802a360735c9c330c5a1fbf75f00f2")]},
    {"name": "massbank_human", "title": "Shin-MassBank spectral data (MassBank Human, auto-annotated DDA spectra from about 100 human datasets)", "page": "https://zenodo.org/records/22968507",
     "licence": "CC BY 4.0 (Zenodo record)", "notes": "One zip per dataset (HSA*.zip) plus mzthreshold.csv; annotations are confidence level 2-3.",
     "zenodo_all": 22968507},
    {"name": "clead", "title": "CleaD MSP spectral kit (MS-DIAL; Pos/Neg x CID/EAD)", "page": "https://zenodo.org/records/17852375",
     "licence": "CC BY 4.0", "notes": "", "files": [zf(17852375, "Library .msp.zip", "2637ccb537f50547cf5bda14fa134d9a")]},
    {"name": "tims_bench", "title": "TIMS-Bench data files (Enveda timsTOF benchmark)", "page": "https://zenodo.org/records/20816379",
     "licence": "CC BY 4.0", "notes": "One 9.1 GB zip. Do not use its all_sorted_library_spectra.parquet member: it contains NIST23-derived spectra.",
     "files": [zf(20816379, "data_clean_2026-06-23.zip", "89c87d04ffe2d2314f0ed474c2e11e8d")]},
    {"name": "tims_bench_plant", "title": "TIMS-Bench plant spike-in library only",
     "page": "https://zenodo.org/records/20816379", "licence": "CC BY 4.0",
     "notes": "Exact unmodified member data_clean_tmp/library_spectra/plant_spikein_lib.pq from the published ZIP, "
              "retrieved with HTTP byte ranges. ZIP member CRC verified; the full archive's provider MD5 cannot "
              "be checked from this partial retrieval. No other spectral member is read. Recovery for a source identity census only.",
     "files": [{"url": ZEN.format(rec=20816379, name="data_clean_2026-06-23.zip"),
                "filename": "plant_spikein_lib.pq", "zip_member": "data_clean_tmp/library_spectra/plant_spikein_lib.pq"}]},
    # Structure databases for the candidate pool (no spectra). PubChem's md5 values are the ones its .md5 files held on 2026-10-27.
    {"name": "pubchem_links", "title": "PubChem Target links: compounds linked to organisms (taxonomy2cid) and pathways (pathway2cid), with taxon info",
     "page": "https://ftp.ncbi.nlm.nih.gov/pubchem/Target/", "licence": "PubChem: no restrictions (public domain)",
     "notes": "taxonomy2cid aggregates LOTUS, NPASS, FooDB, NPAtlas, KNApSAcK, NORMAN and others; the README documents the columns.",
     "files": [{"url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Target/README", "filename": "README"},
               {"url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Target/taxonomy2cid.tsv.gz", "filename": "taxonomy2cid.tsv.gz"},
               {"url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Target/taxonomy2info.tsv.gz", "filename": "taxonomy2info.tsv.gz"},
               {"url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Target/pathway2cid.tsv.gz", "filename": "pathway2cid.tsv.gz"}]},
    {"name": "pubchemlite", "title": "PubChemLite for Exposomics v3.3.0 (2026-09-25)", "page": "https://zenodo.org/records/22953038",
     "licence": "CC BY 4.0", "notes": "One CSV: PubChem compounds with annotation categories and literature/patent counts.",
     "files": [zf(22953038, "PubChemLite_exposomics_20260925.csv", "3023e89b20e5b57bd3e2c70dc1366be1")]},
    {"name": "norman_susdat", "title": "NORMAN SusDat merged suspect list S0 (NORMAN-SLE-S0.0.6.1)", "page": "https://zenodo.org/records/15741861",
     "licence": "CC BY 4.0", "notes": "The InChIKey list (what the pool uses) and the metadata CSV; the 124 MB full CSV and the xlsx copies are not taken.",
     "files": [zf(15741861, "SusDat_InChIKeys_20250603.txt", "2f78ce07ee362e659432d8a27b504dd6"),
               zf(15741861, "SusDat_metadata_20250625.csv", "9242b1a38013d8e597867068f7ad6732")]},
    {"name": "chebi", "title": "ChEBI flat files (structures, compounds, chemical data, origins, database accessions), October 2026",
     "page": "https://ftp.ebi.ac.uk/pub/databases/chebi/flat_files/", "licence": "CC BY 4.0 (LICENSE file in the directory)",
     "notes": "The 2025 reorganised layout; structures.tsv.gz carries the structure strings.",
     "files": [{"url": f"https://ftp.ebi.ac.uk/pub/databases/chebi/flat_files/{n}", "filename": n}
               for n in ("README", "LICENSE", "structures.tsv.gz", "structure_registry.tsv.gz", "compounds.tsv.gz", "chemical_data.tsv.gz",
                         "compound_origins.tsv.gz", "database_accession.tsv.gz")]},
    {"name": "pubchem_extras", "title": "PubChem Compound Extras: SMILES, masses, InChI/InChIKey, parents, third-party identifiers and PubMed links per CID",
     "page": "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/", "licence": "PubChem: no restrictions (public domain)",
     "notes": "The per-CID flat files of the 2026-10-26 dump; README-Extras documents the columns. About 10 GB.",
     "files": [{"url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/README-Extras", "filename": "README-Extras"},
               {"url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-Parent.gz", "filename": "CID-Parent.gz", "md5": "8d839344d1e09f49960ac0dbb333d589"},
               {"url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-Identifiers.tsv.gz", "filename": "CID-Identifiers.tsv.gz", "md5": "89f8b64bacc61bce093a167e09507429"},
               {"url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-PMID.gz", "filename": "CID-PMID.gz", "md5": "ea46bb397c50f3ee3e00fbe711222805"},
               {"url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-Mass.gz", "filename": "CID-Mass.gz", "md5": "a2c32e86eef851969d5836f966ca118e"},
               {"url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz", "filename": "CID-SMILES.gz", "md5": "0a93edc9a5902611079454e114114ef2"},
               {"url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-InChI-Key.gz", "filename": "CID-InChI-Key.gz", "md5": "1481bf7e6753b0c48aa44a143d4bdf72"}]},
    # Pretrained model weights for the class-2 ranker (ranker/README.md). The md5 is from the Zenodo record's file list.
    {"name": "dreams", "title": "DreaMS pretrained weights: ssl_model.ckpt (the self-supervised backbone, Bushuiev et al. 2024)",
     "page": "https://zenodo.org/records/10997887", "licence": "CC BY 4.0 (Zenodo record); the DreaMS code is MIT (github.com/pluskal-lab/DreaMS)",
     "notes": "ssl_model.ckpt only; the record's embedding_model.ckpt (the contrastive head on the same backbone) is not taken. A Lightning checkpoint: "
              "read only through a restricted unpickler that admits tensors and plain containers (ranker/backbone.py), never a full unpickle.",
     "files": [zf(10997887, "ssl_model.ckpt", "4deee91dd4486c2b6cbcde1f200b8f50")]},
    # Simulated spectra (results/rankers/isdb/README.md). The md5 values are from the Zenodo record's file list (2026-11-04).
    {"name": "isdb", "title": "ISDB, the In Silico Spectral Database of natural products, version 5.0.0: CFM-ID 4 predictions for the LOTUS structures, energy-summed, positive ([M+H]+) and negative ([M-H]-)",
     "page": "https://zenodo.org/records/14887271", "licence": "CC BY 4.0 (Zenodo record; Allard, Bisson, Rutz). The host allows CFM-ID 4 and spectra generated with it (other_data.md, section 3)",
     "notes": "The two LOTUS energySum MGFs only (one summed spectrum of 10, 20 and 40 eV per structure and polarity); the record's Wikidata files, energyAll files "
              "and the cfm-predict output zips are not taken. CFM-ID 4 was fitted on METLIN spectra, so its predictions may echo measured spectra of benchmark molecules "
              "(results/rankers/isdb/README.md, leakage). Read with clean/readers.py's MGF parser (rankers/isdb/build_index.py), never executed.",
     "files": [zf(14887271, "isdb_lotus_pos_energySum.mgf", "c025e3365ca913b46ec4f6637d381911"),
               zf(14887271, "isdb_lotus_neg_energySum.mgf", "030bafb2b7b17b4ce49aa4d6ed9d2ef3")]},
]


def log(msg: str) -> None:
    """Timestamped progress line."""
    print(f"{dt.datetime.now():%H:%M:%S} {msg}", flush=True)


def get_json(url: str):
    """GET a JSON document with a browser-like user agent."""
    req = urllib.request.Request(url, headers={"User-Agent": "mass-spec-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def head_ok(url: str) -> bool:
    """True when a HEAD request succeeds."""
    r = subprocess.run(["curl", "-sIL", "--max-time", "60", "-o", "/dev/null", "-w", "%{http_code}", url], capture_output=True, text=True)
    return r.stdout.strip().startswith("2")


def digest(path: Path, algo: str) -> str:
    """Streaming hash of a file."""
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


ARIA2 = shutil.which("aria2c")
USER_AGENT = "mass-spec-downloader/1.0"


def download_command(url: str, dest: Path, md5: str | None) -> list[str]:
    """aria2c when installed (several connections per file, resume from its control file, the provider md5 checked
    by aria2 itself), else curl with resume and retries. See AGENTS.md, "Downloads"."""
    if ARIA2:
        cmd = [ARIA2, "-x", "8", "-s", "8", "-k", "1M", "-c", "--file-allocation=none", "--auto-file-renaming=false",
               "--allow-overwrite=true", "--max-tries=6", "--retry-wait=15", "--console-log-level=warn", "--summary-interval=0",
               f"--user-agent={USER_AGENT}", "-d", str(dest.parent), "-o", dest.name]
        if md5:
            cmd.append(f"--checksum=md5={md5}")
        return cmd + [url]
    return ["curl", "-L", "--fail", "--retry", "6", "--retry-delay", "15", "--retry-all-errors", "-C", "-", "-sS", "-A", USER_AGENT, "-o", str(dest), url]


def fetch(url: str, dest: Path, md5: str | None) -> bool:
    """Download with resume and retries; verify the provider md5 when given. Returns success."""
    if dest.exists() and dest.stat().st_size > 0 and not dest.with_name(dest.name + ".aria2").exists() and (md5 is None or digest(dest, "md5") == md5):
        log(f"  have {dest.name} ({dest.stat().st_size / 1e6:,.1f} MB)")
        return True
    cmd = download_command(url, dest, md5)
    log(f"  get  {dest.name} <- {url}" + (" (aria2c)" if ARIA2 else " (curl)"))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 and dest.exists() and dest.stat().st_size > 0:  # a server that refuses ranges: start over once
        dest.unlink()
        dest.with_name(dest.name + ".aria2").unlink(missing_ok=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        log(f"  FAIL {dest.name}: {(r.stderr or r.stdout).strip()[-300:]}")
        return False
    if md5 is not None and digest(dest, "md5") != md5:
        log(f"  FAIL {dest.name}: md5 mismatch, file removed")
        dest.unlink()
        return False
    log(f"  done {dest.name} ({dest.stat().st_size / 1e6:,.1f} MB)")
    return True


class RangeReader(io.RawIOBase):
    """Read-only seekable HTTP object for retrieving one allowlisted ZIP member."""

    def __init__(self, url: str):
        self.url, self.position = url, 0
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:
            if response.status != 206:
                raise ValueError("server does not support byte ranges")
            self.size = int(response.headers["Content-Range"].split("/")[1])
            response.read()

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if self.position < 0:
            raise ValueError("negative seek")
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.position + size)
        if end <= self.position:
            return b""
        start = self.position
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}", "User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{self.size}":
                raise ValueError("unexpected range response")
            block = response.read()
        if len(block) != end - start:
            raise ValueError("truncated range response")
        self.position = end
        return block


def fetch_zip_member(url: str, member: str, dest: Path) -> bool:
    """Retrieve the named member as bytes; zipfile verifies its CRC without extracting other members."""
    try:
        with RangeReader(url) as remote, zipfile.ZipFile(remote) as archive:
            info = archive.getinfo(member)
            if info.file_size > 100_000_000:
                raise ValueError("unexpectedly large selective ZIP member")
            payload = archive.read(member)
        dest.write_bytes(payload)
        log(f"  done {dest.name} ({len(payload) / 1e6:.1f} MB; selected ZIP member, CRC verified)")
        return True
    except Exception as error:
        log(f"  FAIL {dest.name}: {error}")
        return False


def resolve(src: dict) -> list[dict]:
    """The file list of a source, including the entries resolved from APIs."""
    files = list(src.get("files", []))
    for name in src.get("gnps", []):
        url = GNPS_EXT.format(name=name)
        if not head_ok(url):
            url = GNPS_API.format(name=name)
        files.append({"url": url, "filename": f"{name}.mgf"})
    if "mona" in src:
        wanted = [w.lower() for w in src["mona"]]  # "=label" means the whole label, else a substring
        for entry in get_json(MONA_LIST):
            label = entry.get("label", "").lower()
            if not any(label == w[1:] if w.startswith("=") else w in label for w in wanted):
                continue
            for fmt in ("jsonExport", "mspExport"):
                exp = entry.get(fmt)
                if exp and exp.get("id"):
                    files.append({"url": MONA_GET.format(id=exp["id"]), "filename": exp["exportFile"], "label": label})
    if "github_dir" in src:
        repo, sub = src["github_dir"]
        for item in get_json(f"https://api.github.com/repos/{repo}/contents/{sub}"):
            if item.get("type") == "file" and item.get("download_url"):
                files.append({"url": item["download_url"], "filename": item["name"]})
    if "zenodo_all" in src:
        for f in get_json(f"https://zenodo.org/api/records/{src['zenodo_all']}")["files"]:
            md5 = f.get("checksum", "").removeprefix("md5:") or None
            files.append({"url": f["links"]["self"], "filename": f["key"], "md5": md5})
    return files


def write_source_md(src: dict, outdir: Path, files: list[dict], ok: dict[str, bool]) -> None:
    """SOURCE.md with provenance and checksums of everything in the directory."""
    lines = [f"# {src['title']}", "", f"- Source page: {src['page']}", f"- Downloaded: {dt.date.today().isoformat()} by scripts/download_raw.py",
             f"- Licence: {src['licence']}"]
    if src.get("notes"):
        lines.append(f"- Notes: {src['notes']}")
    lines += ["- Untrusted data: never execute, import or unpickle anything in this directory.", "", "## Files", "",
              "| file | bytes | sha256 | provider md5 | status |", "|---|---|---|---|---|"]
    for f in files:
        p = outdir / f["filename"]
        if p.exists() and ok.get(f["filename"]):
            lines.append(f"| {f['filename']} | {p.stat().st_size:,} | {digest(p, 'sha256')} | {f.get('md5') or ''}{' (verified)' if f.get('md5') else ''} | ok |")
        else:
            lines.append(f"| {f['filename']} | | | | FAILED: {f['url']} |")
    (outdir / "SOURCE.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    """Download every source (or the selected ones) and write the SOURCE.md files."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default="", help="comma-separated source names")
    ap.add_argument("--skip", default="", help="comma-separated source names")
    ap.add_argument("--list", action="store_true", help="print the sources and exit")
    args = ap.parse_args()
    only = {s for s in args.only.split(",") if s}
    skip = {s for s in args.skip.split(",") if s}
    if args.list:
        for s in SOURCES:
            print(f"{s['name']:28s} {s['title']}")
        return
    failures = []
    for src in SOURCES:
        if (only and src["name"] not in only) or src["name"] in skip:
            continue
        outdir = DATA / src["name"]
        outdir.mkdir(parents=True, exist_ok=True)
        log(f"== {src['name']}: {src['title']}")
        try:
            files = resolve(src)
        except Exception as e:  # noqa: BLE001 - keep going with the other sources
            log(f"  FAIL resolving file list: {e}")
            failures.append(src["name"])
            write_source_md(src, outdir, [], {})
            continue
        ok = {f["filename"]: (fetch_zip_member(f["url"], f["zip_member"], outdir / f["filename"])
                              if "zip_member" in f else fetch(f["url"], outdir / f["filename"], f.get("md5"))) for f in files}
        write_source_md(src, outdir, files, ok)
        if not all(ok.values()):
            failures.append(src["name"])
    total = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    log(f"finished: {total / 1e9:,.2f} GB under {DATA}; failures: {failures or 'none'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

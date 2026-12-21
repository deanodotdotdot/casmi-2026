# GNPS multiplex synthesis libraries, FILTERED partitions 1 to 4 (reverse-metabolomics conjugates)

- Source page: https://external.gnps2.org/gnpslibrary/
- Downloaded: 2026-11-04 by scripts/download_raw.py
- Licence: CC0 (GNPS default for direct deposits)
- Notes: MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1..4 (270,891 spectra by the GNPS2 API) plus the GNPS2 API's library listing (gnps2_libraries.json, the spectra_count per library the parsed counts are checked against). GNPS publishes no checksum (no .md5 file, no Content-MD5 header; the ETag is mtime-size-inode) and regenerates the files daily, so the sha256 below is of the copy fetched; aria2c checks the size against Content-Length. Labels are isomer-ambiguous (other_data.md 5.4).
- Untrusted data: never execute, import or unpickle anything in this directory.

## Files

| file | bytes | sha256 | provider md5 | status |
|---|---|---|---|---|
| MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1.mgf | 182,912,996 | e0ac483edfe90c256bb83312bdb0b165bee570eee8105134681fce4ecbb97f9c |  | ok |
| MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-2.mgf | 168,708,342 | 7981bba09e915c1693d80beb308b8ce7c6960df29f0e4c5d1f9f9be296408ebd |  | ok |
| MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-3.mgf | 168,063,274 | f03d2bbb56fd5d784bebd69923c430340bb08dcc2932677c86b05a8fbaaa3647 |  | ok |
| MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-4.mgf | 27,317,493 | 8c333beea82f11a7be65c6cd762e9eeed0a9265a63dbda4d58998edd6a172e0c |  | ok |
| gnps2_libraries.json | 23,097 | 9856f4ef8f15b42feec678d43346cc3242d4f292ef9f65959416beb54d2dd81f |  | ok |

# Reference for P(q): silica core + DOPC bilayer (SAXS)

`Silica_DOPC_SAXS.npy`: SAXS of silica particles with a DOPC bilayer, no DNA. Columns
[q (1/A), I, sigma], 489 points, q 0.00252-0.499. `measured_sq.py` fits a polydisperse sphere to it
(q 0.015-0.16) and uses that sphere as P(q) for every bridged curve (TIMELINE 2.5, author's choice
of 2026-12-02; vault note `01_Blocks/01_Experiment/Huat_Data_Pq_selection.md`, section 10).

- Source: Huat Chiang's paper repository, pozzo-research-group/silica_lipid_DNA,
  `Data/SANS/sub_data/np_files/Silica_DOPC_SAXS.npy` (SAXS data, although the folder is named SANS).
  Copied unchanged on 2026-12-04 from a local copy of that repository.
- md5: `7c4720379f31d43d99200360c120c24f`
- Paper: Chiang et al. 2025, Soft Matter, https://doi.org/10.1039/d5sm00924c, Fig. 2A
  (silica + DOPC curve).
- License of the source repository: MIT, Copyright (c) 2025 pozzo-research-group.

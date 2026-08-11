# Simulation and analysis provenance

This note separates the code that generated the accepted Monte Carlo outputs
from later code used to validate, summarize, and present those immutable
outputs. The distinction matters because the simulation driver records the
analysis-script hash for provenance, even though it does not import or execute
that script.

## Timeline and exact source snapshots

1. The plotting-only Wilson-endpoint fix described in the Supplement preceded
   the accepted runs. All five production grids were then rerun from scratch
   under one common simulation-generation version.
2. Every production `metadata.json` records these generation-time files:
   - `src/sparsemed/core.py`: `482b5613ce25566d2e7fed748fd1a2616df047df021a6ad98786e9127d313d38`
   - `scripts/analyze_results.py`: `934decd99a7f45e5446bf9bdd1f20c55fe4bad13063399d6ede00b1f4d090989`
3. After all accepted grids had completed, analysis-only validation and
   reporting changes produced the script used for the reported figures,
   tables, and metrics:
   - `scripts/analyze_results.py`: `702ae0986a42fb7332890bddd2d2bf74af997b4caae60cc18af089fcd5d6e3c3`
4. During the final submission audit, a post-run hardening guard was added to
   the implementation:
   - `src/sparsemed/core.py`: `b7f22fab5776064e308edb0d64306f0095145f5e367361bb771c3a7e12a8c8db`
5. The packaging version of the analyzer adds only validation of the preserved
   source snapshots and corresponding manifest fields:
   - `scripts/analyze_results.py`: `1cf5357bc7453653a02ea05be44134ce8119407d84a47de49e0d540d5675a5a0`

The exact generation-time snapshots are preserved as
`references/provenance/analyze_results_generation.py` and
`references/provenance/core_generation.py`. The exact reporting analyzer is
preserved as `references/provenance/analyze_results_reporting.py`. Their bytes
reproduce the corresponding 934, 482, and 702 hashes above.

The 934-to-702 analyzer changes clarify metric names and table headings, strengthen
input validation, add a relevance diagnostic, and revise figure legends and
layouts. One display rule suppresses an ARP-IV accuracy point when fewer than
half of replications return finite estimates; the machine-readable summaries
retain every value, and the companion panel reports the unconditional failure
rate. None of these changes alters a raw output, data-generating process,
estimator, threshold, partition, seed, or analysis cell.

The 702-to-1cf packaging change only validates the generation-time snapshots
against the hashes recorded in every production metadata file and writes those
hashes to the analysis manifest. Regeneration with 1cf leaves the reported
metrics, CSVs, tables, and PNG figures byte-identical to the 702 outputs. It may
change PDF creation metadata and the manifest itself, neither of which is a
reported numerical result.

The final core change only checks whether the covariate Gram matrix `W'W` is
singular or nonfinite before attempting its inverse. Such a case now returns
the method's documented fail-closed result instead of raising a numerical
exception. This is post-run defensive hardening, covered by
`test_vertex_iv_fails_closed_for_singular_covariate_gram`; it cannot alter any
archived successful production row. No archived result was regenerated after
this guard was added.

## Immutable raw-input manifest

`results/analysis_20260810/analysis_manifest.json` is the content-addressed
manifest for the final analysis. It records the packaging analyzer and hardened
core hashes under `source_sha256`, the generation-time analyzer and core hashes
under `recorded_source_snapshot_sha256`, validated task and row counts,
software versions, and SHA-256 hashes for every accepted `raw.csv`,
`summary.csv`, and `metadata.json`. These separate fields identify the code
used at each phase without implying that current post-run hardening generated
the archived outputs.

| Grid | `raw.csv` SHA-256 | `summary.csv` SHA-256 | `metadata.json` SHA-256 |
|---|---|---|---|
| Confirmatory | `7a2e35ef582ae632056a89a036638b90b773974f5b8973fc784966c2406f5121` | `f2732e973df7efb32756c7a1ef16a1178cbf81f564ad08b7dd6dac6c074d590e` | `7ee7c65bd5a59c33f48c1d7554330dbe9984165120ac96c6897268c82681cf91` |
| Null stress | `32294cb68dcb6da66f0e1c25d6f25248993781937bcfdb084f542e21a50ab1e1` | `6c47528c4bae0c8a62d297ecd1071b1f6ebd7277140912668451a00d8d7cbe41` | `7503bba4d351dac4568bb53a1f2073dc3f83adbc02f8e74a8af23f261382fe60` |
| Boundary stress | `71b23823b048707f70c928bee751180acd907a459a46b0f92e02431db37b1432` | `75245618927afb49b73f719592975eaa3f1709dc3853957a75cbe519b4395fac` | `d54db6cf1b188e79f8c66737ca4d9ee58ee530466bc194d76c068e71454ba8eb` |
| Rank stress | `5ef20cf984ccb8bcfd80597fd8cc740a629cf85cf6ac445b3d8384549cfce4b3` | `9aae3f23a33b3edc416733880c19145f15f027e075b4f9fc0a70c5940f003007` | `456bd65a0ed937de96a181305e4435355eb58ad17d639ff12c4bc5e758b02308` |
| Misspecification stress | `eab65d77a5097ff8ce930d4f22f4d6bdf1c871e6dd7a2abc3ab8354bbfb1abad` | `397e27ec874e9aac852ac263d5097d0e5d0eaad927cb14c04f12e6ef7bffa07c` | `13a74cf81885fd551cf62f387e833af463a6eba485dad483e7a96a94424a607d` |

These hashes permit byte-for-byte verification that the figures, tables, and
reported metrics were computed from the frozen accepted inputs.

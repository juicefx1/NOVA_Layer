# Ground-truth benchmark build scripts (reference record)

How `06_Test/benchmarks/{short_hair,long_hair}` were made on 2026-11-26 in the Claude
cloud workspace. Paths are that workspace's (`/home/claude/gs/...`); adapt before reuse.

- `keyer_greenscreen.py`: IBK-style colour-difference key with a clean-plate estimate.
- `composite_presenter.py`: short_hair = keyed presenter over the LIE_103 crowd plate.
- `key_long_hair_and_composite.py`: long_hair = LIE_101 teal-background hair plate keyed
  (blue minus red, two-pass local clean plate), composited as
  `I + (1 - a)(crowd - clean_plate)`; burned-in slate rows are excluded when scoring.
- Score with `02_Source/tools/research_fusion_benchmark.py ... --rows 45:1030`.

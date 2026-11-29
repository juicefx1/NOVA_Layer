# 2026-11-29 — Combining the 8 px and 48 px passes (core + fringe), and colour alpha as the judge

## Question (owner)
Can the main (core) matte and the fine hair be extracted each in its favourable way and combined, for
example by mixing in a colour/difference-type alpha?

## Data
Existing renders, no new inference: five clips with tracker-like model masks (12 frames each) and
windhair with real SAM 2.1 Tiny/Small masks (23 frames). Edge MAE in the ±24 px band of the benchmark
mask, valid edges, rows 45:1030 (`scripts/split_fuse.py`; numbers differ slightly from the
benchmark tool, which bands differently).

## 1. Region splits (`logs/split_fuse.log`; mean over 7 runs)
| method | mean MAE |
|---|---|
| 8 px only | 0.0958 |
| 48 px only | 0.0954 |
| band: 8 px within 8 px of the mask, 48 px beyond | 0.1000 |
| band + strand texture gate beyond the band | 0.1008 |
| max(8 px, 48 px) | 0.0998 |
| **per-pixel oracle (needs truth)** | **0.0688** (−28%) |
- Splitting by region does not help. Where 48 px wins (long hair), it wins *inside* the 8 px band too
  (band variant on long_hair 0.1333 vs 48 px 0.1062): the wider unknown region changes the model's
  answer near the mask edge, not only beyond it.
- The oracle shows large room (−28%) for a per-pixel choice.

## 2. Colour alpha as the per-pixel judge (`scripts/color_select.py`, `logs/color_select.log`)
F and B estimated locally from the image (Gaussian-weighted means where both passes agree on opaque /
clear; the true background is never used). Per pixel the pass with the smaller compositing residual
|I − (aF + (1−a)B)|, a soft version, and the closed-form colour alpha where |F−B| > 0.2.
| method | mean MAE |
|---|---|
| residual select | 0.0972 |
| soft select | 0.0970 |
| colour alpha where contrast > 0.2 | 0.1305 |
- No gain on average; helps only flyaway (0.0375 vs 0.0392) and short_hair slightly, never fixes the
  haze on `man`. The colour alpha itself is far worse: over busy crowd backgrounds the local B estimate
  is wrong, so I ≈ aF + (1−a)B does not pin down a.

## Meaning
- Colour/difference alphas need a **known, smooth background** (a screen or a clean plate); on natural
  backgrounds they cannot judge between AI passes. Next: test them where B is known (blue/green
  plates; clean plates), with care because the keyed ground truth is itself a colour key.
- A per-pixel selector worth up to 28% would have to be learned (features: both passes, image
  texture, distance to mask, temporal agreement) — a research direction, not a rule.

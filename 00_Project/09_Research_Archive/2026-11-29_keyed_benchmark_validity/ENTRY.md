# 2026-11-29 — Keyed benchmark validity: window rim and a corrected diagnosis

## Question
Two keyed ground-truth clips (kb_116_028_longback, kb_102_014_green) had much larger errors than
the others. The earlier note blamed spill-tinted light cloth breaking the key. Is the ground truth
wrong there, and do the preset/rule conclusions change?

## What the frames show (error maps, plate/composite/truth/valid review)
- **longback**: the truth follows the shoulder correctly in the plate. The large red error
  (NOVA too high) is NOVA extending the matte over a grey shirt of a person lying in the
  *background* plate, right next to her shoulder. That is a real matting error on a lookalike
  background, not a key error. **The earlier "spill" diagnosis was wrong** for this clip; its
  scores are valid (a hard case).
- **green**: the screen is only seen through a car window. The car frame keys as foreground and
  is connected to the woman, so the window rim was scored as subject edge. NOVA (correctly)
  mattes only the woman, so the rim counted as error. A ground-truth definition problem.

## Change
`tools/build_keyed_benchmark.py --opening-rim PX`: excludes the outline (+-PX) of the convex hull
of the visible screen from `valid/`. Rebuilt kb_102_014_green with `--opening-rim 30`: frames and
truth bit-identical to before, only `valid/` changes (old masks kept as `valid_v1/`).

## Result (kb_102_014_green, frames 10-33, rows 45:1030; edge MAE / gross / dtSSD)
| output | old valid | rim excluded |
|---|---|---|
| 8 px (default) | 0.0839 / 10.2% / 0.113 | **0.0569 / 6.3% / 0.086** |
| 48 px (old hair) | 0.1853 / 20.5% / 0.089 | 0.0965 / 10.1% / 0.078 |
| 8 px bicubic | 0.0837 | 0.0566 |
| original plate, 8 px | 0.1027 | 0.0815 |
| original plate, screen 48 px | 0.2035 | 0.1240 |

Errors drop by a third to a half, rankings unchanged: 8 px more accurate, 48 px steadier.
shot_rules_v3 still picks the better edge region on this clip (8 px).

## Meaning
- Ground truth from keys needs a definition of "subject" as well as a correct alpha: set pieces
  that key as foreground must be excluded from scoring.
- Negative/corrective result recorded: the spill explanation is withdrawn for longback.

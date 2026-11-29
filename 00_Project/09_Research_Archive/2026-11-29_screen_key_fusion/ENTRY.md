# 2026-11-29 — Screen shots: AI core + colour-difference key in the hair band (negative result)

## Question
The core+fringe study (same day) showed that colour alphas cannot judge AI passes over natural
backgrounds because the background is unknown. On blue/green screens the background *is* known.
Does mixing a colour-difference key into the AI matte's edge band help there? And does the key
open screen pockets inside the subject (open item from 2026-11-26)?

## Data and method (`scripts/screen_fusion.py`)
- Compressed YouTube green-screen clips (user-supplied): fighter 1280×590 f90–119, presenter 1080p
  f100–129. AI matte: the 11-28 ONNX HR-2K screen-preset render (48 px, edge colour on).
- Original ProRes screen plates of the five keyed benchmarks (flyaway, messy, man (blue), green,
  longback; 24 frames each). AI matte: the 11-29 `plate_default` render (8 px).
- Clean screen per frame by normalized convolution of pixels outside the dilated SAM mask;
  K = 1 − clip(d(I)/d(B)), d = screen channel − max(other two). Band = AI 0.02<a<0.98 (dilated
  3 px) within 24 px of the SAM mask edge. Variants in the band: `key` (K), `min`, `soft`
  (½(A+K)), `gkey`/`gsoft` (K through a luma-guided filter, r 4, to remove 4:2:0 chroma blocks),
  and the **control** `gai`/`gaisoft` (the same guided filter on the AI matte, no key).
- Judged by reference-free flicker (`nova_layer.temporal_stability --flow farneback`) and frames.
  On the ProRes plates the keyed truth exists but is itself a colour key, so MAE vs truth is
  **circular for every key variant** and only independent for the control.

## Results
Flicker (warp error / strong-change share; lower = steadier):
| | ai | key | soft | gsoft | control gai | control gaisoft |
|---|---|---|---|---|---|---|
| fighter (mp4) | 0.0166 / 3.53% | 0.0409 / 12.8% | 0.0245 / 5.8% | 0.0158 / 2.3% | 0.0154 / 2.0% | **0.0137** / 2.1% |
| presenter (mp4) | 0.0133 / 1.63% | 0.0249 / 5.8% | 0.0159 / 2.1% | **0.0102 / 0.76%** | 0.0144 / 1.5% | 0.0112 / 0.97% |
| ProRes plates, mean of 5 | 0.0315 / 8.7% | 0.0945 / 30.6% | 0.0431 / 14.2% | 0.0284 / 7.2% | **0.0244 / 6.2%** | 0.0248 / 6.5% |

MAE vs keyed truth on the ProRes plates (`logs/mae_vs_key_truth_prores.log`):
| | flyaway | messy | man | green | longback |
|---|---|---|---|---|---|
| ai | 0.0503 | 0.0627 | 0.0318 | 0.0813 | 0.0724 |
| control gai | 0.0586 | 0.0680 | 0.0408 | 0.0882 | **0.0696** |
| control gaisoft | 0.0541 | 0.0652 | 0.0357 | 0.0845 | 0.0699 |
| gsoft (circular) | 0.0491 | 0.0524 | 0.0308 | 0.0644 | 0.0808 |

- The raw key is far noisier than the AI matte (3× flicker on ProRes, 2.5× on mp4): sensor grain
  and compression blocks enter the alpha. Visually it shows 8×8 steps on the fighter's legs.
- Every flicker gain of the key blends is matched or beaten by the control (plain guided smoothing
  of the AI matte) on 6 of 7 clips; only presenter favours gsoft (−9% vs control). So the gain is
  smoothing, not the key.
- The control shows the trap: smoothing lowers flicker 20–23% but raises MAE in 4 of 5 plates
  (+4 to +28%). A flicker score alone rewards blur.
- gsoft's lower MAE on 4 plates is not evidence (the truth is a key of the same kind); even so it is
  worse on longback (0.0808 vs 0.0724).
- Screen pockets: none found in these frames with the strict test (K<0.15 inside a>0.5, ≥40 px,
  not touching the AI edge), so the pocket question stays open.

## Decision
Not shipped. Mixing a colour key into the AI band adds noise; the flicker it removes comes from
smoothing, which costs accuracy. Keep the AI matte as is on screens. Interior pockets need a clip
where they actually occur (fighter f130–159, between shield and head, per 2026-11-26).

## Meaning (thesis)
- A reference-free flicker metric must be paired with a smoothing control and an accuracy check;
  otherwise blur wins.
- A colour key is a good *truth generator* (with clean plates and uncompressed footage) but a poor
  per-frame *signal* to mix into a strong AI matte.

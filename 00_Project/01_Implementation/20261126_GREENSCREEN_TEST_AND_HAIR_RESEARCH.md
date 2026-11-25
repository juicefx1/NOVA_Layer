# Green-screen test and hair-matting research (2026-11-26)

## Green-screen clips (user-supplied, 04_Assets)

Full app render path: SAM 2.1 Small prompt → SAM 2.1 Tiny propagation (CPU) →
`extract_alpha_clip` with the **Blue / green screen** preset (BiRefNet HR Swin-L, edge
region 48 px, edge colour estimation on), provider 1.6.0, `birefnet_crop_matting_v3`.
Reference: an IBK-style colour-difference chroma key (clean-plate screen difference from
pixels outside the dilated SAM mask), not ground truth.
Images: `06_Test/reports/greenscreen/` (`fighter_review.jpg`, `fighter_zoom.jpg`,
`presenter_zoom.jpg`, `screen_holes.jpg`).

| Clip | Frames | Tracking | Flicker NOVA HR | + Fast motion preset | Chroma key |
|---|---|---|---:|---:|---:|
| Presenter `zpyzV4xgjYY_cf1560.mp4` (1080p) | 100–159 | min conf 0.987 | **0.0132** | — | 0.0169 |
| Fighter `usWMdG2AkDQ_ff9af0.mp4` (1280×590, fast) | 90–149 | min conf 0.929 | 0.0188 | **0.0162** | 0.0250 |

(Farneback flow, independent of the smoother's DIS flow.)

- Presenter: grey hair edge soft and natural without green fringe on light and dark
  backgrounds; the chroma key leaves a green fringe on hair and ears. Glasses and hands clean.
- Fighter: NOVA matte is solid through the dark costume and excludes floor shadows; the
  chroma key has holes in the costume and noisy edges. Hair and shield rims clean.
- Gap: screen visible through pockets **inside** the subject (between shield and head)
  stays green, because those pixels lie in the definite foreground. A prototype that
  opens strongly screen-coloured pixels (key alpha < 0.2) opens the pocket but notches
  the shield rim (blocky key from the compressed mp4). Not shipped; follow-up: restrict
  to interior pockets (definite foreground, minimum area) with a soft key.
- Speed on 2 CPU cores: ~32 s/frame (590p), ~35–55 s/frame (1080p).

## Hair/fur on natural footage: available methods

| Method | Type | Hair quality | License | Commercial |
|---|---|---|---|---|
| MatAnyone 2 (S-Lab, 2025) | video, first-frame mask | best seen | S-Lab License 1.0 | no (ask S-Lab) |
| MatAnyone (2025) | video | high | S-Lab License 1.0 | no |
| VideoMaMa (Adobe/KAIST, 2026) | video, mask-to-matte diffusion | very high | CC BY-NC 4.0 + Stability community | no |
| GVM (SIGGRAPH 2025) | video, diffusion | high (hair) | BSD-2 academic only | no (ask) |
| ZIM (NAVER, ICCV 2025) | image | high | CC BY-NC 4.0 | no |
| MGMatting | image | good | CC BY-NC 2.0 | no |
| RobustVideoMatting | video, humans | medium | GPL-3.0 | copyleft |
| Matting Anything | image, SAM + M2M | medium | MIT | yes |
| **BiRefNet HR-matting 2K** | image, 2048 | high | MIT | **yes** |
| **BiRefNet-matting (HR, in use)** | image, 1024 | good | MIT | **yes** |

Conclusion: the strongest current video matting models are non-commercial. Within
licences usable at a studio, BiRefNet (in use) remains the best option; the next step is
BiRefNet HR-matting 2K at its native 2048 on the RTX 3090 (does not fit 7 GB CPU RAM).
MatAnyone 2 is worth a quality comparison only if a commercial licence is pursued.

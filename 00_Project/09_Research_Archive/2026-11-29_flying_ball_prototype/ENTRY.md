# 2026-11-29 — Flying-ball element without a reference (prototype)

## Idea (owner)
For shots like a pitched baseball: give a clean plate (and optionally a reference clip) and
get a ball with the right size, speed and motion blur. Decision: compute it physically rather
than generate it; a reference is a check, not an input.

## Method (`scripts/flying_ball.py`)
- Camera: pinhole, horizontal FOV (default 40°; later from metadata or MoGe), plate fps
  (23.976), shutter fraction (default 0.5 = 180°).
- Path: start/end screen points + distances → 3D points; launch velocity solved so the ball
  reaches the end under gravity at the given speed; backspin 2,200 rpm.
- Render: lit sphere (7.3 cm) with a two-lobe seam curve rotating in body frame; each frame
  integrates sub-samples over the shutter, **adaptive count (≤ 0.5 px screen travel per
  sample)** so long streaks do not step (a fixed 32 samples showed repeated seam marks).
- Grain: plate grain level (20th-percentile high-pass std of 64 px tiles) added where alpha > 0.
- Output: 16-bit straight-alpha RGBA PNG per frame, preview comp, `element.json`.

## Result (plate TEST_0020 f100–, start (1700,420) at 20 m → end (250,560) at 8 m)
| speed | flight | per frame | blur (shutter 0.5) | peak opacity (head-on estimate / rendered) | streak on screen |
|---|---|---|---|---|---|
| 145 km/h | 0.34 s, 8.2 frames | 1.68 m | 0.84 m | 0.087 / 0.12–0.28 | 29–206 px |
| 60 km/h | 0.83 s, 19.8 frames | 0.70 m | 0.35 m | 0.21 / 0.43–0.56 | 22–54 px |
- Rendered opacity is higher than the "across the frame" estimate (d / blur length) because this
  path also comes toward the camera, so less of the motion shows on screen. Both follow from the
  same physics; nothing was tuned by eye.
- Look: at 145 km/h the ball is a faint streak (as in broadcast footage); at 60 km/h a short
  streak with helical seam marks from spin + travel.

## Known gaps / next
- Too dark against the bright overcast sky: lighting uses the plate median as ambient; use the
  sky/environment level instead, or the normals/relighting work.
- FOV and distances are guesses here; take them from camera metadata or MoGe depth.
- No shadow, no depth of field, no occlusion by foreground (needs a NOVA Layer matte).
- Validation against a real reference clip (size, streak length, opacity) when one is available.
- Belongs in NOVA Comp as a part (like the muzzle flash); prototype kept here for the record.

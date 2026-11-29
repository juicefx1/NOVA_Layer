"""Flying-ball element (prototype): physically sized, timed and motion-blurred baseball as a
straight-alpha RGBA sequence plus a preview comp, from a clean plate and a few numbers.

Geometry: pinhole camera (horizontal FOV), start/end given as screen points + distances (m).
Ball: 7.3 cm diameter, speed (km/h), gravity, backspin (rpm). Each output frame integrates
`samples` positions over the shutter (fraction of a frame, centred on the frame time), so blur
length and opacity follow from speed and shutter, not from a guess. Grain: noise with the
plate's own measured grain level, weighted by alpha.
"""
import argparse, json, math, subprocess
from pathlib import Path
import numpy as np
from PIL import Image

def parse_pt(s): x, y = s.split(","); return float(x), float(y)

def seam(nx, ny, nz):
    # baseball seam: a closed curve on the sphere (two lobes), approximated by the classic
    # parametric curve; distance to it via the angle to sampled curve points (coarse, fine for blur)
    t = np.linspace(0, 2*np.pi, 160, endpoint=False)
    a, b = 0.4, 1.0  # lobe shape
    cx = (b*np.cos(t) + a*np.cos(3*t)); cy = (b*np.sin(t) - a*np.sin(3*t)); cz = 2*np.sqrt(a*b)*np.sin(2*t)
    c = np.stack([cx, cy, cz], 1); c /= np.linalg.norm(c, axis=1, keepdims=True)
    n = np.stack([nx, ny, nz], -1)
    d = np.max(n @ c.T, axis=-1)  # cos of angle to nearest seam point
    return np.clip((d - 0.985) / 0.012, 0, 1)  # stitched band

def rot(axis, ang):
    axis = np.asarray(axis, float); axis /= np.linalg.norm(axis); x, y, z = axis
    c, s = math.cos(ang), math.sin(ang); C = 1 - c
    return np.array([[c+x*x*C, x*y*C-z*s, x*z*C+y*s], [y*x*C+z*s, c+y*y*C, y*z*C-x*s], [z*x*C-y*s, z*y*C+x*s, c+z*z*C]])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plate", type=Path, required=True); ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=2997/125); ap.add_argument("--shutter", type=float, default=0.5)
    ap.add_argument("--hfov", type=float, default=40.0, help="horizontal field of view, degrees")
    ap.add_argument("--start", default="1700,420"); ap.add_argument("--start-dist", type=float, default=20.0)
    ap.add_argument("--end", default="250,560"); ap.add_argument("--end-dist", type=float, default=8.0)
    ap.add_argument("--speed", type=float, default=145.0, help="km/h"); ap.add_argument("--rpm", type=float, default=2200)
    ap.add_argument("--diameter", type=float, default=0.073); ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--lead", type=int, default=3, help="plate frames before the ball enters")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True); (a.out / "rgba").mkdir(exist_ok=True); (a.out / "comp").mkdir(exist_ok=True)
    # plate frames
    tmp = a.out / "plate"; tmp.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(a.plate), "-vf", f"select=gte(n\\,{a.first})", "-vsync", "0",
                    "-frames:v", "40", str(tmp / "p_%04d.png")], check=True)
    plates = sorted(tmp.glob("p_*.png")); W, H = Image.open(plates[0]).size
    f = (W / 2) / math.tan(math.radians(a.hfov) / 2); cx0, cy0 = W / 2, H / 2
    def unproject(p, d):
        ray = np.array([(p[0]-cx0)/f, (p[1]-cy0)/f, 1.0]); ray /= np.linalg.norm(ray); return ray * d
    P0, P1 = unproject(parse_pt(a.start), a.start_dist), unproject(parse_pt(a.end), a.end_dist)
    v = a.speed / 3.6; L = float(np.linalg.norm(P1 - P0)); T = L / v
    g = np.array([0, 9.81, 0])  # image y points down
    # launch velocity so that the ball reaches P1 at time T under gravity
    v0 = (P1 - P0 - 0.5 * g * T * T) / T
    spin_axis = np.cross(v0, [0, -1, 0]); omega = a.rpm / 60 * 2 * np.pi  # backspin
    R = a.diameter / 2
    # plate grain level: std of high-pass in a flat region (lowest-variance 64px tiles)
    pl = np.asarray(Image.open(plates[0]).convert("RGB"), np.float32) / 255
    hp = pl - np.asarray(Image.fromarray((pl * 255).astype(np.uint8)).filter(__import__("PIL.ImageFilter", fromlist=["x"]).GaussianBlur(2)), np.float32) / 255
    tiles = [hp[y:y+64, x:x+64].std() for y in range(0, H-64, 64) for x in range(0, W-64, 64)]
    grain = float(np.percentile(tiles, 20))
    light = np.array([-0.4, -0.7, -0.6]); light /= np.linalg.norm(light)
    base = np.array([0.86, 0.84, 0.80]); stitch = np.array([0.65, 0.12, 0.10])
    ambient = float(np.median(pl)) * 0.9  # overcast fill from the plate's mid level
    nframes = int(math.ceil(T * a.fps)) + 2 * a.lead
    rng = np.random.default_rng(0); stats = []
    for i in range(min(nframes, len(plates))):
        tf = (i - a.lead) / a.fps
        acc_rgb = np.zeros((H, W, 3), np.float32); acc_a = np.zeros((H, W), np.float32)
        # adaptive sub-samples: at most 0.5 px of screen travel between samples
        def scr(t):
            P = P0 + v0 * t + 0.5 * g * t * t; return np.array([f * P[0] / P[2], f * P[1] / P[2]])
        ta, tb = tf - a.shutter / a.fps / 2, tf + a.shutter / a.fps / 2
        n_s = max(a.samples, int(np.ceil(np.linalg.norm(scr(tb) - scr(ta)) / 0.5)))
        for s in range(n_s):
            t = tf + a.shutter / a.fps * ((s + 0.5) / n_s - 0.5)
            if t < 0 or t > T: continue
            P = P0 + v0 * t + 0.5 * g * t * t
            u, w_ = f * P[0] / P[2] + cx0, f * P[1] / P[2] + cy0; r = f * R / P[2]
            x0, x1 = int(max(0, u - r - 2)), int(min(W, u + r + 3)); y0, y1 = int(max(0, w_ - r - 2)), int(min(H, w_ + r + 3))
            if x1 <= x0 or y1 <= y0: continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dx, dy = (xx + 0.5 - u) / r, (yy + 0.5 - w_) / r; d2 = dx*dx + dy*dy
            cov = np.clip((1 - np.sqrt(d2)) * r + 0.5, 0, 1)  # anti-aliased disc coverage
            nz = -np.sqrt(np.clip(1 - d2, 0, 1)); n = np.stack([dx, dy, nz], -1)
            Rm = rot(spin_axis, omega * t); nb = n @ Rm  # body-frame normal (spinning texture)
            m = seam(nb[..., 0], nb[..., 1], nb[..., 2])[..., None]
            alb = base * (1 - m) + stitch * m
            shade = ambient + (1 - ambient) * np.clip(-(n @ light), 0, 1)[..., None] * 0.8
            col = np.clip(alb * shade, 0, 1)
            acc_rgb[y0:y1, x0:x1] += col * cov[..., None]; acc_a[y0:y1, x0:x1] += cov
        alpha = acc_a / n_s; prem = acc_rgb / n_s
        rgb = np.where(alpha[..., None] > 1e-4, prem / np.maximum(alpha[..., None], 1e-4), 0)  # straight colour
        if alpha.max() > 0:
            rgb = np.clip(rgb + rng.normal(0, grain, rgb.shape).astype(np.float32) * (alpha[..., None] > 0), 0, 1)
        import cv2  # 16-bit RGBA PNG (straight alpha)
        cv2.imwrite(str(a.out / "rgba" / f"ball_{a.first+i:04d}.png"), np.round(np.dstack([rgb[..., ::-1], alpha]) * 65535).astype(np.uint16))
        bg = np.asarray(Image.open(plates[i]).convert("RGB"), np.float32) / 255
        comp = rgb * alpha[..., None] + bg * (1 - alpha[..., None])
        Image.fromarray(np.round(comp * 255).astype(np.uint8)).save(a.out / "comp" / f"comp_{a.first+i:04d}.png")
        ys, xs = np.nonzero(alpha > 0.005)
        stats.append({"frame": a.first + i, "peak_alpha": round(float(alpha.max()), 3),
                      "streak_px": round(float(np.hypot(np.ptp(xs), np.ptp(ys))), 1) if len(xs) else 0})
    meta = {"speed_mps": round(v, 2), "path_m": round(L, 2), "flight_s": round(T, 3), "flight_frames": round(T * a.fps, 1),
            "move_per_frame_m": round(v / a.fps, 3), "blur_length_m": round(v / a.fps * a.shutter, 3),
            "expected_peak_opacity": round(min(1, a.diameter / (v / a.fps * a.shutter)), 3),
            "focal_px": round(f, 1), "grain_std": round(grain, 4), "frames": stats}
    (a.out / "element.json").write_text(json.dumps(meta, indent=2)); print(json.dumps({k: v for k, v in meta.items() if k != "frames"}))
    print([ (s["frame"], s["peak_alpha"], s["streak_px"]) for s in stats ])
main()

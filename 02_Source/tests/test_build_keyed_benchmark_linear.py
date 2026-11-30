"""LogC3 helpers and the EXR<->movie colour map used by tools/build_keyed_benchmark.py --linear."""

import importlib.util
from pathlib import Path

import numpy as np

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "build_keyed_benchmark.py"
_spec = importlib.util.spec_from_file_location("build_keyed_benchmark", _TOOL)
assert _spec is not None and _spec.loader is not None
kb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kb)


def test_logc3_round_trip_and_black_level() -> None:
    linear = np.array([0.0, 0.005, 0.18, 1.0, 4.0], np.float32)
    encoded = kb.linear_to_logc3(linear)
    assert abs(float(encoded[0]) - 0.0928) < 1e-3  # LogC3 black
    assert abs(float(encoded[2]) - 0.391) < 2e-3  # 18% grey
    np.testing.assert_allclose(kb.logc3_to_linear(encoded), linear, rtol=1e-3, atol=1e-5)


def test_colour_map_recovers_a_smooth_transform() -> None:
    rng = np.random.default_rng(0)
    exr = rng.uniform(0.08, 0.5, (64, 64, 3)).astype(np.float32)
    movie = (1.3 * exr + 0.1 * exr**2 + 0.05).astype(np.float32)
    cmap = kb.ColourMap([exr], [movie])
    assert cmap.residual < 1e-4
    np.testing.assert_allclose(cmap.exr_to_movie(exr), movie, atol=1e-3)
    np.testing.assert_allclose(cmap.movie_to_exr(movie), exr, atol=2e-3)


def test_despill_along_screen_removes_a_teal_cast_but_keeps_red() -> None:
    teal = np.array([0.05, 0.30, 0.45], np.float32)  # screen lifts G and B above R
    clean = np.broadcast_to(teal, (1, 3, 3)).copy()
    hair = np.array([0.04, 0.03, 0.03], np.float32)
    spilled = hair + 0.5 * teal  # dark hair carrying screen light
    red = np.array([0.40, 0.08, 0.06], np.float32)
    fg = np.stack([spilled, red, hair])[None]
    out = kb.despill_along_screen(fg, clean, np.ones((1, 3), np.float32))
    # subtracted until the first screen channel meets red: the cast is gone (was +0.19 blue)
    assert float(out[0, 0, 1:].max() - out[0, 0, 0]) < 0.01
    np.testing.assert_allclose(out[0, 0], hair, atol=0.02)
    np.testing.assert_allclose(out[0, 1], red)  # not lifted towards the screen: untouched
    np.testing.assert_allclose(out[0, 2], hair, atol=1e-6)

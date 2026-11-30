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

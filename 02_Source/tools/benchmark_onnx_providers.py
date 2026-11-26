"""Compare ONNX Runtime execution providers for a NOVA matting model.

Run on the machine that will render, for example on Apple Silicon:

    python tools/benchmark_onnx_providers.py ~/.nova_layer/models/matting/model.onnx

For each available provider (CPU, CoreML, CUDA) the same fixed input is run several
times. The report shows mean latency and the maximum difference from CPU output. A
provider is recommended only when it matches CPU within the tolerance *and* is faster
than CPU (CoreML can be slower: on an M1 Pro the Swin-L HR-2K model at 1280 split into
54 CoreML partitions and ran 52.6 s vs 18.3 s on CPU). Enable it for renders with
NOVA_ONNX_PROVIDER=coreml (or cuda).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nova_layer.object_workflow.adapters.neural_matting import (  # noqa: E402
    MattingBackendError,
    select_onnx_providers,
)

CHOICES = {"cpu": "CPUExecutionProvider", "coreml": "CoreMLExecutionProvider",
           "cuda": "CUDAExecutionProvider"}


def _sample(session, seed: int):
    import numpy as np

    meta = session.get_inputs()[0]
    shape = [dim if isinstance(dim, int) and dim > 0 else 512 for dim in meta.shape]
    data = np.random.default_rng(seed).random(shape, dtype=np.float32)
    if shape[1] == 4:  # RGB + trimap contract: mostly known, some unknown
        data[:, 3] = np.round(data[:, 3] * 2) / 2
    return meta.name, data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tolerance", type=float, default=2e-3,
                        help="Maximum alpha difference from CPU to recommend a provider")
    parser.add_argument("--json", type=Path, help="Also write the report as JSON")
    args = parser.parse_args()

    import numpy as np
    import onnxruntime as ort

    available = list(ort.get_available_providers())
    results = []
    reference = None
    cpu_mean: float | None = None
    for choice, name in CHOICES.items():
        if name not in available:
            results.append({"provider": choice, "status": "not available"})
            continue
        try:
            providers = select_onnx_providers(available, choice)
            started = time.perf_counter()
            session = ort.InferenceSession(str(args.model), providers=providers)
            load_s = time.perf_counter() - started
        except (MattingBackendError, Exception) as exc:  # noqa: BLE001
            results.append({"provider": choice, "status": f"failed: {exc}"})
            continue
        input_name, data = _sample(session, seed=7)
        session.run(None, {input_name: data})  # warm-up (CoreML compiles here)
        timings = []
        for _ in range(max(1, args.runs)):
            started = time.perf_counter()
            output = session.run(None, {input_name: data})[0]
            timings.append(time.perf_counter() - started)
        mean_s = sum(timings) / len(timings)
        if choice == "cpu":
            reference = output
            cpu_mean = mean_s
        difference = None if reference is None else float(np.abs(output - reference).max())
        results.append({
            "provider": choice, "status": "ok", "active": session.get_providers()[0],
            "load_s": round(load_s, 2), "mean_s": round(mean_s, 3),
            "max_diff_vs_cpu": difference,
            "speedup_vs_cpu": None if cpu_mean is None else round(cpu_mean / mean_s, 2),
            "recommended": choice != "cpu" and difference is not None
            and difference <= args.tolerance and cpu_mean is not None and mean_s < cpu_mean,
        })
    print(f"Model: {args.model.name}  onnxruntime {ort.__version__}")
    print(f"{'provider':<8} {'status':<14} {'mean s':>8} {'vs CPU':>7} {'max diff vs CPU':>16}"
          "  recommend")
    for item in results:
        if item["status"] != "ok":
            print(f"{item['provider']:<8} {item['status']}")
            continue
        diff = item["max_diff_vs_cpu"]
        speed = item.get("speedup_vs_cpu")
        print(f"{item['provider']:<8} {item['active'][:14]:<14} {item['mean_s']:>8.3f} "
              f"{'' if speed is None else f'{speed:.2f}x':>7} "
              f"{'n/a' if diff is None else f'{diff:.2e}':>16}  "
              f"{'yes' if item['recommended'] else '-'}")
    if args.json:
        args.json.write_text(json.dumps({"model": str(args.model), "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Compare PyTorch, ONNX and INT8 speed, memory and model size on this CPU.

Each setup runs in its own process, so memory use and thread settings stay separate.
Only validation data is used. Close other programs first for more reliable results.

Run from the project root:
    python -m training.benchmark
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import psutil

THREADS = (1, 2, 4)
WARMUP = 3
BATCH = 32
INT8_RECOGNISER = Path("outputs/benchmark/recogniser.int8.onnx")


def peak_memory_mb() -> float:
    memory = psutil.Process().memory_info()
    peak = getattr(memory, "peak_wset", None)  # Windows only
    if peak is None:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024  # Linux reports KiB, while macOS reports bytes
    return round(peak / 1024**2, 1)


def measure(run: Callable[[int], object], count: int) -> dict[str, float]:
    for index in range(WARMUP):
        run(index % count)
    seconds = []
    for index in range(count):
        started = time.perf_counter()
        run(index)
        seconds.append(time.perf_counter() - started)
    return {
        "samples": count,
        "p50_ms": round(1000 * float(np.percentile(seconds, 50)), 1),
        "p95_ms": round(1000 * float(np.percentile(seconds, 95)), 1),
        "mean_ms": round(1000 * float(np.mean(seconds)), 1),
        "per_second": round(len(seconds) / sum(seconds), 2),
    }


def page_images(count: int) -> list[np.ndarray]:
    from training.data.cord import load_pages

    return [page.image for page in itertools.islice(load_pages("val"), count)]


def worker(part: str, backend: str, threads: int, samples: int) -> dict:
    """Measure one setup. Runs in a separate process."""
    from textrecognizer.config import EngineSettings, load_model_config
    from textrecognizer.preprocessing import to_model_input
    from textrecognizer.runtime import create_session

    detector, recogniser = load_model_config(Path("models"))
    if part == "engine":
        from textrecognizer import OCREngine

        # Import the engine before loading any data, so memory use is easier to explain.
        started = time.perf_counter()
        engine = OCREngine.from_pretrained("models", EngineSettings(threads=threads))
        load_seconds = time.perf_counter() - started
        images = page_images(samples)
        result = measure(lambda i: engine.process(images[i]), len(images))
        return result | _summary(load_seconds)

    if part == "detector":
        config, images, batch = detector, page_images(samples), 1
    else:
        from training.data.crops import load_cord

        config, batch = recogniser, BATCH
        images = [crop.image for crop in load_cord("val")[: samples * BATCH]]
    inputs = [
        np.stack(
            [
                to_model_input(
                    image,
                    config.input_size,
                    config.mean,
                    config.std,
                    symmetric_padding=part == "detector",
                )
                for image in images[start : start + batch]
            ]
        )
        for start in range(0, len(images) - batch + 1, batch)
    ]

    started = time.perf_counter()
    if backend == "pytorch":
        import torch

        from training.export_onnx import (
            DetectorForExport,
            RecogniserForExport,
            load_detector,
            load_recogniser,
        )

        torch.set_num_threads(threads)
        if part == "detector":
            model = DetectorForExport(load_detector(reparameterised=True)).eval()
        else:
            # Use the pretrained weights. Fine-tuning changes values, not the model size
            # or the amount of work, so this is still a fair speed comparison.
            model = RecogniserForExport(load_recogniser()).eval()

        def infer(pixels: np.ndarray) -> object:
            with torch.inference_mode():
                return model(torch.from_numpy(pixels))

    else:
        path = INT8_RECOGNISER if backend == "onnx_int8" else config.path
        session = create_session(path, threads)

        def infer(pixels: np.ndarray) -> object:
            return session.run(None, {"pixels": pixels})

    load_seconds = time.perf_counter() - started
    return measure(lambda i: infer(inputs[i]), len(inputs)) | _summary(load_seconds)


def _summary(load_seconds: float) -> dict[str, float]:
    return {"load_seconds": round(load_seconds, 2), "peak_memory_mb": peak_memory_mb()}


def run_worker(part: str, backend: str, threads: int, samples: int) -> dict:
    command = [
        sys.executable, "-m", "training.benchmark", "--worker",
        part, backend, str(threads), "--samples", str(samples),
    ]
    output = subprocess.run(command, capture_output=True, text=True, check=False)
    if output.returncode:
        raise RuntimeError(f"{part}/{backend}/{threads} failed:\n{output.stderr[-2000:]}")
    result = json.loads(output.stdout.strip().splitlines()[-1])
    entry = {"part": part, "backend": backend, "threads": threads, **result}
    print(entry, flush=True)
    return entry


def make_int8_recogniser() -> None:
    """Create a dynamic INT8 recogniser, which needs no calibration data."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    from textrecognizer.config import load_model_config

    _, config = load_model_config(Path("models"))
    INT8_RECOGNISER.parent.mkdir(parents=True, exist_ok=True)
    # Only these layers are changed. Dynamic INT8 convolutions are often slower on CPUs.
    quantize_dynamic(
        config.path,
        INT8_RECOGNISER,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["LSTM", "MatMul", "Gemm"],
    )


def compare_int8_accuracy() -> dict:
    """Score both recognisers on all validation word crops."""
    from dataclasses import replace

    from textrecognizer.config import load_model_config
    from textrecognizer.recognition import OnnxTextRecogniser
    from training.evaluate import evaluation_sets, score

    _, config = load_model_config(Path("models"))
    sets = evaluation_sets("val")
    keys = ("exact_match", "exact_match_ignore_case_and_punctuation", "amount_exact_match")
    results = {}
    for name, path in (("onnx_fp32", config.path), ("onnx_int8", INT8_RECOGNISER)):
        recogniser = OnnxTextRecogniser(replace(config, path=path))
        results[name] = {}
        for dataset, crops in sets.items():
            metrics = score(recogniser, crops)
            results[name][dataset] = {key: metrics[key] for key in keys}
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--worker", nargs=3, metavar=("PART", "BACKEND", "THREADS"))
    args = parser.parse_args()
    if args.worker:
        part, backend, threads = args.worker
        print(json.dumps(worker(part, backend, int(threads), args.samples)))
        return

    import cv2
    import onnxruntime
    import torch

    make_int8_recogniser()
    results = []
    for threads in THREADS:
        for backend in ("pytorch", "onnx"):
            results.append(run_worker("detector", backend, threads, args.samples))
        for backend in ("pytorch", "onnx", "onnx_int8"):
            results.append(run_worker("recogniser", backend, threads, args.samples))
        results.append(run_worker("engine", "onnx", threads, args.samples))

    models = Path("models")
    report = {
        "cpu": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": os.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "system": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            "torch": torch.__version__,
            "onnxruntime": onnxruntime.__version__,
            "opencv": cv2.__version__,
        },
        "notes": [
            f"{WARMUP} warm-up runs are not counted.",
            "Detector: one 1024 x 1024 input. Model time only.",
            f"Recogniser: batches of {BATCH} crops. Model time only.",
            "Engine: one full page, including reading, redaction and repeat checks.",
            "Peak memory is for the whole process, including libraries and test data.",
            "PyTorch load time includes importing PyTorch and docTR.",
        ],
        "model_size_mb": {
            path.name: round(path.stat().st_size / 1e6, 1)
            for path in (
                models / "detector.onnx",
                models / "recogniser.onnx",
                INT8_RECOGNISER,
            )
        },
        "int8_accuracy_on_validation": compare_int8_accuracy(),
        "results": results,
    }
    Path("reports/benchmark.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()

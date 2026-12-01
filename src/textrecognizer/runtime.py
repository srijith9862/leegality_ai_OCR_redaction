"""Create ONNX Runtime sessions for CPU."""

from __future__ import annotations

import os
from pathlib import Path

import onnxruntime as ort

from .types import ModelError


def default_threads() -> int:
    """Use up to 4 threads, the fastest of the 1, 2 and 4-thread settings tested."""
    return min(4, os.cpu_count() or 1)


def create_session(path: Path, threads: int | None = None) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = default_threads() if threads is None else threads
    options.inter_op_num_threads = 1
    try:
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    except Exception as error:  # ONNX Runtime raises several error types
        raise ModelError(f"could not load model: {path.name}") from error

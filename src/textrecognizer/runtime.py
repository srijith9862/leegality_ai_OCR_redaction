"""Create ONNX Runtime sessions for CPU."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path

import onnxruntime as ort

from .types import ModelError


def default_threads() -> int:
    """Use up to 4 threads, the fastest of the 1, 2 and 4-thread settings tested."""
    return min(4, os.cpu_count() or 1)


def create_session(
    path: Path,
    threads: int | None = None,
    sha256: str | None = None,
    idle_spinning: bool = True,
) -> ort.InferenceSession:
    """Load a model on the CPU.

    If ``sha256`` is given, the bytes that are loaded are the bytes that are checked,
    so the file cannot change in between. ``idle_spinning=False`` stops worker threads
    from busy-waiting between runs, which saves CPU in a mostly idle service.
    """
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = default_threads() if threads is None else threads
    options.inter_op_num_threads = 1
    if not idle_spinning:
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ModelError(f"could not read model file {path}: {error.strerror or error}") from error
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ModelError(f"{path.name} does not match its checksum in config.json")
    try:
        return ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    except Exception as error:  # ONNX Runtime raises several error types
        raise ModelError(f"could not load model: {path.name}") from error


def check_model_shapes(
    session: ort.InferenceSession,
    name: str,
    input_size: Sequence[int],
    output_classes: int | None = None,
) -> None:
    """Check that a model matches its settings, so a mismatch fails clearly at load."""
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ModelError(f"{name} must have one input and one output")
    shape = inputs[0].shape
    # The batch size can vary. Other sizes must be fixed, or match config.json.
    expected = [3, *input_size]
    actual = shape[1:] if len(shape) == 4 else None
    if actual is None or any(
        isinstance(size, int) and size != want
        for size, want in zip(actual, expected, strict=True)
    ):
        raise ModelError(f"{name} expects input {shape}, but config.json says {expected}")
    if output_classes is not None:
        classes = outputs[0].shape[-1]
        if isinstance(classes, int) and classes != output_classes:
            raise ModelError(
                f"{name} has {classes} output classes, but its character set and "
                f"CTC blank need {output_classes}"
            )

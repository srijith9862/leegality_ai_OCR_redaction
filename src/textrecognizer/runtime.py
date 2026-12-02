"""Create ONNX Runtime sessions."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import onnxruntime as ort

from .types import ModelError

CPU = "CPUExecutionProvider"


def default_threads() -> int:
    """Use up to 4 threads, the fastest of the 1, 2 and 4-thread settings tested."""
    return min(4, os.cpu_count() or 1)


@dataclass(frozen=True)
class RuntimeOptions:
    """How ONNX Runtime runs the models. None of these change the results' meaning.

    * ``threads``: None uses up to 4.
    * ``idle_spinning=False`` stops worker threads busy-waiting between runs, which
      saves CPU in a mostly idle service.
    * ``memory_arena=False`` lowered peak memory by about 40% on validation pages,
      but can be slower.
    * ``providers``: ONNX Runtime execution providers, tried in order. The CPU provider
      is always added last as a fallback. Other providers, such as
      ``OpenVINOExecutionProvider``, need their own ONNX Runtime package and can give
      slightly different numbers.
    """

    threads: int | None = None
    idle_spinning: bool = True
    memory_arena: bool = True
    providers: tuple[str, ...] = (CPU,)

    def __post_init__(self) -> None:
        if self.threads is not None and self.threads < 1:
            raise ValueError("threads must be at least 1")
        if not self.providers:
            raise ValueError("at least one execution provider is needed")


def create_session(
    path: Path, sha256: str | None = None, options: RuntimeOptions | None = None
) -> ort.InferenceSession:
    """Load a model. The file is read once.

    If ``sha256`` is given, the bytes that are loaded are the bytes that are checked,
    so the file cannot change in between.
    """
    options = options or RuntimeOptions()
    missing = [name for name in options.providers if name not in ort.get_available_providers()]
    if missing:
        raise ModelError(
            f"ONNX Runtime provider not available: {', '.join(missing)}. "
            f"Available: {', '.join(ort.get_available_providers())}"
        )
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session_options.intra_op_num_threads = (
        default_threads() if options.threads is None else options.threads
    )
    session_options.inter_op_num_threads = 1
    session_options.enable_cpu_mem_arena = options.memory_arena
    if not options.idle_spinning:
        session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ModelError(f"could not read model file {path}: {error.strerror or error}") from error
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ModelError(f"{path.name} does not match its checksum in config.json")
    providers = list(dict.fromkeys([*options.providers, CPU]))
    try:
        return ort.InferenceSession(data, session_options, providers=providers)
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

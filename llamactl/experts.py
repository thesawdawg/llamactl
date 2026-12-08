"""Read and summarize scheduler traces from the experimental MoE build."""

import os
import subprocess
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory
from typing import TextIO

_HEADER = Struct("<4sII")
_MAX_CELLS = 1_000_000
CALIBRATION_PROMPT = (
    "Explain how a mixture-of-experts model routes tokens and how routing affects memory placement."
)


class ExpertTraceError(ValueError):
    """A trace cannot be interpreted as a completed LMT1 capture."""


def read_trace(path: Path) -> tuple[tuple[int, ...], ...]:
    """Read per-layer expert counts from a bounded little-endian trace.

    Args:
        path: Path to the trace emitted by the instrumented llama.cpp build.

    Returns:
        One row of selection counts per layer, including zero-count rows.

    Raises:
        ExpertTraceError: The format, size, or count data is invalid.
        OSError: The file could not be read.
    """
    with path.open("rb") as source:
        header = source.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise ExpertTraceError("missing or truncated LMT1 header")
        magic, layers, experts = _HEADER.unpack(header)
        if magic != b"LMT1":
            raise ExpertTraceError("unsupported format (expected LMT1)")
        if not layers or not experts or layers * experts > _MAX_CELLS:
            raise ExpertTraceError("invalid layer or expert dimensions")
        row = Struct(f"<{experts}Q")
        size = layers * row.size
        data = source.read(size + 1)
        if len(data) != size:
            raise ExpertTraceError("file size does not match the trace dimensions")
    counts = tuple(row.iter_unpack(data))
    if not any(any(layer) for layer in counts):
        raise ExpertTraceError("no expert selections recorded")
    return counts


def write_report(path: Path, out: TextIO) -> None:
    """Print per-layer counts and observed expert coverage, not a placement ranking.

    Args:
        path: Trace file to read.
        out: Destination for the report.

    Raises:
        ExpertTraceError: The trace is invalid.
        OSError: Input or output failed.
    """
    counts = read_trace(path)
    out.write(f"{'Layer':>5}  {'Selections':>12}  Observed experts\n")
    for layer, row in enumerate(counts):
        observed = sum(count > 0 for count in row)
        out.write(f"{layer:>5}  {sum(row):>12}  {observed}/{len(row)}\n")


def capture_trace(
    binary: Path, model: Path, output: Path, *, prompt: str = CALIBRATION_PROMPT,
    tokens: int = 64, context: int = 512, cpu_moe: int | None = None,
) -> None:
    """Run an explicit standalone binary and publish a validated trace without overwriting.

    Args:
        binary: Instrumented llama-cli executable.
        model: GGUF path (first shard for split models).
        output: New trace file in an existing directory.
        prompt: Single calibration prompt.
        tokens: Number of generated tokens.
        context: Context window in tokens.
        cpu_moe: Number of leading expert layers on CPU; None places all experts on CPU.

    Raises:
        ExpertTraceError: Invalid settings, inference failure, timeout, or invalid capture.
        OSError: Input or output could not be accessed.
    """
    if not 0 < tokens < context or (cpu_moe is not None and cpu_moe < 0):
        raise ExpertTraceError("require 0 < tokens < context and nonnegative CPU MoE layers")
    if not binary.is_file() or not model.is_file():
        raise ExpertTraceError("instrumented binary and GGUF must both be existing files")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    placement = ["--n-cpu-moe", str(cpu_moe)] if cpu_moe is not None else ["-ot", "exps=CPU"]
    argv = [str(binary.resolve()), "-m", str(model.resolve()), "-p", prompt,
            "-n", str(tokens), "-c", str(context), "--temp", "0", "-s", "0",
            "-ngl", "99", "--single-turn", "--ignore-eos", *placement]
    with TemporaryDirectory(prefix=".expert-trace-", dir=output.parent) as directory:
        trace = Path(directory) / "trace.bin"
        try:
            result = subprocess.run(argv, env={**os.environ, "LLAMA_MOE_TRACE": str(trace.resolve())},
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=600)
        except subprocess.TimeoutExpired as exc:
            raise ExpertTraceError("instrumented inference timed out after 600 seconds") from exc
        if result.returncode:
            raise ExpertTraceError(f"instrumented inference exited with status {result.returncode}")
        if not trace.is_file():
            raise ExpertTraceError("no capture produced; check that the binary supports LLAMA_MOE_TRACE")
        read_trace(trace)
        # Same filesystem; link publishes the complete file and never replaces an existing path.
        output.hardlink_to(trace)

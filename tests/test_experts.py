"""Offline MoE report tests using synthetic LMT1 traces."""

import struct
import subprocess
from pathlib import Path

import pytest

from llamactl.cli import main


def test_expert_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Summarize selections and observed expert coverage without config access."""
    path = tmp_path / "trace.bin"
    path.write_bytes(struct.pack("<4sII6Q", b"LMT1", 2, 3, 2, 0, 4, 3, 3, 3))

    assert main(["experts", "report", str(path)]) == 0
    rows = capsys.readouterr().out.splitlines()
    assert rows[1].split() == ["0", "6", "2/3"]
    assert rows[2].split() == ["1", "9", "3/3"]


@pytest.mark.parametrize("data", [
    b"",
    struct.pack("<4sII", b"LMT2", 1, 1),
    struct.pack("<4sIIQ", b"LMT1", 0, 1, 1),
    struct.pack("<4sII", b"LMT1", 1, 1),
    struct.pack("<4sIIQ", b"LMT1", 1, 1, 0),
    struct.pack("<4sIIQ", b"LMT1", 1, 1, 1) + b"x",
])
def test_expert_report_rejects_invalid_trace(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], data: bytes,
) -> None:
    """Reject incomplete, unsupported, empty, and overlong trace files."""
    path = tmp_path / "trace.bin"
    path.write_bytes(data)

    assert main(["experts", "report", str(path)]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "trace" in output.err


@pytest.mark.parametrize("returncode", [0, 7])
def test_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int) -> None:
    """Publish a valid capture only after the isolated child succeeds."""
    binary = tmp_path / "llama-cli"
    model = tmp_path / "model.gguf"
    output = tmp_path / "out.bin"
    binary.touch()
    model.touch()
    payload = struct.pack("<4sIIQ", b"LMT1", 1, 1, 9)

    def run(argv: list[str], *, env: dict[str, str], stdin: int,
            stdout: int, timeout: float) -> subprocess.CompletedProcess[str]:
        assert argv[:3] == [str(binary), "-m", str(model)]
        assert "--single-turn" in argv
        assert stdin == subprocess.DEVNULL
        Path(env["LLAMA_MOE_TRACE"]).write_bytes(payload)
        return subprocess.CompletedProcess(argv, returncode)

    monkeypatch.setattr(subprocess, "run", run)
    args = ["experts", "trace", str(model), "--binary", str(binary), "--output", str(output)]
    assert main(args) == (1 if returncode else 0)
    if returncode:
        assert not output.exists()
    else:
        assert output.read_bytes() == payload
        assert main(args) == 1
        assert output.read_bytes() == payload

"""Discover downloads only listed Hub files into the first model folder and never exposes the token."""
import json
from collections.abc import Callable
from pathlib import Path
from threading import Event

import pytest

from llamactl import hf
from llamactl.config import Config
from llamactl.hardware import Host
from llamactl.web.discover import Discover, DiscoverError

LISTED = "model-Q4_K_M.gguf"


class FakeHub:
    """The `hf` functions Discover uses, without network access."""

    def __init__(self) -> None:
        self.downloads: list[tuple[str, list[str], Path]] = []

    def load_token(self) -> str:
        return "hf_secret_token"

    def gguf_sizes(self, repo: str, token: str | None) -> dict[str, int]:
        return {LISTED: 4}

    def shard_group(self, path: str, paths: list[str]) -> list[str]:
        return hf.shard_group(path, paths)

    def download(self, repo: str, paths: list[str], dest: Path, token: str | None, cancel: Event,
                 progress: Callable[[int, int, str], None]) -> list[Path]:
        self.downloads.append((repo, paths, dest))
        dest.mkdir(parents=True, exist_ok=True)
        out = dest / Path(paths[0]).name
        out.write_bytes(b"GGUF")
        progress(4, 4, out.name)
        return [out]


def _finish(discover: Discover) -> dict:
    """Wait for the background download and return its final view."""
    assert discover._worker is not None
    discover._worker.join(5)
    job = discover.job()
    assert job is not None
    return job


def test_download_saves_only_listed_files(tmp_path: Path) -> None:
    hub = FakeHub()
    folder = tmp_path / "models"
    discover = Discover(lambda: Host(), load=lambda: Config(model_dirs=[str(folder)]), client=hub,
                        build=lambda _: "")
    with pytest.raises(DiscoverError):
        discover.download("../etc", LISTED)

    discover.download("owner/repo", "unlisted.gguf")
    assert _finish(discover)["state"] == "failed"
    assert hub.downloads == []

    discover.download("owner/repo", LISTED)
    job = _finish(discover)
    assert job["state"] == "done" and job["done"] == job["total"] == 4
    assert (folder / LISTED).read_bytes() == b"GGUF"
    status = discover.status()
    assert status["token"] is True and "hf_secret_token" not in json.dumps(status)
    assert str(folder) not in json.dumps(status)

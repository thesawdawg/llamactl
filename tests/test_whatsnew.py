"""What's new: only repos an enabled engine serves and that fit the host are listed."""
from __future__ import annotations

from fakes import make_host
from llamactl import hf, whatsnew
from llamactl.config import Config, EngineSettings

REPOS = [
    {"id": "org/fits", "pipeline_tag": "text-generation"},
    {"id": "org/image", "pipeline_tag": "text-to-image"},        # not a text engine's model
    {"id": "org/too-big", "pipeline_tag": None},
    {"id": "org/gone"},                                           # its listing fails
]
FILES = {
    "org/fits": [{"path": "a-Q8_0.gguf", "size": int(9e9), "parts": 1, "quant": "Q8_0"},
                 {"path": "a-BF16.gguf", "size": int(17e9), "parts": 1, "quant": "BF16"},
                 {"path": "mmproj-a-F16.gguf", "size": int(1e9), "parts": 1, "quant": "F16"}],
    "org/image": [{"path": "i.gguf", "size": int(1e9), "parts": 1, "quant": ""}],
    "org/too-big": [{"path": "b.gguf", "size": int(90e9), "parts": 1, "quant": ""},
                    {"path": "mmproj-b.gguf", "size": int(1e9), "parts": 1, "quant": ""}],
}


def files(repo: str, token: str | None) -> list[dict]:
    if repo not in FILES:
        raise hf.HFError("not found")
    return FILES[repo]


def test_feed_keeps_fitting_text_repos_with_the_best_file() -> None:
    sources = whatsnew.sources_for(whatsnew.enabled_engines(Config()))
    got = whatsnew.fetch(whatsnew.FEEDS[0], sources, make_host(16e9), None,
                         listing=lambda sort, token, limit, tag: REPOS, files=files)
    assert [m.id for m in got] == ["org/fits"]
    assert got[0].best.path == "a-Q8_0.gguf" and got[0].best.best and got[0].fits == 2


def test_no_feed_without_an_enabled_text_engine() -> None:
    cfg = Config(engines={"llamacpp": EngineSettings(enabled=False),
                          "sdcpp": EngineSettings()})
    assert whatsnew.sources_for(whatsnew.enabled_engines(cfg)) == []

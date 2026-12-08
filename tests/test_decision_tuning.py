"""Native decision profiles and latency search over isolated files and fake HTTP."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from conftest import MINI_KVS, gguf_blob, kv_str, kv_u32
from fakes import make_host, make_info
from llamactl import actions, intents, planner, tuner
from llamactl.config import Config, Preset, Profile
from llamactl.decision import DecisionBenchmark
from llamactl.gguf import ModelInfoCache, read_model_info
from llamactl.goals import TuningGoals, TuningPolicy
from llamactl.guidance import measurement_guidance
from llamactl.measure import Measurement, WorkloadMeasurement


def test_metadata_profiles_defaults_and_batches(tmp_path: Path) -> None:
    """Decision metadata wins over pooling, with native goals and whole-request batches.

    Args:
        tmp_path: Isolated model/config directory.

    Returns:
        None.
    """
    path = tmp_path / "clef.gguf"
    path.write_bytes(gguf_blob([*MINI_KVS, kv_str("testarch.decision.type", "clef"),
                               kv_u32("testarch.pooling_type", 1)]))
    info = read_model_info(path)
    assert info.is_decision and not info.is_embedding
    assert [i.key for i in intents.applicable(info)] == ["decision", "decision-context"]
    assert intents.resolve("chat", info).key == "decision"
    cache = ModelInfoCache(tmp_path / "cache.json")
    cache.put(info)
    assert cache.get(path).decision_type == "clef"
    cfg = Config()
    goals = actions.tuning_goals(cfg, str(path), "decision")
    assert goals.min_effective_tps == goals.min_gen_tps == 0
    assert goals.max_latency_ms == 500
    assert goals.benchmark == "full"
    assert TuningGoals.from_dict(goals.to_dict()) == goals
    plan = actions.plan_for(cfg, info, make_host(), intents.by_key["decision"])
    assert plan.profile.batch_size == plan.profile.ubatch_size == plan.ctx_per_slot
    assert plan.profile.parallel == 1 and not plan.profile.embedding
    saved = actions.store_plan(cfg, str(path), plan, save=False)
    assert saved.goals == goals
    assert Preset.from_dict(saved.to_dict()).goals == goals
    custom = replace(goals, max_latency_ms=123)
    cfg.set_preset(str(path), Preset("decision", goals=custom))
    assert actions.tuning_goals(cfg, str(path), "decision") == custom
    assert TuningGoals.for_intent("chat").max_latency_ms == 0
    snippet = actions.curl_snippet("http://localhost:8081", "clef", decision=True)
    assert "/v1/systemone" in snippet and '"questions"' in snippet and '"messages"' not in snippet
    with pytest.raises(ValueError):
        TuningGoals(max_latency_ms=float("nan"))


class DecisionHTTP:
    """Minimal native endpoint with character tokens and an injectable clock."""

    def __init__(self) -> None:
        self.now: float = 0
        self.paths: list[str] = []
        self.states: list[str] = []
        self.invalid: bool = False

    def clock(self) -> float:
        """Return the deterministic wall clock."""
        return self.now

    def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """Tokenize, decode, or answer a synthetic choice.

        Args:
            method: Expected POST method.
            path: Native endpoint.
            **kwargs: Request JSON and timeout.

        Returns:
            Fake HTTP response with exact input accounting.
        """
        assert method == "POST"
        self.paths.append(path)
        body = kwargs["json"]
        if path == "/tokenize":
            data = {"tokens": [ord(c) for c in body["content"]]}
        elif path == "/detokenize":
            data = {"content": "".join(chr(c) for c in body["tokens"])}
        else:
            assert path == "/v1/systemone"
            assert "n_predict" not in body and "temperature" not in body
            self.states.append(body["state"])
            self.now += (0.12, 0.1, 0.11)[len(self.states) % 3]
            criteria = body["questions"]["route"]["criteria"]
            data = {"usage": {"input_tokens": len(body["state"]) + 64, "output_tokens": 0},
                    "answers": {"route": {"choice": "technical", "probabilities": {
                        key: float("nan") if self.invalid else 1 / len(criteria)
                        for key in criteria}}}}
        # Serialize with the stdlib so NaN reaches the client, as a real server can send it;
        # httpx's json= refuses NaN before llamactl ever sees it.
        return httpx.Response(200, content=json.dumps(data))


def test_native_suite_has_no_generation_and_reports_actual_latency() -> None:
    """Measure real native payloads and reject malformed answer probabilities.

    Returns:
        None.
    """
    client = DecisionHTTP()
    workloads = DecisionBenchmark(client, client.clock).run(4096, TuningGoals(benchmark="full"))
    assert len(workloads) == 5 and len(client.states) == 16
    assert all(w.generated_tokens == w.cached_tokens == 0 and w.samples == 3 for w in workloads)
    assert all(w.request_s == pytest.approx(0.11) for w in workloads)
    assert workloads[-1].prompt_tokens > 3500
    assert max(w.prompt_tokens for w in workloads) <= 4096
    assert "/completion" not in client.paths
    measurement = Measurement(ok=True, workloads=workloads, benchmark_kind="decision", benchmark_level="full")
    assert Measurement.from_dict(measurement.to_dict()) == measurement
    assert "110.0 ms" in measurement_guidance(measurement)
    assert "no generated tokens" in measurement_guidance(measurement)
    assert "latency" in tuner.goal_failure(TuningGoals(min_effective_tps=0, max_latency_ms=100), measurement)
    client.invalid = True
    with pytest.raises(ValueError, match="probabilities"):
        DecisionBenchmark(client, client.clock).run(4096, TuningGoals())


@pytest.mark.parametrize("context", [2048, 32768])
def test_decision_input_expands_when_repeat_boundaries_merge(context: int) -> None:
    """Fill workloads even when isolated trailing tokens disappear at text joins.

    Args:
        context: Small or larger request context, matching the reported failures.

    Returns:
        None.
    """
    client = DecisionHTTP()

    def request(method: str, path: str, **kwargs: Any) -> httpx.Response:
        """Emulate a word tokenizer with a single trailing-space token per string.

        Args:
            method: HTTP method.
            path: Requested endpoint.
            **kwargs: Request JSON and timeout.

        Returns:
            Tokens or native decision usage with matching word counts.
        """
        body = kwargs["json"]
        if path == "/tokenize":
            client.paths.append(path)
            text = body["content"]
            return httpx.Response(200, json={"tokens": list(range(
                len(text.split()) + int(text.endswith(" "))))})
        if path == "/detokenize":
            client.paths.append(path)
            return httpx.Response(200, json={"content": "state " * len(body["tokens"])})
        response = client.request(method, path, **kwargs)
        data = response.json()
        data["usage"]["input_tokens"] = len(body["state"].split()) + 64
        return httpx.Response(200, json=data)

    transport = SimpleNamespace(request=request)
    workloads = DecisionBenchmark(transport, client.clock).run(
        context, TuningGoals(benchmark="full"))
    assert len(workloads) == 5
    assert client.paths.count("/tokenize") >= 3  # seed, underestimated repeat, expanded repeat
    assert context * 0.9 < workloads[-1].prompt_tokens <= context
    assert all(w.generated_tokens == 0 and w.samples == 3 for w in workloads)


def test_native_endpoint_errors_and_cancellation_are_actionable() -> None:
    """Refuse unsupported endpoints without falling back to text completions.

    Returns:
        None.
    """
    client = httpx.Client(transport=httpx.MockTransport(lambda request:
                         httpx.Response(501, json={"error": "not a decision model"})),
                         base_url="http://test")
    with client, pytest.raises(ValueError, match="System One HTTP 501"):
        DecisionBenchmark(client, lambda: 1).run(2048, TuningGoals())
    fake = DecisionHTTP()
    with pytest.raises(ValueError, match="cancelled"):
        DecisionBenchmark(fake, fake.clock, lambda: True).run(2048, TuningGoals())
    assert not fake.paths


def test_cpu_decision_search_obeys_latency_and_batch_permissions(tmp_path: Path) -> None:
    """Bisect a latency boundary, preserving reviewed CPU execution and fixed batches.

    Args:
        tmp_path: Isolated model directory.

    Returns:
        None.
    """
    path = tmp_path / "edge.gguf"
    path.touch()
    info = replace(make_info(str(path)), architecture="clef", decision_type="clef", ctx_train=8192)
    profiles: list[Profile] = []

    class Runner:
        """Return zero-output native measurements with context-dependent latency."""

        def measure(self, model: Path, profile: Profile, cancel: Any = None) -> Measurement:
            """Record a profile and report its synthetic latency.

            Args:
                model: Scratch model.
                profile: Trial configuration.
                cancel: Unused cancellation hook.

            Returns:
                Successful native measurement with no generated tokens.
            """
            profiles.append(profile)
            w = WorkloadMeasurement("Decision", 1000, 0, profile.ctx_size / 5000, 5000)
            return Measurement(ok=True, workloads=(w,), prompt_tps=5000, benchmark_kind="decision")

    base = Profile(cpu_only=True, ctx_size=2048, parallel=1, batch_size=2048,
                   ubatch_size=2048, top_k=17)
    goals = TuningGoals(min_effective_tps=20, max_context=4096, max_latency_ms=500)
    result = tuner.tune(intents.by_key["decision"], info, make_host(), base, Runner(),
                        goals=goals, baseline=True, max_trials=12,
                        policy=TuningPolicy(batches=True))
    assert result.ok and 2048 <= result.best.ctx_per_slot <= 2500
    assert result.measurement.gen_tps == 0
    assert "decision context" in result.message
    assert all(p.cpu_only and p.gpu_layers == "0" and p.top_k == 17 for p in profiles)
    assert all(p.batch_size == p.ubatch_size == p.ctx_size for p in profiles)
    assert result.trials[0].backend == "cpu"
    profiles.clear()
    tuner.tune(intents.by_key["decision"], info, make_host(), base, Runner(),
               goals=goals, baseline=True, max_trials=3, policy=TuningPolicy(batches=False))
    assert all(p.ubatch_size == p.batch_size == 2048 for p in profiles)

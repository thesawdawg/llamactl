"""Comparable empirical memory corrections, isolated from real hardware and model state."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from fakes import make_host, make_info
from llamactl import planner, report, tuner
from llamactl.calibration import Calibration, Trial
from llamactl.config import Profile
from llamactl.measure import Measurement
from llamactl.intents import by_key
from llamactl.views.home import hardware_text
from llamactl.screens.hardware import calibration_details


def sample(model: str = "m.gguf", ratio: float = 1.1, **changes: object) -> Trial:
    """Construct one verified synthetic GPU trial.

    Args:
        model: Synthetic model identity.
        ratio: Measured/raw estimated memory ratio.
        **changes: Explicit trial overrides.

    Returns:
        Comparable allocation evidence for the fixed test hardware/build.
    """
    return replace(Trial(model, 1, "chat", Profile(ctx_size=4096, parallel=1).to_dict(),
                         10000, "GPU", "cuda",
                         Measurement(ok=True, vram_used=round(10000 * ratio), build="b1"),
                         "testarch", hardware=make_host().calibration_key()), **changes)


def test_specificity_identity_and_workload_filters() -> None:
    """Use model, architecture and backend tiers without crossing known identities.

    Returns:
        None.
    """
    host, info = make_host(), replace(make_info("m.gguf"), file_mtime=1, architecture="testarch")
    profile = Profile(ctx_size=4096, parallel=1)
    own, family = sample(ratio=1.1), sample("family.gguf", 1.2)
    other = sample("other.gguf", 1.4, architecture="other")
    wrong_build = replace(own, measurement=replace(own.measurement, build="b2", vram_used=15000))
    decision = replace(own, intent="decision", measurement=replace(
        own.measurement, benchmark_kind="decision", vram_used=8000))
    cal = Calibration([own, family, other, wrong_build, decision,
                       replace(own, hardware="another-device"),
                       replace(own, model_size=info.size + 1)], build="b1")
    exact = cal.evidence(host, info, profile)
    assert exact.scope == "model" and exact.samples == 1 and not exact.legacy
    assert exact.factor == pytest.approx(1.1)
    family_info = replace(info, path=Path("new.gguf"))
    assert cal.evidence(host, family_info, profile).scope == "architecture"
    changed = cal.evidence(host, replace(info, file_mtime=2), profile)
    assert changed.scope == "architecture" and changed.factor == pytest.approx(1.2)
    assert cal.evidence(host, replace(family_info, architecture="unseen"), profile).scope == "backend"
    incompatible = profile.merged(cache_type_k="q8_0")
    assert cal.evidence(host, info, incompatible).scope == "backend"
    assert cal.evidence(host, replace(info, decision_type="clef"), profile).factor == 0.8


def test_balancing_legacy_and_cpu_evidence() -> None:
    """One heavily tuned model cannot dominate fallback; CPU evidence stays separate.

    Returns:
        None.
    """
    host = make_host()
    cal = Calibration([*[sample("frequent.gguf", 1.5)] * 50,
                       sample("second.gguf", 0.9), sample("third.gguf", 1.0)], build="b1")
    result = cal.evidence(host)
    assert result.factor == 1.0 and result.models == 3 and result.samples == 52
    assert cal.factor("cuda") == 1.0
    legacy = sample(hardware="", measurement=Measurement(ok=True, vram_used=12000))
    assert Calibration([legacy], build="b1").evidence(host).legacy
    verified = Calibration([legacy, sample()], build="b1").evidence(host)
    assert verified.samples == 1 and not verified.legacy
    cpu = sample(backend="cpu", verdict="CPU", hardware=host.for_cpu().calibration_key(),
                 profile=Profile(cpu_only=True, ctx_size=4096, parallel=1).to_dict(),
                 measurement=Measurement(ok=True, ram_used=13000, build="b1"))
    cal.record(cpu)
    assert cal.evidence(host, profile=Profile(cpu_only=True)).factor == 1.3
    assert cal.evidence(host).samples == 52
    assert host.calibration_key() == replace(host, ram_free=1).calibration_key()
    assert host.calibration_key() != host.for_cpu().calibration_key()


def test_component_corrections_do_not_compound_or_change_raw_history() -> None:
    """Correct logged KV/scratch independently and retain uncorrected training targets.

    Returns:
        None.
    """
    host, info = make_host(), replace(make_info("m.gguf"), file_mtime=1, architecture="testarch")
    profile = Profile(ctx_size=4096, parallel=1, flash_attn="on")
    raw = planner.estimate_budget(info, profile, host)
    used = raw.raw_total() + raw.kv_attention + raw.compute // 2
    measurement = Measurement(ok=True, vram_used=used, kv_bytes=raw.kv_attention * 2,
                              compute_bytes=raw.compute * 3 // 2, build="b1")
    trial = sample(estimated_total=raw.raw_total(), estimated_kv=raw.kv_attention,
                   estimated_compute=raw.compute, measurement=measurement, profile=profile.to_dict())
    cal = Calibration([trial], build="b1")
    corrected = planner.estimate_budget(info, profile, host, cal)
    assert corrected.scale == 1.0
    assert corrected.kv_attention == raw.kv_attention * 2
    assert corrected.compute == raw.compute * 3 // 2
    assert corrected.total() == used and corrected.weights == raw.weights
    assert corrected.raw_total() == raw.raw_total()
    intent = replace(by_key["speed"], ctx_min=4096, ctx_target=4096, ctx_max=4096)
    plan = planner.plan(intent, info, host, Profile(), calibration=cal)
    assert plan.budget.total() == corrected.total()
    assert "model," in plan.budget.calibration_note
    record = tuner.measured_trial("chat", info, host,
                                 tuner.Candidate(profile, 4096, "GPU"), measurement)
    assert record.estimated_total == raw.raw_total() and record.estimated_compute == raw.compute
    assert record.hardware == host.calibration_key() and record.model_size == info.size
    assert Trial.from_dict(record.to_dict()) == record
    legacy = trial.to_dict()
    for key in ("hardware", "model_size", "estimated_compute"):
        legacy.pop(key)
    assert Trial.from_dict(legacy).hardware == ""


def test_execution_buffer_logs_and_panel_provenance(tmp_path: Path) -> None:
    """Keep host staging/CPU buffers out of GPU corrections and expose usable counts.

    Args:
        tmp_path: Isolated allocation log directory.

    Returns:
        None.
    """
    log = tmp_path / "trial.log"
    log.write_text("llama_kv_cache: CUDA0 KV buffer size = 10.00 MiB\n"
                   "llama_kv_cache: CPU KV buffer size = 2.00 MiB\n"
                   "llama_context: CUDA0 compute buffer size = 8.00 MiB\n"
                   "llama_context: CUDA_Host compute buffer size = 1.00 MiB\n"
                   "llama_context: CPU compute buffer size = 3.00 MiB\n"
                   "llama_kv_cache: size = 12.00 MiB\n")
    assert tuner.logged_memory_buffers(log, cpu_only=False) == (10 << 20, 8 << 20)
    assert tuner.logged_memory_buffers(log, cpu_only=True) == (2 << 20, 3 << 20)
    assert tuner.logged_kv_bytes(log) == 12 << 20
    cal = Calibration([sample(), sample("failed", measurement=Measurement(ok=False)),
                       sample("hybrid", verdict="GPU+CPU")], build="b1")
    data = report.hw_data(make_host(), cal, "/tmp/fake/bin", True, "b1")
    assert data["calibration"]["cuda"]["trials"] == 1
    assert data["calibration"]["cuda"]["models"] == 1
    text = hardware_text(make_host(), cal, "/tmp/fake/bin", True, "b1").plain
    assert "Memory calibration: 1 usable candidate measurement" in text
    assert "not whole tuning runs" not in text and "Fit est" not in text
    detail = calibration_details(cal.summaries(make_host(), "b1")["cuda"]).plain
    assert "1 usable candidate measurement from 1 model revision" in detail
    assert "×1.10" in detail and "Limited evidence" in detail

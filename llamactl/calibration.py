"""Measured tuning results and the estimate correction factor derived from them.

``tuning.json`` holds raw estimates, measured allocations and execution identity per trial.
Comparable model evidence takes precedence over architecture and balanced backend fallbacks.
CPU, GPU and workload groups stay separate; legacy evidence remains explicitly unverified.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .config import CONFIG_DIR, Preset
from .config import Profile
from .command import extra_args_items
from .gguf import ModelInfo
from .hardware import Host
from .measure import Measurement

TUNING_FILE = CONFIG_DIR / "tuning.json"
FACTOR_MIN = 0.8
FACTOR_MAX = 1.5
GPU_VERDICT = "GPU"    # plan verdict of a trial that kept the whole model on the GPU
TUNING_VERSION = 1
TUNED = "tuned"        # Preset.source of a measured preset


@dataclass(frozen=True)
class Trial:
    """One measured launch, as stored in tuning.json.

    Attributes:
        model: Model file path.
        mtime: Model file modification time when measured.
        intent: Intent key the profile was planned for.
        profile: The profile that was launched, as a plain dict.
        estimated_total: Planner's uncalibrated total estimate in bytes (``Budget.raw_total()``,
            never the calibrated total, so the factor cannot compound).
        verdict: Plan verdict at launch ("GPU", "GPU+CPU", "CPU", "NO").
        backend: Backend of the first device ("cuda", "vulkan", "metal", ...).
        measurement: What the launch showed.
        architecture: GGUF architecture, empty for legacy trials.
        estimated_kv: Uncalibrated attention-cache estimate for comparison with logs.
        hardware: Execution hardware digest, empty for older history.
        model_size: Model revision size, zero for older history.
        estimated_compute: Uncalibrated scratch/activation estimate, zero for older history.
    """

    model: str
    mtime: float
    intent: str
    profile: dict[str, Any]
    estimated_total: int
    verdict: str
    backend: str
    measurement: Measurement = field(default_factory=Measurement)
    architecture: str = ""
    estimated_kv: int = 0
    hardware: str = ""
    model_size: int = 0
    estimated_compute: int = 0

    @classmethod
    def from_dict(cls, data: dict) -> "Trial":
        """Build a trial from its JSON form.

        Args:
            data: One record of tuning.json.

        Returns:
            The trial.

        Raises:
            ValueError: When the record is not a dict or a field has the wrong type.
        """
        if not isinstance(data, dict):
            raise ValueError("trial record must be an object")
        try:
            profile, measurement = data.get("profile", {}), data.get("measurement", {})
            if not isinstance(profile, dict):
                raise ValueError("profile must be an object")
            return cls(model=str(data["model"]), mtime=float(data.get("mtime", 0.0)),
                       intent=str(data.get("intent", "")), profile=dict(profile),
                       estimated_total=int(data.get("estimated_total", 0)),
                       verdict=str(data.get("verdict", "")),
                       backend=str(data.get("backend", "")),
                       measurement=Measurement.from_dict(measurement),
                       architecture=str(data.get("architecture", "")),
                       estimated_kv=int(data.get("estimated_kv", 0)),
                       hardware=str(data.get("hardware", "")),
                       model_size=int(data.get("model_size", 0)),
                       estimated_compute=int(data.get("estimated_compute", 0)))
        except (KeyError, TypeError, OverflowError) as e:
            raise ValueError(f"bad trial record: {e}") from e

    def to_dict(self) -> dict:
        """Serialise to a JSON-able dict."""
        return {"model": self.model, "mtime": self.mtime, "intent": self.intent,
                "profile": dict(self.profile), "estimated_total": self.estimated_total,
                "verdict": self.verdict, "backend": self.backend,
                "measurement": self.measurement.to_dict(),
                "architecture": self.architecture, "estimated_kv": self.estimated_kv,
                "hardware": self.hardware, "model_size": self.model_size,
                "estimated_compute": self.estimated_compute}

    def ratio(self) -> float | None:
        """Return measured execution memory over the raw estimate for an eligible trial.

        Returns:
            GPU VRAM or CPU RAM ratio, excluding failures, partial offload and invalid data.
        """
        used = self.measurement.ram_used if self.backend == "cpu" else self.measurement.vram_used
        expected = "CPU" if self.backend == "cpu" else GPU_VERDICT
        if (self.verdict != expected or not self.measurement.ok
                or self.profile.get("override_tensor") or self.profile.get("n_cpu_moe", 0)
                or self.estimated_kv < 0 or self.estimated_compute < 0
                or self.estimated_kv + self.estimated_compute > self.estimated_total):
            return None
        if self.backend != "cpu":
            if self.profile.get("cpu_only") or self.profile.get("gpu_layers") in ("0", 0):
                return None
            try:
                extra_args = self.profile.get("extra_args", "")
                if not isinstance(extra_args, str):
                    return None
                extras = dict(extra_args_items(extra_args))
            except ValueError:
                return None
            if any(key in extras for key in ("no-kv-offload", "nkvo", "no-op-offload",
                                             "override-tensor", "ot", "n-cpu-moe", "ncmoe")):
                return None
        if not all(math.isfinite(value) and value > 0 for value in (used, self.estimated_total)):
            return None
        return used / self.estimated_total

    @property
    def workload(self) -> str:
        """Return the execution workload without mixing decision, embedding and generation."""
        if self.measurement.benchmark_kind == "decision" or self.intent.startswith("decision"):
            return "decision"
        return "embedding" if self.profile.get("embedding") or self.intent == "embed" else "generation"


@dataclass(frozen=True)
class MemoryCalibration:
    """Selected empirical corrections and their provenance.

    Attributes:
        factor: Residual total multiplier after component corrections, bounded 0.8–1.5.
        kv_factor: Attention-cache multiplier from comparable logged buffers.
        compute_factor: Working-buffer multiplier from comparable logged buffers.
        samples: Usable candidate measurements, not whole tuning runs.
        models: Distinct model revisions contributing equal weight.
        scope: Model, architecture, backend, or uncalibrated fallback.
        legacy: Whether any evidence lacks a verified hardware/build identity.
        workload: Decision, embedding or generation evidence group.
    """

    factor: float = 1.0
    kv_factor: float = 1.0
    compute_factor: float = 1.0
    samples: int = 0
    models: int = 0
    scope: str = "uncalibrated"
    legacy: bool = False
    workload: str = "generation"

    def description(self) -> str:
        """Explain evidence scope and corrections for estimates and hardware summaries.

        Returns:
            Plain text with usable measurement/model counts and legacy disclosure.
        """
        if not self.samples:
            return f"{self.workload}: uncalibrated"
        components = (f"; KV ×{self.kv_factor:.2f}; working buffers ×{self.compute_factor:.2f}"
                      if self.kv_factor != 1 or self.compute_factor != 1 else "")
        multiplier = "residual " if components else ""
        limited = self.samples < 3 or (self.scope == "backend" and self.models < 3)
        return (f"{self.workload}: {multiplier}×{self.factor:.2f}{components}; {self.scope}, "
                f"{self.samples} usable tuning measurements from {self.models} model(s)"
                + ("; limited evidence" if limited else "")
                + ("; legacy/unverified hardware or build" if self.legacy else ""))


class Calibration:
    """Comparable empirical corrections with backwards-compatible tuning history.

    Args:
        trials: Measured trials to derive factors from.
        build: Current runtime build; known mismatches are excluded by evidence queries.
    """

    def __init__(self, trials: Iterable[Trial] = (), *, build: str = "") -> None:
        self.trials: tuple[Trial, ...] = tuple(trials)
        self.build: str = build

    @staticmethod
    def _balanced(rows: list[Trial], values: list[float]) -> float:
        """Balance model revisions before taking a median across models.

        Args:
            rows: Trials supplying each value.
            values: Finite ratios corresponding to the trials.

        Returns:
            Median of per-model medians, or one when no evidence exists.
        """
        groups: dict[tuple[str, float], list[float]] = {}
        for trial, value in zip(rows, values):
            groups.setdefault((trial.model, trial.mtime), []).append(value)
        return statistics.median(statistics.median(group) for group in groups.values()) if groups else 1.0

    @staticmethod
    def _comparable(trial: Trial, profile: Profile) -> bool:
        """Check allocation settings before transferring model/component corrections.

        Args:
            trial: Historical launch.
            profile: Requested settings; context and batch sizes may vary by up to 2×.

        Returns:
            Whether precision, slots, offload, memory policy and workload size are comparable.
        """
        wanted = profile.to_dict()
        exact = ("cache_type_k", "cache_type_v", "flash_attn", "parallel", "load_mode",
                 "extra_args", "device", "tensor_split", "pooling", "mmproj", "draft_model")
        if trial.profile.get("lora_scaled", "") != profile.lora_scaled:
            return False
        if any(key in trial.profile and trial.profile[key] != wanted[key] for key in exact):
            return False
        for key in ("ctx_size", "batch_size", "ubatch_size"):
            old, new = trial.profile.get(key, 0), wanted[key]
            if type(old) not in (int, float) or not math.isfinite(old) or old < 0:
                return False
            if old and new and not 0.5 <= old / new <= 2:
                return False
        return True

    def evidence(self, host: Host, info: ModelInfo | None = None, profile: Profile | None = None,
                 *, backend: str | None = None, build: str | None = None,
                 workload: str | None = None) -> MemoryCalibration:
        """Prefer comparable model evidence, then architecture, then balanced backend data.

        Args:
            host: Current execution resources; free-memory changes do not affect identity.
            info: Optional model metadata, including its revision.
            profile: Optional allocation settings for matching components.
            backend: Explicit backend for hardware summaries, otherwise derived from execution.
            build: Current llama.cpp build; defaults to the frontend's configured build.
            workload: Explicit summary workload, otherwise derived from model metadata.

        Returns:
            Bounded corrections and transparent evidence counts. Known mismatches and
            hybrid/offloaded or failed measurements are excluded. Legacy evidence is a
            labelled fallback when no verified measurements exist at the selected scope.
        """
        if profile and profile.cpu_only:
            host = host.for_cpu()
        backend = backend or (host.gpus[0].backend if host.gpus else "cpu")
        if backend == "cpu":
            host = host.for_cpu()
        current_build = self.build if build is None else build
        hardware = host.calibration_key()
        kind = workload or ("decision" if info and info.is_decision else
                            "embedding" if info and info.is_embedding else "generation")
        rows: list[Trial] = []
        for trial in self.trials:
            if trial.backend != backend or trial.workload != kind or trial.ratio() is None:
                continue
            if trial.hardware and trial.hardware != hardware:
                continue
            if current_build and trial.measurement.build and trial.measurement.build != current_build:
                continue
            if info and trial.model == str(info.path):
                if trial.architecture and trial.architecture != info.architecture:
                    continue
                if trial.model_size and trial.model_size != info.size:
                    continue
                if trial.mtime and info.file_mtime and trial.mtime != info.file_mtime:
                    continue
            rows.append(trial)
        scope = "backend"
        if info and profile:
            model = [t for t in rows if t.model == str(info.path) and self._comparable(t, profile)]
            architecture = [t for t in rows if t.architecture == info.architecture
                            and info.architecture and self._comparable(t, profile)]
            if model:
                rows, scope = model, "model"
            elif architecture:
                rows, scope = architecture, "architecture"
        verified = [t for t in rows if t.hardware and current_build and t.measurement.build]
        rows = verified or rows
        if not rows:
            return MemoryCalibration(workload=kind)
        kv_rows = [t for t in rows if scope != "backend" and t.estimated_kv > 0
                   and t.measurement.kv_bytes > 0]
        compute_rows = [t for t in rows if scope != "backend" and t.estimated_compute > 0
                        and t.measurement.compute_bytes > 0]
        kv = min(4.0, max(0.25, self._balanced(
            kv_rows, [t.measurement.kv_bytes / t.estimated_kv for t in kv_rows])))
        compute = min(4.0, max(0.25, self._balanced(
            compute_rows, [t.measurement.compute_bytes / t.estimated_compute for t in compute_rows])))
        residuals: list[float] = []
        for trial in rows:
            # Remove the component corrections from the residual fit; applying both
            # the old whole-model ratio and component ratios would count them twice.
            adjusted = (trial.estimated_total + trial.estimated_kv * (kv - 1)
                        + trial.estimated_compute * (compute - 1))
            used = trial.measurement.ram_used if backend == "cpu" else trial.measurement.vram_used
            residuals.append(used / adjusted if adjusted > 0 else 1.0)
        factor = min(FACTOR_MAX, max(FACTOR_MIN, self._balanced(rows, residuals)))
        return MemoryCalibration(factor, kv, compute, len(rows),
                                 len({(t.model, t.mtime) for t in rows}), scope,
                                 not bool(verified), kind)

    def summaries(self, host: Host, build: str = "") -> dict[str, MemoryCalibration]:
        """Summarize execution/workload groups without implying a universal model factor.

        Args:
            host: Detected hardware.
            build: Current runtime build, if known.

        Returns:
            Backend/workload labels, including CPU-only evidence and an uncalibrated
            generation entry for each available backend.
        """
        out: dict[str, MemoryCalibration] = {}
        backends = list(dict.fromkeys(g.backend for g in host.gpus)) + ["cpu"]
        for backend in backends:
            for kind in ("generation", "decision", "embedding"):
                evidence = self.evidence(host, backend=backend, build=build, workload=kind)
                if evidence.samples or kind == "generation":
                    out[backend if kind == "generation" else f"{backend}/{kind}"] = evidence
        return out

    @classmethod
    def load(cls, path: Path | None = None) -> "Calibration":
        """Read tuning.json; a missing or corrupt file means no data.

        Individual records that cannot be parsed are skipped.

        Args:
            path: File to read; defaults to ``TUNING_FILE``.

        Returns:
            The calibration (empty when nothing could be read).
        """
        path = path or TUNING_FILE
        try:
            raw = json.loads(path.read_text())
        except (OSError, ValueError):
            return cls()
        records = raw.get("trials") if isinstance(raw, dict) else None
        trials: list[Trial] = []
        for rec in records if isinstance(records, list) else []:
            try:
                trials.append(Trial.from_dict(rec))
            except ValueError:
                continue
        return cls(trials)

    def factor(self, backend: str) -> float:
        """Correction factor for estimated totals on a backend.

        Compatibility summary for generation workloads, balanced by model revision and
        clamped to 0.8..1.5. Plans use ``evidence`` to filter hardware/build and choose scope.

        Args:
            backend: Backend name as in ``Device.backend``.

        Returns:
            The factor; 1.0 when no trial applies.
        """
        rows = [t for t in self.trials if t.backend == backend and t.workload == "generation"
                and t.ratio() is not None]
        ratios = [ratio for t in rows if (ratio := t.ratio()) is not None]
        if not ratios:
            return 1.0
        return min(FACTOR_MAX, max(FACTOR_MIN, self._balanced(rows, ratios)))

    def kv_warning(self, architecture: str, *, host: Host | None = None,
                   profile: Profile | None = None) -> str:
        """Explain a large cache-estimate discrepancy on the latest matching trial.

        Args:
            architecture: GGUF architecture for this plan.
            host: Optional execution hardware to exclude known mismatches.
            profile: Optional allocation settings to require comparable cache/batch layouts.

        Returns:
            Warning including estimate/logged ratio, or an empty string.
        """
        if host and profile and profile.cpu_only:
            host = host.for_cpu()
        backend = (host.gpus[0].backend if host and host.gpus else "cpu") if host else ""
        trial = next((t for t in reversed(self.trials) if t.architecture == architecture
                      and (not self.build or not t.measurement.build or self.build == t.measurement.build)
                      and (not host or (t.backend == backend and
                           (not t.hardware or t.hardware == host.calibration_key())))
                      and (not profile or self._comparable(t, profile))
                      and t.estimated_kv > 0 and t.measurement.ok
                      and t.measurement.kv_bytes > 0), None)
        if trial is None:
            return ""
        ratio = trial.measurement.kv_bytes / trial.estimated_kv
        if abs(ratio - 1) <= .2:
            return ""
        return (f"{architecture}: logged KV was {ratio:.2f}× the raw estimate on the latest "
                f"measured layout ({trial.measurement.build or 'unknown build'}). "
                "Raw cache discrepancy exceeds 20%; comparable logs can calibrate the estimate.")

    # -- write path ------------------------------------------------------------------

    def record(self, trial: Trial) -> None:
        """Add a trial (in memory; call `save` to persist it).

        Args:
            trial: The measured launch to remember.
        """
        self.trials = (*self.trials, trial)

    def save(self, path: Path | None = None) -> None:
        """Write every trial to tuning.json atomically.

        The data goes to a temporary file in the same folder, which then replaces the real
        one, so a crash mid-write leaves the previous file intact.

        Args:
            path: File to write; defaults to ``TUNING_FILE``.

        Raises:
            OSError: When the folder or file cannot be written.
        """
        path = path or TUNING_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"version": TUNING_VERSION, "trials": [t.to_dict() for t in self.trials]},
                          indent=2)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    # -- queries ---------------------------------------------------------------------

    def trials_for(self, model: str | Path, intent: str | None = None) -> list[Trial]:
        """Trials of one model, oldest first.

        Args:
            model: Model file path.
            intent: Only trials planned for this intent; None for all of them.

        Returns:
            The matching trials.
        """
        return [t for t in self.trials
                if t.model == str(model) and (intent is None or t.intent == intent)]

    def is_stale(self, preset: Preset, model_path: str | Path, build: str) -> bool:
        """True when a tuned preset no longer matches the model file or llama.cpp build.

        A preset is stale when it is tuned and either the llama.cpp build differs from the
        one its measurement recorded, or the model file's modification time differs from the
        one stored with the trial that produced the measurement. What cannot be compared
        (an unknown build, no matching trial, a missing model file) does not count.

        Args:
            preset: The preset to check.
            model_path: Model file the preset belongs to.
            build: The llama-server build string now ("" when unknown).

        Returns:
            Whether the preset should be re-tuned.
        """
        m = preset.measured
        if preset.source != TUNED or m is None:
            return False
        if build and m.build and build != m.build:
            return True
        trial = next((t for t in reversed(self.trials_for(model_path, preset.intent))
                      if t.measurement.at == m.at), None)
        if trial is None or not trial.mtime:
            return False
        try:
            return Path(model_path).stat().st_mtime != trial.mtime
        except OSError:
            return False

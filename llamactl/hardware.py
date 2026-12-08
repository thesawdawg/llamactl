"""Hardware detection: offload devices from llama.cpp, plus RAM and CPU.

The device list comes from ``llama-server --list-devices`` so it reflects what llama.cpp can
actually offload to, whatever the vendor. ``nvidia-smi`` is the fallback when the binary is
missing or prints no devices. Every subprocess call goes through an injectable ``runner``
(``subprocess.run`` compatible) so tests never start anything.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

GB = 1e9
MiB = 1 << 20
LIST_INTERVAL = 15.0     # seconds between --list-devices runs when refreshing
SMI_TIMEOUT = 5.0
LIST_TIMEOUT = 20.0
TERMUX_ENV = "LLAMACTL_TERMUX"

Runner = Callable[..., Any]
Clock = Callable[[], float]

# "  CUDA0: NVIDIA GeForce RTX 4060 Ti (16379 MiB, 15223 MiB free)". The name may itself contain
# parentheses, so the memory group is anchored at the end of the line.
_DEVICE_RE = re.compile(
    r"^\s*(?P<id>[A-Za-z][A-Za-z0-9_]*(?:\[[0-9,:-]+\])?(?::\d+)?)\s*:\s*(?P<name>.*\S)\s*"
    r"\(\s*(?P<total>\d+)\s*MiB(?:\s*,\s*(?P<free>\d+)\s*MiB\s*free)?\s*\)\s*$")
_NON_GPU_BACKENDS = {"cpu"}
ANDROID_GPU_BACKENDS = frozenset({"vulkan", "gpuopencl", "opencl"})
ANDROID_SHARED_BACKENDS = ANDROID_GPU_BACKENDS | {"htp", "hexagon"}


@dataclass(frozen=True)
class Device:
    """One offload device as llama.cpp names it (bytes).

    Attributes:
        id: Identifier printed by llama.cpp, e.g. "CUDA0", "Vulkan1", "Metal".
        backend: The id without trailing digits, lower-cased: "cuda", "vulkan", "metal".
        name: Human readable device name.
        total: Total device memory in bytes.
        free: Free device memory in bytes.
        reserved: Bytes another model is planned to keep resident; planning and
            tuning subtract it so a second model is sized for co-residency.
    """

    id: str
    backend: str
    name: str
    total: int
    free: int
    reserved: int = 0

    @classmethod
    def of(cls, id: str, name: str, total: int, free: int, reserved: int = 0) -> "Device":
        """Build a device, deriving the backend from the id.

        Args:
            id: Device id as printed by llama.cpp.
            name: Device name.
            total: Total memory in bytes.
            free: Free memory in bytes.
            reserved: Bytes held for a co-resident model.

        Returns:
            The device.
        """
        return cls(id, backend_of(id), name, total, free, reserved)


@dataclass(frozen=True)
class DeviceProbe:
    """Outcome of llama-server's device listing and its optional diagnostic."""

    status: str = "unknown"
    detail: str = ""


@dataclass
class Host:
    """Snapshot of host resources (bytes).

    Attributes:
        gpus: Offload devices (any backend).
        ram_total: System RAM in bytes.
        ram_free: Available system RAM in bytes.
        cpu_name: CPU model string.
        cpu_threads: Logical CPU count.
        cpu_cores: Physical core count.
        unified: True when GPU memory is system RAM (Apple Silicon, integrated GPUs).
        android: Native Android runtime, including Termux.
        cpu_available: Logical CPUs the process can use, or zero when unknown.
        cpu_performance: Size of the highest-capacity group when visible, otherwise zero.
        device_probe: Outcome of the most recent llama-server device listing.
        android_optimized: Whether the user enabled Android planning and tuning defaults.
    """

    gpus: list[Device] = field(default_factory=list)
    ram_total: int = 0
    ram_free: int = 0
    cpu_name: str = ""
    cpu_threads: int = 0
    cpu_cores: int = 0
    unified: bool = False
    android: bool = False
    cpu_available: int = 0
    cpu_performance: int = 0
    device_probe: DeviceProbe = field(default_factory=DeviceProbe)
    android_optimized: bool = False

    def for_cpu(self) -> Host:
        """Return a CPU-only resource view without changing hardware detection.

        Returns:
            Snapshot sharing CPU/RAM facts and excluding GPU and unified-memory capacity.
        """
        return replace(self, gpus=[], unified=False)

    def for_android_devices(self, selected: str) -> Host:
        """Use the requested devices or one mobile GPU when two APIs expose it.

        Args:
            selected: Comma-separated device IDs from the profile, or empty for auto.

        Returns:
            Resources for this Android profile, with duplicate GPU APIs excluded in auto mode.
        """
        if not self.android_optimized:
            return self
        if selected:
            by_id = {d.id: d for d in self.gpus}
            ids = [name.strip() for name in re.split(r",(?![^\[]*\])", selected)]
            if selected != "none" and any(name not in by_id for name in ids):
                return self     # Let llama-server handle unknown or dynamic device IDs.
            devices = [by_id[name] for name in dict.fromkeys(ids) if name != "none"]
        else:
            devices = self.distinct_android_gpus()
        if devices == self.gpus:
            return self
        return replace(self, gpus=devices,
                       unified=any(d.backend in ANDROID_SHARED_BACKENDS for d in devices))

    def distinct_android_gpus(self) -> list[Device]:
        """Keep one device per matching Android GPU name exposed by multiple APIs.

        Returns:
            The devices in their original order, preferring Vulkan when capacities tie.
        """
        groups: dict[str, list[Device]] = {}
        for device in self.gpus:
            if device.backend in ANDROID_GPU_BACKENDS:
                name = re.sub(r"\bqualcomm\b", "", device.name.lower().replace("(tm)", ""))
                key = re.sub(r"[^a-z0-9]+", "", name)
                groups.setdefault(key, []).append(device)
        duplicates = set()
        for devices in groups.values():
            if len({device.backend for device in devices}) > 1:
                preferred = max(devices, key=lambda d: (d.total, d.backend == "vulkan"))
                duplicates.update(device.id for device in devices if device is not preferred)
        return [device for device in self.gpus if device.id not in duplicates]

    def calibration_key(self) -> str:
        """Identify execution hardware without including changing free-memory values.

        Returns:
            Stable digest of CPU/RAM capacity and the available device configuration.
        """
        data = (self.cpu_name, self.cpu_threads, self.cpu_cores, self.ram_total, self.unified,
                sorted((g.id, g.backend, g.name, g.total) for g in self.gpus))
        return hashlib.sha256(json.dumps(data).encode()).hexdigest()[:24]

    @property
    def vram_total(self) -> int:
        """Total memory over all devices."""
        return sum(g.total for g in self.gpus)

    @property
    def vram_free(self) -> int:
        """Free memory over all devices, minus bytes reserved for co-resident models."""
        return sum(max(0, g.free - g.reserved) for g in self.gpus)

    def summary(self) -> str:
        """One-line description for the UI."""
        gpu = ", ".join(f"{g.name} {g.total / GB:.1f}G ({g.free / GB:.1f}G free)"
                        for g in self.gpus) or "no GPU"
        return (f"GPU: {gpu} | RAM: {self.ram_total / GB:.1f}G ({self.ram_free / GB:.1f}G free) | "
                f"CPU: {self.cpu_name or '?'} ({self.cpu_threads} threads)")


def backend_of(device_id: str) -> str:
    """Backend name for a device id: trailing digits stripped, lower-cased.

    Args:
        device_id: e.g. "CUDA0".

    Returns:
        e.g. "cuda".
    """
    name = re.split(r"[:\[]", device_id, maxsplit=1)[0]
    return re.sub(r"\d+$", "", name).lower()


def parse_devices(text: str) -> list[Device]:
    """Parse the output of ``llama-server --list-devices``.

    Lines that do not look like a device (log noise, the "Available devices:" header) are
    ignored, device names may contain parentheses, and the "free" figure is optional.

    Args:
        text: Combined stdout and stderr of the command.

    Returns:
        Devices in the order printed; CPU pseudo-devices are skipped.
    """
    out: list[Device] = []
    for line in text.splitlines():
        m = _DEVICE_RE.match(line)
        if not m:
            continue
        backend = backend_of(m["id"])
        if backend in _NON_GPU_BACKENDS:
            continue
        total = int(m["total"]) * MiB
        free = int(m["free"]) * MiB if m["free"] is not None else total
        out.append(Device(m["id"], backend, m["name"].strip(), total, min(free, total)))
    return out


def _text(proc: Any) -> str:
    """Stdout plus stderr of a finished process, tolerating None and bytes."""
    parts = []
    for attr in ("stdout", "stderr"):
        v = getattr(proc, attr, None)
        if isinstance(v, bytes):
            v = v.decode(errors="replace")
        if v:
            parts.append(v)
    return "\n".join(parts)


def _run(runner: Runner, argv: list[str], timeout: float) -> str:
    """Run a command through `runner`, returning its output or "" on any failure.

    Args:
        runner: subprocess.run compatible callable.
        argv: Command line.
        timeout: Seconds before giving up.

    Returns:
        Combined stdout and stderr, or "" when the command is missing or times out.
    """
    try:
        return _text(runner(argv, capture_output=True, text=True, timeout=timeout))
    except (OSError, subprocess.SubprocessError):
        return ""


def parse_nvidia_smi(text: str) -> list[Device]:
    """Parse ``nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits``.

    Args:
        text: Command output, one GPU per line.

    Returns:
        Devices with ids CUDA0, CUDA1, ... in line order.
    """
    out: list[Device] = []
    for line in text.strip().splitlines():
        try:
            name, total, free = (x.strip() for x in line.rsplit(",", 2))
            out.append(Device.of(f"CUDA{len(out)}", name, int(total) * MiB, int(free) * MiB))
        except ValueError:
            continue
    return out


def nvidia_smi_devices(runner: Runner = subprocess.run) -> list[Device]:
    """Query NVIDIA GPUs with nvidia-smi.

    Args:
        runner: subprocess.run compatible callable.

    Returns:
        Devices named CUDA0..N, or [] when nvidia-smi is missing or fails.
    """
    return parse_nvidia_smi(_run(runner, [
        "nvidia-smi", "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits"], SMI_TIMEOUT))


def nvidia_smi_process_memory(runner: Runner = subprocess.run) -> dict[int, int]:
    """Per-process device memory from ``nvidia-smi --query-compute-apps``.

    Args:
        runner: subprocess.run compatible callable.

    Returns:
        pid -> bytes of device memory; rows the driver cannot report ("[N/A]") or that do
        not parse are skipped, {} when nvidia-smi is missing or fails.
    """
    out: dict[int, int] = {}
    for line in _run(runner, ["nvidia-smi",
                              "--query-compute-apps=pid,used_memory",
                              "--format=csv,noheader,nounits"], SMI_TIMEOUT).splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            out[int(parts[0])] = int(parts[1]) * MiB
        except ValueError:
            continue
    return out


def _server_bin(bin_dir: str | os.PathLike | None) -> str:
    """Path of llama-server inside `bin_dir`, or the bare name for a PATH lookup."""
    return str(Path(bin_dir) / "llama-server") if bin_dir else "llama-server"


def list_devices(bin_dir: str | os.PathLike | None = None,
                 runner: Runner = subprocess.run) -> list[Device]:
    """Devices llama.cpp can offload to, with an nvidia-smi fallback.

    Args:
        bin_dir: Folder holding llama-server; None looks it up on PATH.
        runner: subprocess.run compatible callable.

    Returns:
        Devices from ``llama-server --list-devices``; when the binary is missing or prints no
        devices, NVIDIA GPUs from nvidia-smi (ids CUDA0..N); otherwise [].
    """
    return _probe_devices(bin_dir, runner)[0]


def _probe_devices(bin_dir: str | os.PathLike | None, runner: Runner
                   ) -> tuple[list[Device], DeviceProbe]:
    """List offload devices and keep the llama-server outcome alongside any fallback.

    Args:
        bin_dir: Folder holding llama-server, or None to use PATH.
        runner: subprocess.run compatible callable.

    Returns:
        Devices and the status of the llama-server probe.
    """
    argv = [_server_bin(bin_dir), "--list-devices"]
    try:
        proc = runner(argv, capture_output=True, text=True, timeout=LIST_TIMEOUT)
    except FileNotFoundError:
        result = DeviceProbe("unavailable", f"{argv[0]} was not found")
    except subprocess.TimeoutExpired:
        result = DeviceProbe("timeout", f"--list-devices exceeded {LIST_TIMEOUT:g} seconds")
    except (OSError, subprocess.SubprocessError) as error:
        result = DeviceProbe("error", str(error))
    else:
        output = _text(proc)
        if code := getattr(proc, "returncode", 0):
            detail = next((line.strip() for line in reversed(output.splitlines()) if line.strip()), "")
            result = DeviceProbe("error", f"--list-devices exited {code}" +
                                 (f" ({detail[:240]})" if detail else ""))
        elif devices := parse_devices(output):
            return devices, DeviceProbe("ok")
        elif "Available devices:" in output:
            result = DeviceProbe("empty")
        else:
            result = DeviceProbe("error", "--list-devices returned no recognizable device list")
    return nvidia_smi_devices(runner), result


def physical_cores(cpuinfo: str | None = None, *, fallback: int | None = None) -> int:
    """Count unique (physical id, core id) pairs in /proc/cpuinfo.

    Args:
        cpuinfo: Contents of /proc/cpuinfo; read from disk when None.
        fallback: Core count to use when topology is missing, if known.

    Returns:
        Physical core count; defaults to half the logical CPUs when topology is missing.
    """
    if cpuinfo is None:
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text()
        except OSError:
            cpuinfo = ""
    pairs = set()
    phys = core = None
    for line in cpuinfo.splitlines() + [""]:
        if line.startswith("physical id"):
            phys = line.split(":", 1)[1].strip()
        elif line.startswith("core id"):
            core = line.split(":", 1)[1].strip()
        elif not line.strip():
            if core is not None:
                pairs.add((phys or "0", core))
            phys = core = None
    if fallback is None:
        fallback = (os.cpu_count() or 2) // 2
    return len(pairs) or fallback


def parse_meminfo(text: str) -> tuple[int, int]:
    """Total and available RAM from /proc/meminfo text.

    Args:
        text: Contents of /proc/meminfo.

    Returns:
        (total, available) in bytes; zeros when the keys are missing.
    """
    mem: dict[str, int] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            mem[key] = int(parts[0]) * 1024
    return mem.get("MemTotal", 0), mem.get("MemAvailable", mem.get("MemFree", 0))


def parse_vm_stat(text: str) -> int:
    """Reclaimable memory in bytes from macOS ``vm_stat`` output (free + inactive + speculative).

    Args:
        text: Output of vm_stat.

    Returns:
        Bytes, or 0 when the output is not recognised.
    """
    m = re.search(r"page size of (\d+) bytes", text)
    page = int(m[1]) if m else 16384
    pages = 0
    for key in ("Pages free", "Pages inactive", "Pages speculative"):
        m = re.search(rf"{key}:\s+(\d+)", text)
        pages += int(m[1]) if m else 0
    return pages * page


def _sysctl(runner: Runner, name: str) -> str:
    """One ``sysctl -n`` value, or ""."""
    return _run(runner, ["sysctl", "-n", name], SMI_TIMEOUT).strip()


def is_android(platform: str | None = None) -> bool:
    """Recognize Android from Python or the host visible to a Linux runtime.

    Args:
        platform: Explicit sys.platform value for tests.

    Returns:
        True for the Android runtime or an explicit Termux launch on Linux.
    """
    if platform is not None:
        return platform == "android"
    if sys.platform == "android" or hasattr(sys, "getandroidapilevel"):
        return True
    if not sys.platform.startswith("linux"):
        return False
    if os.environ.get(TERMUX_ENV) == "1":
        return True
    # Termux and its Linux guests can report Linux as the Python platform.
    if os.environ.get("TERMUX_VERSION") or os.environ.get("TERMUX_APP__APP_VERSION_NAME"):
        return True
    try:
        release = os.uname().release
        return bool(re.search(r"(?:^|-)android\d+(?:-|$)", release)) or Path("/system/bin/getprop").is_file()
    except OSError:
        return False


def _android_memory() -> tuple[int, int]:
    """Return total and free RAM in bytes via bionic when procfs is unavailable."""
    try:
        page_size = os.sysconf("SC_PAGESIZE")
        total = os.sysconf("SC_PHYS_PAGES")
        free = os.sysconf("SC_AVPHYS_PAGES")
    except (OSError, ValueError):
        return 0, 0
    if page_size <= 0 or total <= 0:
        return 0, 0
    return total * page_size, max(0, min(free, total)) * page_size


def read_memory(runner: Runner = subprocess.run, platform: str | None = None) -> tuple[int, int]:
    """Total and available system RAM.

    Args:
        runner: subprocess.run compatible callable (macOS only).
        platform: sys.platform override for tests.

    Returns:
        (total, free) bytes; zeros on unsupported platforms or failure.
    """
    android = is_android(platform)
    platform = platform or sys.platform
    if android or platform.startswith("linux"):
        try:
            total, free = parse_meminfo(Path("/proc/meminfo").read_text())
        except OSError:
            total, free = 0, 0
        return _android_memory() if android and not total else (total, free)
    if platform == "darwin":
        total = _sysctl(runner, "hw.memsize")
        free = parse_vm_stat(_run(runner, ["vm_stat"], SMI_TIMEOUT))
        return (int(total) if total.isdigit() else 0), free
    return 0, 0


def _android_soc(runner: Runner) -> str:
    """Read the SoC model from Android's system properties when it is available.

    Args:
        runner: subprocess.run compatible callable.

    Returns:
        The SoC identifier, or an empty string when the property is unavailable.
    """
    try:
        result = runner(["/system/bin/getprop", "ro.soc.model"], capture_output=True,
                        text=True, timeout=SMI_TIMEOUT, check=True)
    except (OSError, subprocess.SubprocessError):
        return ""
    return (result.stdout or "").strip()


def _android_cpu_capacity(threads: int) -> tuple[int, int]:
    """Find allowed Android CPUs and the largest-capacity tier exposed by sysfs.

    Args:
        threads: Logical CPUs reported by the OS when affinity is unavailable.

    Returns:
        Allowed CPU count and performance-tier count, zero for an unknown tier.
    """
    try:
        allowed = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return threads, 0
    for attribute in ("cpu_capacity", "cpufreq/cpuinfo_max_freq"):
        try:
            values = [int((Path("/sys/devices/system/cpu") / f"cpu{cpu}" / attribute).read_text())
                      for cpu in allowed]
        except (OSError, ValueError):
            continue
        if values and 0 < min(values) < max(values):
            return len(allowed), values.count(max(values))
    return len(allowed), 0


def read_cpu(runner: Runner = subprocess.run, platform: str | None = None) -> tuple[str, int, int]:
    """CPU name, logical threads and physical cores.

    Args:
        runner: subprocess.run compatible callable for macOS and Android.
        platform: sys.platform override for tests.

    Returns:
        (name, threads, cores); name "" and cores from os.cpu_count() where unknown.
    """
    android = is_android(platform)
    platform = platform or sys.platform
    threads = os.cpu_count() or 0
    if android or platform.startswith("linux"):
        try:
            text = Path("/proc/cpuinfo").read_text()
        except OSError:
            text = ""
        name = next((ln.split(":", 1)[1].strip() for ln in text.splitlines()
                     if ln.startswith("model name")), "")
        fallback = None
        if android:
            machine = os.uname().machine
            if machine.startswith(("arm", "aarch64")):
                # ARM Android devices typically expose one logical CPU per core.
                fallback = threads
            name = name or _android_soc(runner) or machine
        return name, threads, physical_cores(text, fallback=fallback)
    if platform == "darwin":
        cores = _sysctl(runner, "hw.physicalcpu")
        return (_sysctl(runner, "machdep.cpu.brand_string"), threads,
                int(cores) if cores.isdigit() else threads // 2)
    return "", threads, threads // 2


@dataclass
class _Listing:
    """Process-wide memo of one bin_dir's device identity."""

    devices: list[Device]
    at: float
    probe: DeviceProbe


_cache: dict[str, _Listing] = {}


def reset_cache() -> None:
    """Forget cached device identities (tests, or after the llama.cpp build changed)."""
    _cache.clear()


def _key(bin_dir: str | os.PathLike | None) -> str:
    """Cache key for a bin_dir."""
    return str(bin_dir or "")


def _list_cached(bin_dir: str | os.PathLike | None, runner: Runner, clock: Clock) -> _Listing:
    """Run list_devices and memoise the result with the current time."""
    devices, probe = _probe_devices(bin_dir, runner)
    listing = _Listing(devices, clock(), probe)
    _cache[_key(bin_dir)] = listing
    return listing


def detect(bin_dir: str | os.PathLike | None = None, runner: Runner = subprocess.run,
           clock: Clock = time.monotonic) -> Host:
    """Read devices, RAM and CPU.

    The device list (ids, names, totals) is cached per process and bin_dir; later calls only
    refresh free memory, as `refresh` does. An empty result is retried at most every 15 s.

    Args:
        bin_dir: Folder holding llama-server; None looks it up on PATH.
        runner: subprocess.run compatible callable.
        clock: Monotonic clock in seconds (injectable for tests).

    Returns:
        The host snapshot; missing pieces stay zero or empty.
    """
    cached = _cache.get(_key(bin_dir))
    if cached is not None and (cached.devices or clock() - cached.at < LIST_INTERVAL):
        host = _host(cached, runner)
        return refresh(host, bin_dir, runner, clock) if cached.devices else host
    return _host(_list_cached(bin_dir, runner, clock), runner)


def _host(listing: _Listing, runner: Runner) -> Host:
    """Assemble a Host from devices plus RAM and CPU readings."""
    total, free = read_memory(runner)
    name, threads, cores = read_cpu(runner)
    android = is_android()
    available, performance = _android_cpu_capacity(threads) if android else (0, 0)
    return Host(gpus=list(listing.devices), ram_total=total, ram_free=free, cpu_name=name,
                cpu_threads=threads, cpu_cores=cores, unified=_unified(listing.devices),
                android=android, cpu_available=available, cpu_performance=performance,
                device_probe=listing.probe)


def refresh(host: Host, bin_dir: str | os.PathLike | None = None,
            runner: Runner = subprocess.run, clock: Clock = time.monotonic) -> Host:
    """Update free memory (devices and RAM) on an existing snapshot.

    When every device is CUDA, ``nvidia-smi`` supplies the new free figures (cheap). Otherwise,
    or when nvidia-smi does not match the known devices, ``--list-devices`` runs again, but no
    more than once every 15 s; between runs the device figures are left as they were.

    Args:
        host: Snapshot to refresh; not modified.
        bin_dir: Folder holding llama-server; None looks it up on PATH.
        runner: subprocess.run compatible callable.
        clock: Monotonic clock in seconds (injectable for tests).

    Returns:
        A new Host.
    """
    gpus = host.gpus
    if gpus and all(g.backend == "cuda" for g in gpus):
        smi = nvidia_smi_devices(runner)
        if len(smi) == len(gpus):
            gpus = [replace(g, free=min(s.free, g.total)) for g, s in zip(gpus, smi)]
            return _with(host, gpus, runner)
    entry = _cache.get(_key(bin_dir))
    if entry is None or clock() - entry.at >= LIST_INTERVAL:
        entry = _list_cached(bin_dir, runner, clock)
        if entry.devices or entry.probe.status == "empty" or not gpus:
            gpus = entry.devices
    host = replace(host, device_probe=entry.probe)
    return _with(host, gpus, runner)


def _with(host: Host, gpus: list[Device], runner: Runner) -> Host:
    """Copy of `host` with new devices and freshly read RAM."""
    total, free = read_memory(runner)
    available, performance = (_android_cpu_capacity(host.cpu_threads) if host.android else
                              (host.cpu_available, host.cpu_performance))
    return replace(host, gpus=gpus, ram_total=total or host.ram_total,
                   ram_free=free if total else host.ram_free, unified=_unified(gpus),
                   cpu_available=available, cpu_performance=performance)


def _unified(devices: list[Device]) -> bool:
    """Check whether local offload devices use the system RAM pool.

    Args:
        devices: Devices reported by llama.cpp or nvidia-smi.

    Returns:
        True for Metal, or for mobile Vulkan and OpenCL devices on Android.
    """
    shared_backends = {"metal"}
    if is_android():
        shared_backends.update(ANDROID_SHARED_BACKENDS)
    return any(device.backend in shared_backends for device in devices)


# --------------------------------------------------------------------------- WSL

GiB = 1 << 30                     # WSL's "GB" in .wslconfig is GiB


@dataclass(frozen=True)
class WslAdvice:
    """What the WSL VM could use of the Windows machine's RAM.

    Attributes:
        visible: RAM WSL currently sees (``host.ram_total``), bytes.
        windows: RAM the user says Windows has, bytes.
        suggested_gib: Whole GiB for ``memory=`` in .wslconfig (GiB despite the "GB" name).
        gain: Bytes the suggestion adds over `visible` (may be negative).
        worth: True when the gain is at least 2 GiB.
        text: One sentence for the user.
        snippet: The .wslconfig block to copy.
    """

    visible: int
    windows: int
    suggested_gib: int
    gain: int
    worth: bool
    text: str
    snippet: str


def wsl_advice(host: Host, windows_ram: int | None) -> WslAdvice | None:
    """Whether WSL could use more of the Windows machine's RAM, and the .wslconfig for it.

    The suggestion reserves the larger of 4 GiB or an eighth of the Windows RAM for
    Windows itself and gives WSL the rest, rounded down to whole GiB. It is worth showing
    only when WSL would gain at least 2 GiB over what it sees now.

    Args:
        host: Host snapshot (what WSL currently sees).
        windows_ram: The Windows machine's RAM in bytes, None or 0 when unknown.

    Returns:
        The advice, or None when `windows_ram` is not known.
    """
    if not windows_ram:
        return None
    suggested = (windows_ram - max(4 * GiB, windows_ram // 8)) // GiB
    gain = suggested * GiB - host.ram_total
    worth = gain >= 2 * GiB
    if worth:
        text = (f"WSL can use {host.ram_total / GiB:.1f} GiB of Windows' "
                f"{windows_ram / GiB:.0f} GiB RAM; memory={suggested}GB in .wslconfig "
                f"gives it about {gain / GiB:.1f} GiB more.")
    else:
        text = (f"WSL already has most of Windows' {windows_ram / GiB:.0f} GiB RAM; "
                "more RAM is the next step for larger models.")
    snippet = (f"[wsl2]\nmemory={suggested}GB\n# processors=  WSL sees {host.cpu_threads} "
               "threads; set it to the number Windows shows if that is more\n")
    return WslAdvice(host.ram_total, windows_ram, suggested, gain, worth, text, snippet)

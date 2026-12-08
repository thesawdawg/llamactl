"""Phase 35 shared memory budget: admission, eviction and measured footprints."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from llamactl import routing
from llamactl.budget import Budget, Footprint, ResidencyStore
from llamactl.config import Config
from llamactl.engines.base import Residency, Upstream
from llamactl.gateway import LOADED, SLEEPING, UNLOADED, Gateway, GatewayError, GatewayModel
from llamactl.gateway_supervisor import AdmissionController
from test_routing import _Engine, _hub_model, _route

TOTAL = 16 << 30


def _cfg(**over) -> Config:
    """A default config with gateway settings overridden."""
    cfg = Config()
    cfg.headroom_pct = 0
    for key, value in over.items():
        setattr(cfg.gateway, key, value)
    return cfg


def _res(served: str, vram: int, idle: float = 100.0, owned: bool = True,
         engine: str = "fake") -> Residency:
    """A resident holding `vram` bytes, idle `idle` seconds."""
    return Residency(engine, served, vram, 0, "reported", idle, owned)


def _budget(free: int, residents: list[Residency], unload=None,
            warn=None) -> tuple[Budget, dict]:
    """(Budget, free-dict): the probe reads the dict; instant settle.

    The default unload frees the resident's vram and reports eviction.
    """
    free_now = {"v": free}

    def _unload(r: Residency) -> bool:
        free_now["v"] += r.vram
        return True
    return Budget(lambda: (TOTAL, free_now["v"]), lambda: residents,
                  unload or _unload, sleep=lambda s: None, settle_s=0.0,
                  warn=warn), free_now


# --------------------------------------------------------------------------- admit

def test_admit_evicts_lru_first_and_stops_when_it_fits() -> None:
    """The idlest resident goes first; eviction stops the moment the need fits."""
    residents = [_res("a", 3 << 30, idle=500), _res("b", 3 << 30, idle=900),
                 _res("c", 3 << 30, idle=120)]
    cfg = _cfg(evict="any")
    b, free = _budget(4 << 30, residents)
    evicted = b.admit(cfg, "target", Footprint(8 << 30, 0, "estimated"), strict=True)
    assert evicted == ["b", "a"]                 # LRU order; "c" spared once it fits


def test_admit_evict_policies() -> None:
    """never evicts nothing; owned only llamactl residents; any everything."""
    need = Footprint(7 << 30, 0, "estimated")
    residents = [_res("ours", 6 << 30, owned=True),
                 _res("other/m", 6 << 30, owned=False)]
    b, free = _budget(2 << 30, residents)
    with pytest.raises(GatewayError):
        b.admit(_cfg(evict="never"), "target", need, strict=True)
    assert b.admit(_cfg(evict="owned"), "target", need, strict=True) == ["ours"]
    others = [_res("other/m", 6 << 30, owned=False)]
    b2, free2 = _budget(2 << 30, others)
    assert b2.admit(_cfg(evict="any"), "target", need, strict=True) == ["other/m"]


def test_admit_moves_nothing_when_eviction_cannot_make_room() -> None:
    """Idle models stay loaded when unloading all of them would still not fit the need."""
    residents = [_res("a", 2 << 30), _res("b", 2 << 30)]
    unloaded: list[str] = []
    b, _ = _budget(1 << 30, residents, unload=lambda r: unloaded.append(r.served) or True,
                   warn=lambda m: None)
    assert b.admit(_cfg(evict="any"), "big", Footprint(12 << 30, 0, "estimated"),
                   strict=False) == []
    assert unloaded == []


def test_admit_never_evicts_stack_or_busy() -> None:
    """Active-stack names and in-flight (idle ~0) residents are untouchable."""
    cfg = _cfg(evict="any")
    cfg.active_stack = "s"
    cfg.stacks = {"s": SimpleNamespace(served_names=lambda c: ("stacked",))}
    residents = [_res("stacked", 6 << 30, idle=400), _res("serving", 6 << 30, idle=0.0)]
    b, free = _budget(2 << 30, residents, unload=lambda r: True)
    with pytest.raises(GatewayError) as exc:
        b.admit(cfg, "target", Footprint(8 << 30, 0, "estimated"), strict=True)
    assert "in the active stack" in str(exc.value)
    assert "busy" in str(exc.value)


def test_admit_replaced_credit_avoids_eviction() -> None:
    """A replaced resident's VRAM counts as free; nothing is evicted."""
    residents = [_res("old", 5 << 30, idle=400)]
    b, free = _budget(4 << 30, residents, unload=lambda r: True)
    assert b.admit(_cfg(evict="any"), "target", Footprint(8 << 30, 0, "estimated"),
                   replaced=["old"], strict=True) == []


def test_admit_503_names_holders() -> None:
    """The one-sentence explanation: need, free and the largest non-evictable holder."""
    residents = [_res("ollama/llama3-8b", 5_400_000_000, idle=400, owned=False)]
    b, _ = _budget(3_200_000_000, residents, unload=lambda r: True)
    with pytest.raises(GatewayError) as exc:
        b.admit(_cfg(evict="owned"), "qwen3-14b",
                Footprint(9_100_000_000, 0, "estimated"), strict=True)
    assert str(exc.value) == ("cannot load qwen3-14b: needs ~9.1 GB VRAM, 3.2 GB free; "
                              "ollama/llama3-8b holds 5.4 GB (not loaded by llamactl) — "
                              "set gateway.evict=any or unload it")


def test_admit_non_strict_warns_and_proceeds() -> None:
    """Non-strict admission emits the same sentence as a warning instead of refusing."""
    residents = [_res("ollama/llama3-8b", 5_400_000_000, idle=400, owned=False)]
    warnings: list[str] = []
    b, _ = _budget(3_200_000_000, residents, unload=lambda r: True,
                   warn=warnings.append)
    evicted = b.admit(_cfg(evict="owned"), "qwen3-14b",
                      Footprint(9_100_000_000, 0, "estimated"), strict=False)
    assert evicted == []
    assert warnings == ["cannot load qwen3-14b: needs ~9.1 GB VRAM, 3.2 GB free; "
                        "ollama/llama3-8b holds 5.4 GB (not loaded by llamactl) — "
                        "set gateway.evict=any or unload it"]


def test_admit_skips_a_resident_busy_at_unload() -> None:
    """A candidate that went busy before `_unload` ran is skipped, not evicted."""
    residents = [_res("busy-now", 4 << 30, idle=900), _res("still-idle", 4 << 30, idle=800)]

    def unload(r: Residency) -> bool:
        if r.served == "busy-now":
            return False                # a lease started after the snapshot
        free["v"] += r.vram
        return True
    b, free = _budget(2 << 30, residents, unload=unload)
    with pytest.raises(GatewayError) as exc:
        b.admit(_cfg(evict="any"), "target", Footprint(9 << 30, 0, "estimated"),
                strict=True)
    assert "still-idle" not in str(exc.value)         # it was evicted
    assert "busy-now holds 4.3 GB (busy)" in str(exc.value)


def test_admit_skips_without_gpu() -> None:
    """No probe result or zero total: the budget is off, everything is admitted."""
    residents = [_res("x", 99 << 30)]
    no_gpu = Budget(lambda: None, lambda: residents, lambda r: True,
                    sleep=lambda s: None, settle_s=0.0)
    zero = Budget(lambda: (0, 0), lambda: residents, lambda r: True,
                  sleep=lambda s: None, settle_s=0.0)
    need = Footprint(99 << 30, 0, "estimated")
    assert no_gpu.admit(_cfg(), "target", need, strict=True) == []
    assert zero.admit(_cfg(), "target", need, strict=True) == []


# --------------------------------------------------------------------- _prepare hook


class _Backend:
    """A `BackendGateway` double: one scripted model, records load calls."""

    def __init__(self, state: str) -> None:
        self.cfg = Config()
        self.state = state
        self.loads: list[str] = []
        self.desired_text = ""

    def synchronize(self) -> list[GatewayModel]:
        """The scripted model snapshot."""
        return [GatewayModel("m", self.state)]

    def load(self, model: str) -> None:
        """Instant scripted load."""
        self.loads.append(model)
        self.state = LOADED

    def unload(self, model: str) -> None:
        """Instant scripted unload."""
        self.state = UNLOADED

    def models(self) -> list[GatewayModel]:
        """The scripted model snapshot."""
        return self.synchronize()

    def _call(self, method: str, path: str, **kwargs) -> dict:
        """The ``GET /models`` payload shape."""
        return {"data": [{"id": "m", "status": {"value": self.state}}]}

    _parse = staticmethod(Gateway._parse)


def test_prepare_calls_admit_only_on_an_actual_load(tmp_path: Path) -> None:
    """A loaded model skips admission; an unloaded one admits before `backend.load`."""
    backend = _Backend(LOADED)
    controller = AdmissionController(backend, tmp_path / "config.json", "")
    calls: list[str] = []
    controller.admit = lambda model: calls.append(f"admit:{model}")
    backend.load = lambda model: (calls.append(f"load:{model}"),
                                  setattr(backend, "state", LOADED))
    with controller.lease("m"):
        pass
    assert calls == []
    backend.state = UNLOADED
    with controller.lease("m"):
        pass
    assert calls == ["admit:m", "load:m"]


def test_android_budget_uses_live_shared_ram_after_opt_in() -> None:
    """Use one RAM pool for CPU and GPU bytes and re-read it at each admission."""
    gib = 1 << 30
    available = 2 * gib
    cfg = _cfg()
    budget = Budget(lambda: (16 * gib, 15 * gib), list, lambda _: False,
                    shared_ram=lambda: (8 * gib, available))
    need = Footprint(gib, gib, "estimated")
    assert budget.admit(cfg, "m", need, strict=True) == []
    cfg.android_optimizations = True
    with pytest.raises(GatewayError, match="shared RAM"):
        budget.admit(cfg, "m", need, strict=True)
    with pytest.raises(GatewayError, match="shared RAM"):
        budget.admit(cfg, "m", Footprint(0, 2 * gib, "estimated"), strict=True)
    assert budget.admit(cfg, "m", Footprint(gib, gib, "measured"), strict=True) == []
    available = 3 * gib
    assert budget.admit(cfg, "m", need, strict=True) == []


def test_opted_in_gateway_checks_ram_before_waking_sleeping_model(tmp_path: Path) -> None:
    """Reserve memory for a wake without issuing a redundant router load.

    Args:
        tmp_path: Isolated gateway configuration directory.
    """
    backend = _Backend(SLEEPING)
    controller = AdmissionController(backend, tmp_path / "config.json", "")
    controller.admit_sleeping = True
    checks: list[str] = []
    controller.admit = checks.append
    with controller.lease("m"):
        assert backend.state == SLEEPING
    assert checks == ["m"]


# ----------------------------------------------------------------- Upstreams hook


class _FakeBudget:
    """A `Budget` double: scripted `free_vram` answers, records `admit`."""

    def __init__(self, frees: list[int], rams: list[int] | None = None) -> None:
        self._frees = iter(frees)
        self._rams = iter(rams or [0] * len(frees))
        self.admitted: list[str] = []

    def admit(self, cfg: Config, served: str, need: Footprint,
              *, replaced=(), strict: bool = True) -> list[str]:
        """Record the admission; always fits."""
        self.admitted.append(served)
        return []

    def free_vram(self) -> int | None:
        """The next scripted reading."""
        return next(self._frees)

    def free_ram(self) -> int:
        """The next scripted reading."""
        return next(self._rams)


def test_upstreams_admits_and_records_the_start_delta(tmp_path: Path) -> None:
    """A managed start admits first, then persists the VRAM/RAM it used."""
    store = ResidencyStore(tmp_path / "residency.json")
    fake = _FakeBudget([100, 70], [1000, 400])
    started: list[bool] = []
    upstream = Upstream("http://127.0.0.1:1", "", lambda: started.append(True),
                        lambda: None)
    engine = _Engine(tier="managed", upstream=upstream)
    ups = routing.Upstreams(Config(), {"fake": engine}, budget=fake, store=store)
    ups.acquire(_route(_hub_model("fake/m")))
    assert fake.admitted == ["fake/m"]
    assert started == [True]
    assert store.get("fake/m") == Footprint(30, 600, "measured")


# ------------------------------------------------------------- unload re-checks


def test_unload_skips_a_router_resident_that_went_busy() -> None:
    """The last-moment recheck under the condition lock spares a new lease."""
    import threading
    from llamactl import gateway_supervisor as gs

    calls: list[str] = []
    controller = SimpleNamespace(
        condition=threading.Condition(), active={"busy-model": 1},
        backend=SimpleNamespace(unload=calls.append, cfg=Config()))
    server = SimpleNamespace(controller=controller)
    r = Residency("llamacpp", "busy-model", 1, 0, "reported", 60, True)
    assert gs._unload(server, r) is False
    assert calls == []
    controller.active.clear()
    assert gs._unload(server, r) is True
    assert calls == ["busy-model"]


def test_upstreams_stop_reports_busy_slots() -> None:
    """`stop` keeps a slot with a lease in flight, so `_unload` skips it."""
    ups = routing.Upstreams(Config(), {"fake": _Engine()})
    ups.acquire(_route(_hub_model("fake/m")))
    assert ups.stop("fake/m") == "busy"
    ups.release(_route(_hub_model("fake/m")))
    assert ups.stop("fake/m") == "attached"

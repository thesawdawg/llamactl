"""Engine guide cards: every known engine has one; verdicts follow hardware."""
from __future__ import annotations

from llamactl import engines
from llamactl.engines.cards import CARDS
from llamactl.hardware import GB, Device, Host


def _host(*backends: str, vram: float = 0, ram: float = 0,
          unified: bool = False) -> Host:
    """A host with one device per backend, `vram`/`ram` in GB each."""
    gpus = [Device.of(b.upper() + "0", b, vram * GB, vram * GB) for b in backends]
    return Host(gpus=gpus, ram_total=int(ram * GB), unified=unified)


def test_every_known_engine_has_a_card() -> None:
    """The guide covers the whole engine list, later phases included."""
    assert set(CARDS) == set(engines.KNOWN)
    assert all(c.blurb and c.strengths and c.models for c in CARDS.values())


def test_ik_follows_the_ram_vs_vram_balance() -> None:
    """ik is recommended when RAM can spill past VRAM, not on big-VRAM hosts."""
    spill = _host("cuda", vram=16, ram=32)
    assert CARDS["ik_llamacpp"].verdict(spill)[0] is True
    big_vram = _host("cuda", vram=64, ram=32)
    assert CARDS["ik_llamacpp"].verdict(big_vram)[0] is False
    cpu_only = _host(ram=32)
    assert CARDS["ik_llamacpp"].verdict(cpu_only)[0] is True


def test_vendor_and_memory_gates() -> None:
    """Vendor locks and memory floors decide tabby, lemonade and strata."""
    nvidia = _host("cuda", vram=24, ram=48)
    amd = _host("rocm", vram=24, ram=48)
    assert CARDS["tabby"].verdict(nvidia)[0] is True
    assert CARDS["tabby"].verdict(amd)[0] is False
    assert CARDS["lemonade"].verdict(amd)[0] is True
    assert CARDS["lemonade"].verdict(nvidia)[0] is False
    assert CARDS["strata"].verdict(_host("cuda", vram=16, ram=48))[0] is True
    assert CARDS["strata"].verdict(_host("cuda", vram=8, ram=16))[0] is False

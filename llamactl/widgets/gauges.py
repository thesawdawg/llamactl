"""ResourceGauges: one-line VRAM/RAM meters for the header area."""
from __future__ import annotations

from textual.app import ComposeResult
from textual.widget import Widget
from textual.widgets import Label, ProgressBar

from ..hardware import Host


class ResourceGauges(Widget):
    """VRAM and RAM usage bars; yellow over 80%, red over 95%.

    Args:
        compact: Drop the " G" suffix and decimals so the bars fit a narrow slot.
    """

    def __init__(self, *args, compact: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._compact = compact

    DEFAULT_CSS = """
    ResourceGauges { height: 1; layout: horizontal; }
    ResourceGauges Label { width: auto; padding: 0 1; }
    ResourceGauges ProgressBar { width: 1fr; height: 1; padding-top: 0; }
    ResourceGauges ProgressBar.warn Bar > .bar--bar { color: $warning; }
    ResourceGauges ProgressBar.danger Bar > .bar--bar { color: $error; }
    """

    def compose(self) -> ComposeResult:
        yield Label("VRAM", id="g_vram_label")
        yield ProgressBar(id="g_vram", total=100, show_eta=False, show_percentage=False)
        yield Label("RAM", id="g_ram_label")
        yield ProgressBar(id="g_ram", total=100, show_eta=False, show_percentage=False)

    def update_host(self, host: Host) -> None:
        """Refresh both bars from a host snapshot.

        Args:
            host: Host resource snapshot.
        """
        for name, total, used in (("vram", host.vram_total, host.vram_total - host.vram_free),
                                  ("ram", host.ram_total, host.ram_total - host.ram_free)):
            bar = self.query_one(f"#g_{name}", ProgressBar)
            lbl = self.query_one(f"#g_{name}_label", Label)
            if not total:
                bar.display = lbl.display = False
                continue
            bar.display = lbl.display = True
            frac = used / total
            fmt = "{:.0f}/{:.0f} GB" if self._compact else "{:.1f}/{:.1f} G"
            lbl.update(f"{name.upper()} " +
                       fmt.format(used / 1e9, total / 1e9))
            bar.update(total=total, progress=used)
            bar.set_class(frac > 0.95, "danger")
            bar.set_class(0.8 < frac <= 0.95, "warn")

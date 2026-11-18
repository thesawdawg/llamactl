"""The A4 'Signal' theme: neutral ink, green for live state, violet for data.

The hex constants are importable so views can colour `rich` markup with the same
palette the theme's CSS variables give widgets.
"""
from textual.theme import Theme

INK = "#060709"        # app canvas
SURFACE = "#0e1014"    # top/bottom bars
RAISED = "#181b22"     # chips, selected rows
LINE = "#262b35"       # card borders, gauge track
TEXT = "#f1f3f5"
MUTED = "#8b93a1"      # captions, key hints
FAINT = "#4a5160"      # dimmest text, idle rows
LIVE = "#3ee6a0"       # running/loaded/focused/primary
LIVE_BG = "#0b3d2a"    # filled "live" pill
LIVE_FG = "#c9ffe6"
ON_LIVE = "#002716"    # text on a solid LIVE chip
DATA = "#a79bff"       # numbers, URLs, code
SEL = "#322e52"        # focused/selected row: dark tint of DATA, never "live"
WARN = "#ffc857"
ERROR = "#ff6b6b"

SIGNAL = Theme(
    name="a4-signal",
    primary=LIVE,
    secondary="#43d3e8",
    accent=DATA,
    warning=WARN,
    error=ERROR,
    success=LIVE,
    foreground=TEXT,
    background=INK,
    surface=SURFACE,
    panel=RAISED,
    boost=RAISED,
    dark=True,
    variables={
        "line": LINE,
        "muted": MUTED,
        "faint": FAINT,
        "sel": SEL,
        "live-bg": LIVE_BG,
        "live-fg": LIVE_FG,
        "on-live": ON_LIVE,
    },
)

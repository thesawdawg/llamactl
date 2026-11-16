"""Render the A2 home concept to SVG: each palette, live and first-run states."""
import asyncio
from pathlib import Path

from concept_a2_home import THEMES, HomeApp, HomeConfirm

OUT = Path(__file__).parent
# File prefix per theme; themes not listed render as home_<theme>.
PREFIX = {"signal": "a4_signal"}
SIZES = {"wide": (120, 36), "narrow": (72, 30), "modal": (100, 30), "first_run": (120, 36)}


async def shoot(theme: str, tag: str) -> None:
    """Export one SVG.

    Args:
        theme: A key of `THEMES`.
        tag: A key of `SIZES`; ``modal`` adds the confirm, ``first_run`` the empty state.
    """
    app = HomeApp(theme, first_run=tag == "first_run")
    async with app.run_test(size=SIZES[tag]) as pilot:
        await pilot.pause(0.2)
        if tag == "modal":
            await app.push_screen(HomeConfirm())
            await pilot.pause(0.2)
        (OUT / f"{PREFIX.get(theme, f'home_{theme}')}_{tag}.svg").write_text(
            app.export_screenshot(title=f"{'A4 · ' if theme in PREFIX else ''}llamactl · {theme} · {tag}"))


async def main() -> None:
    """Render every theme at every size."""
    for theme in THEMES:
        for tag in SIZES:
            await shoot(theme, tag)
        print(f"{PREFIX.get(theme, f'home_{theme}')}: {len(SIZES)} shots")


if __name__ == "__main__":
    asyncio.run(main())

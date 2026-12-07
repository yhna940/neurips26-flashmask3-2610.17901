"""Shared look for the Manim scenes (hero GIF and explainer figures).

Dark 3Blue1Brown surface. The method colours are the page's (style.css), validated as a
categorical palette on #1c1c1c with the dataviz validate_palette check, so a method has
the same colour in the GIF, the videos, and the charts.
"""

from __future__ import annotations

import json
from pathlib import Path

from manim import Text

BG = "#1c1c1c"
PANEL = "#262626"
# Methods (same as style.css)
FLASHMASK = "#d97706"
FLEX = "#ec4899"
MAGI = "#16a34a"
FA3 = "#a78bfa"
FM3 = "#3b82f6"
# Tile classes in the mask figures
ATTEND = "#3b82f6"      # a query-key pair that is computed
MASKED = "#3f3f46"      # a masked pair
SKIP = "#27272a"        # a fully masked tile: never loaded
PARTIAL = "#fbbf24"     # a partially masked tile: computed, then masked
UNMASKED = "#22c55e"    # an unmasked tile: computed, no mask needed
GRAY = "#a3a3a3"
LABEL = "#ececec"
WHITE = "#ffffff"
FONT = "DejaVu Sans"

HERE = Path(__file__).resolve().parent


def load() -> dict:
    """explainer/data.js, which build_data.py generates from results/."""
    text = (HERE / "data.js").read_text(encoding="utf-8")
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def txt(s: str, size: float = 24, color: str = LABEL, weight: str = "NORMAL") -> Text:
    return Text(s, font=FONT, font_size=size, color=color, weight=weight)

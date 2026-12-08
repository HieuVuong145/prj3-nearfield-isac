"""Shared look of the demo: colours (from experiments.plotstyle) and Plotly styling."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from experiments.plotstyle import ALGO_COLOR, INK, INK2, SURFACE

# Same stops as plotstyle.SEQ (single-hue blue, light -> dark) and a neutral ramp for maps
# on which the algorithm colours sit.
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_GRAY = ["#f4f4f2", "#dcdbd7", "#bdbcb7", "#9a9994", "#73726d", "#4b4a46", "#262523"]
NEAR_C, FAR_C = ALGO_COLOR["P1"], ALGO_COLOR["B1-r"]   # categorical slots 1 and 2
SYMBOL = {"P1": "circle", "B1-r": "square", "B1": "triangle-up", "B3": "diamond",
          "SBL": "triangle-down", "SOMP": "cross", "B0": "x", "B1-r-LS": "star"}
ALGO_LABEL = {"B1-r": "B1-r (MUSIC 2D)", "B3": "B3 (FFT-MUSIC)", "P1": "P1 (đề xuất)",
              "SOMP": "SOMP", "SBL": "M-SBL"}
GRID = "#e4e3df"
NA_FILL = "#ecebe7"

__all__ = ["ALGO_COLOR", "ALGO_LABEL", "FAR_C", "GRID", "INK", "INK2", "NA_FILL", "NEAR_C",
           "SEQ_BLUE", "SEQ_GRAY", "SURFACE", "SYMBOL", "db", "scale", "style"]


def scale(stops: list[str]) -> list[list]:
    return [[i / (len(stops) - 1), c] for i, c in enumerate(stops)]


def style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=dict(color=INK, size=13), margin=dict(l=60, r=20, t=50, b=50),
                      hoverlabel=dict(bgcolor="white", font_color=INK))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=INK2, tickcolor=INK2)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=INK2, tickcolor=INK2)
    return fig


def db(g: np.ndarray, floor: float = -30.0) -> np.ndarray:
    """Normalised gain |a^H w| / N -> power in dB, floored."""
    return np.maximum(20 * np.log10(np.maximum(g, 1e-12)), floor)

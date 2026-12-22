"""Shared visual theme: white surface, one brass accent colour (validated for contrast on white)."""
from __future__ import annotations

import plotly.graph_objects as go

SURFACE = "#FFFFFF"
PANEL = "#F4F5F7"
GRID = "#E4E7EB"
TEXT = "#1A1D21"
MUTED = "#5B6370"
CONTEXT = "#8A919C"   # neutral gray for context marks only (3.2:1 on white)
ACCENT = "#8F6A1E"    # the single accent: dark brass, 4.9:1 on white; passes lightness/chroma checks
ACCENT_FILL = "rgba(143,106,30,0.14)"  # the accent as a light fill for ranges
SERIES2 = "#3A4049"   # dark neutral for a second compared series (10.5:1 on white)
LINE = "#D9DDE3"      # borders and hairlines
FONT = "Barlow, Rupee, -apple-system, Segoe UI, Roboto, sans-serif"
HEAD_FONT = "Barlow Semi Condensed, Rupee, -apple-system, Segoe UI, Roboto, sans-serif"


def style(fig: go.Figure, title: str | None = None, height: int = 460) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=TEXT, size=13),
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=17, family=HEAD_FONT)) if title else None,
        margin=dict(l=10, r=20, t=80 if title else 30, b=40),
        height=height,
        hoverlabel=dict(bgcolor=PANEL, bordercolor=GRID, font=dict(color=TEXT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED))
    return fig

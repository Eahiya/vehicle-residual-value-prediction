"""Shared visual theme: dark graphite surface, one accent colour (validated for contrast)."""
from __future__ import annotations

import plotly.graph_objects as go

SURFACE = "#16181C"
PANEL = "#1E2126"
GRID = "#2A2E35"
TEXT = "#E6E8EB"
MUTED = "#9AA0A8"
CONTEXT = "#7D8590"   # neutral gray for context marks only
ACCENT = "#C0953F"    # the single accent (passes lightness/chroma/contrast checks on SURFACE)
FONT = "Barlow, Rupee, -apple-system, Segoe UI, Roboto, sans-serif"
HEAD_FONT = "Barlow Semi Condensed, Rupee, -apple-system, Segoe UI, Roboto, sans-serif"


def style(fig: go.Figure, title: str | None = None, height: int = 460) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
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

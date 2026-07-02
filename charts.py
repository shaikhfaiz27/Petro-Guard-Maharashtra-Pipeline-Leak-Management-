"""
Maharashtra Petroleum Pipeline Monitoring — AI Dashboard
=========================================================
charts.py   Plotly chart factory + small HTML helpers (KPI cards).
"""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go


# ════════════════════════════════════════════════════════════════
# CHART FACTORY
# ════════════════════════════════════════════════════════════════

class Charts:
    TPL   = "plotly_white"
    BLUE  = "#2563eb"
    DARK  = "#1e293b"
    PAPER = "rgba(0,0,0,0)"

    @classmethod
    def gauge(cls, value: float, title: str, lo=33, hi=66) -> go.Figure:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=value,
            title={"text": title, "font": {"size": 15, "color": cls.DARK}},
            number={"font": {"size": 32, "color": cls.DARK}, "suffix": ""},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": cls.DARK,
                         "tickfont": {"color": cls.DARK}},
                "bar": {"color": cls.BLUE},
                "bgcolor": "rgba(0,0,0,0.03)",
                "steps": [
                    {"range": [0, lo],  "color": "rgba(34,197,94,0.25)"},
                    {"range": [lo, hi], "color": "rgba(245,158,11,0.25)"},
                    {"range": [hi, 100],"color": "rgba(239,68,68,0.25)"},
                ],
            },
        ))
        fig.update_layout(
            height=260, margin=dict(l=20, r=20, t=50, b=10),
            paper_bgcolor=cls.PAPER, font_color=cls.DARK)
        return fig

    @classmethod
    def bar(cls, df, x, y, title, color_map=None) -> go.Figure:
        kwargs = {}
        if color_map:
            kwargs["color"] = x
            kwargs["color_discrete_map"] = color_map
        else:
            kwargs["color_discrete_sequence"] = px.colors.sequential.Blues_r
        fig = px.bar(df, x=x, y=y, title=title, template=cls.TPL,
                     text=y, **kwargs)
        fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside",
                          textfont_color=cls.DARK)
        fig.update_layout(paper_bgcolor=cls.PAPER, plot_bgcolor=cls.PAPER,
                          height=400, showlegend=False, font_color=cls.DARK)
        return fig

    @classmethod
    def pie(cls, values, names, title, color_map=None) -> go.Figure:
        fig = px.pie(values=values, names=names, hole=0.48, title=title,
                     template=cls.TPL,
                     color=names,
                     color_discrete_map=color_map or {})
        fig.update_traces(textinfo="label+percent+value", textposition="outside",
                          textfont_color=cls.DARK)
        fig.update_layout(paper_bgcolor=cls.PAPER, height=400,
                          showlegend=False, font_color=cls.DARK)
        return fig

    @classmethod
    def line(cls, df, x, y, title, color=None) -> go.Figure:
        fig = px.line(df, x=x, y=y, title=title, template=cls.TPL,
                      markers=True,
                      color=color,
                      color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(paper_bgcolor=cls.PAPER, plot_bgcolor=cls.PAPER,
                          height=380, font_color=cls.DARK)
        return fig

    @classmethod
    def scatter(cls, df, x, y, title, color=None, size=None) -> go.Figure:
        fig = px.scatter(df, x=x, y=y, title=title, template=cls.TPL,
                         color=color, size=size, opacity=0.65,
                         color_discrete_sequence=px.colors.qualitative.Safe)
        fig.update_layout(paper_bgcolor=cls.PAPER, plot_bgcolor=cls.PAPER,
                          height=400, font_color=cls.DARK)
        return fig

    @classmethod
    def treemap(cls, df, path, values, title) -> go.Figure:
        fig = px.treemap(df, path=path, values=values, title=title,
                         color_continuous_scale="RdYlGn_r",
                         color=values,
                         template=cls.TPL)
        fig.update_layout(paper_bgcolor=cls.PAPER, height=420,
                          font_color=cls.DARK)
        return fig


# ════════════════════════════════════════════════════════════════
# KPI CARD helper
# ════════════════════════════════════════════════════════════════

def kpi(icon: str, value: str, label: str, variant: str = "neutral") -> str:
    return (
        f'<div class="kpi-card kpi-{variant}">'
        f'<div class="kpi-icon">{icon}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-label">{label}</div>'
        f'</div>'
    )
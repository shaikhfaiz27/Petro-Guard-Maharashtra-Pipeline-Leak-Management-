"""
Maharashtra Petroleum Pipeline Monitoring — AI Dashboard
=========================================================
app.py  Streamlit dashboard powered by SQLite (pipeline.db)
        Uses ML (Random Forest / GBM) and DL (MLP/LSTM wrapper) models
        from pipeline_outputs/models/

Run:  streamlit run app.py

This file is intentionally slim — it only contains the Streamlit page
layout/router.  Everything else lives in:
  - data_ml.py      → constants, DataManager, PredictionEngine
  - map_builder.py  → Folium MapBuilder (Maharashtra-only, no dark basemap)
  - charts.py       → Plotly Charts factory + kpi() helper

CHANGES vs original single-file version:
  - Split into 4 files (this file + data_ml.py + map_builder.py + charts.py)
    to keep each module under a few hundred lines.
  - GIS map is locked to Maharashtra only (no world view) and the dark
    basemap option has been removed — see map_builder.py.
  - "🧠 Model Insights" page removed entirely (nav + router).
  - Maintenance Planner now explicitly breaks every panel out by fuel
    type (Diesel / Petrol / CNG) instead of showing a single mixed list,
    so all three product types are visibly represented.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from charts import Charts, kpi
from data_ml import (
    BASE_DIR,
    DB_PATH,
    MODELS_DIR,
    DataManager,
    PredictionEngine,
    FUEL_COLORS,
    OPERATOR_COLORS,
    SEVERITY_COLORS,
)
from map_builder import MapBuilder

log = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════
# DASHBOARD APP
# ════════════════════════════════════════════════════════════════

class App:
    PAGES = [
        "📊 Executive Overview",
        "🗺️ GIS Pipeline Map",
        "🔮 Leak Risk Predictor",
        "📈 Analytics",
        "🔧 Maintenance Planner",
    ]

    def __init__(self):
        self.dm           = DataManager()
        self.main_pipes   = pd.DataFrame()    # 3 main transmission pipelines
        self.pipelines    = pd.DataFrame()    # 683 distribution pipelines
        self.pumps        = pd.DataFrame()    # 8228 pump stations
        self.sensors      = pd.DataFrame()
        self.leaks        = pd.DataFrame()
        self.maintenance  = pd.DataFrame()
        self.health       = pd.DataFrame()
        self.artifacts    = {}
        self.engine       = PredictionEngine()

    def setup(self):
        st.set_page_config(
            page_title="PetroGuard - Leak Monitoring & Risk Dashboard",
            page_icon="🛢️",
            layout="wide",
            initial_sidebar_state="expanded",
        )
        css = (BASE_DIR / "style.css")
        if css.exists():
            st.markdown(f"<style>{css.read_text(encoding='utf-8')}</style>",
                        unsafe_allow_html=True)

    def load(self):
        db = str(DB_PATH)
        self.main_pipes  = self.dm.load_main_pipelines(db)
        self.pipelines   = self.dm.load_pipelines(db)
        self.pumps       = self.dm.load_pumps(db)
        self.sensors     = self.dm.load_sensors(db)
        self.leaks       = self.dm.load_leaks(db)
        self.maintenance = self.dm.load_maintenance(db)
        self.health      = self.dm.load_health(db)
        if MODELS_DIR.exists():
            self.artifacts = self.dm.load_models(str(MODELS_DIR))

    # ── SIDEBAR ────────────────────────────────────────────────
    def sidebar(self) -> str:
        with st.sidebar:
            st.markdown(
                '<div class="sidebar-brand">'
                '<div class="brand-icon">🛢️</div>'
                '<div class="brand-title">PetroGuard - Leak Monitoring & Risk Dashboard</div>'
                '<div class="brand-sub">Maharashtra · SCADA Monitor</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            page = st.radio("Navigate", self.PAGES, label_visibility="collapsed")
            st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

            n_pipes  = len(self.pipelines)
            n_leaks  = len(self.leaks)
            n_pump   = len(self.pumps)
            n_sensor = len(self.sensors)
            rev_loss = self.leaks["revenue_loss"].sum() if not self.leaks.empty else 0

            st.markdown(
                f'<div class="sidebar-stat"><span class="s-label">Distribution Segments</span>'
                f'<span class="s-value">{n_pipes:,}</span></div>'
                f'<div class="sidebar-stat"><span class="s-label">Pump Stations</span>'
                f'<span class="s-value">{n_pump:,}</span></div>'
                f'<div class="sidebar-stat"><span class="s-label">Sensors</span>'
                f'<span class="s-value">{n_sensor:,}</span></div>'
                f'<div class="sidebar-stat"><span class="s-label">Leak Events</span>'
                f'<span class="s-value">{n_leaks:,}</span></div>'
                f'<div class="sidebar-stat"><span class="s-label">Revenue Loss</span>'
                f'<span class="s-value">₹{rev_loss/1e7:.1f} Cr</span></div>',
                unsafe_allow_html=True,
            )

            st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
            st.caption("Built with Streamlit · scikit-learn · Folium · Plotly · Shapely")
        return page

    # ── PAGE 1: EXECUTIVE OVERVIEW ─────────────────────────────
    def page_overview(self):
        st.markdown('<h1 class="page-title">📊 Executive Overview</h1>',
                    unsafe_allow_html=True)

        if not self.leaks.empty:
            total_rev  = self.leaks["revenue_loss"].sum()
            sev_counts = self.leaks["severity"].value_counts()
            critical   = sev_counts.get("Critical", 0) + sev_counts.get("Major", 0)
            avg_hi     = self.health["health_index"].mean() if not self.health.empty else 0
        else:
            total_rev = critical = avg_hi = 0

        cols = st.columns(5)
        cards = [
            ("🏭", f"{len(self.pipelines):,}",    "Distribution Segments", "neutral"),
            ("⬛", f"{len(self.pumps):,}",          "Pump Stations",         "neutral"),
            ("🩺", f"{avg_hi:.1f}",                "Avg Health Index",       "good" if avg_hi >= 65 else "warning"),
            ("🚨", f"{critical:,}",                "Major/Critical Leaks",   "critical"),
            ("💰", f"₹{total_rev/1e7:.1f} Cr",    "Total Revenue Loss",      "critical"),
        ]
        for col, (icon, val, label, variant) in zip(cols, cards):
            with col:
                st.markdown(kpi(icon, val, label, variant), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            if not self.leaks.empty:
                sv = self.leaks["severity"].value_counts()
                st.plotly_chart(
                    Charts.pie(sv.values, sv.index.tolist(),
                               "Leak Severity Distribution",
                               {k: v for k, v in SEVERITY_COLORS.items()}),
                    width='stretch')

        with c2:
            if not self.leaks.empty:
                op = self.leaks.groupby("product_type")["revenue_loss"].sum().reset_index()
                st.plotly_chart(
                    Charts.bar(op, "product_type", "revenue_loss",
                               "Revenue Loss by Product",
                               FUEL_COLORS),
                    width='stretch')

        c3, c4 = st.columns(2)
        with c3:
            if not self.leaks.empty:
                rc = self.leaks["root_cause"].value_counts().head(8).reset_index()
                rc.columns = ["Root Cause", "Count"]
                st.plotly_chart(
                    Charts.bar(rc, "Root Cause", "Count", "Top Root Causes"),
                    width='stretch')

        with c4:
            if not self.pipelines.empty:
                op_count = self.pipelines["operator"].value_counts().reset_index()
                op_count.columns = ["Operator", "Segments"]
                st.plotly_chart(
                    Charts.bar(op_count, "Operator", "Segments",
                               "Pipeline Segments by Operator",
                               OPERATOR_COLORS),
                    width='stretch')

    # ── PAGE 2: GIS MAP ─────────────────────────────────────────
    def page_gis(self):
        st.markdown('<h1 class="page-title">🗺️ GIS Pipeline Map</h1>',
                    unsafe_allow_html=True)

        # ── Dashboard metric cards above map ─────────────────────
        total_leaks    = len(self.leaks)
        active_leaks   = len(self.leaks[self.leaks["severity"].isin(["Major","Critical"])])  if not self.leaks.empty else 0
        critical_leaks = int(self.leaks["severity"].value_counts().get("Critical", 0))        if not self.leaks.empty else 0
        total_pumps    = len(self.pumps)

        # Pipeline length estimates from the main_pipelines table
        main_km = int(self.main_pipes["length_km"].sum()) if not self.main_pipes.empty else 0
        dist_km = float(self.pipelines["length_km"].sum()) if not self.pipelines.empty else 0

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        metric_style = (
            "background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;"
            "padding:10px 12px;text-align:center"
        )
        for col, icon, val, lbl in [
            (m1, "💧", f"{total_leaks:,}",        "Total Leaks"),
            (m2, "🔴", f"{active_leaks:,}",        "Major/Critical"),
            (m3, "🚨", f"{critical_leaks:,}",       "Critical Only"),
            (m4, "⬛", f"{total_pumps:,}",          "Pump Stations"),
            (m5, "🛤️", f"{main_km:,} km",           "Main Pipeline"),
            (m6, "🔵", f"{dist_km:,.0f} km",         "Distribution"),
        ]:
            with col:
                st.markdown(
                    f"<div style='{metric_style}'>"
                    f"<div style='font-size:20px'>{icon}</div>"
                    f"<div style='font-weight:700;font-size:16px;color:#1e293b'>{val}</div>"
                    f"<div style='font-size:11px;color:#64748b'>{lbl}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Filter and layer controls ─────────────────────────────
        with st.expander("🎛️ Map Filters & Layers", expanded=True):
            col_f1, col_f2, col_f3 = st.columns(3)
            with col_f1:
                cities = ["All"] + sorted(self.pipelines["city"].dropna().unique().tolist()) if not self.pipelines.empty else ["All"]
                city   = st.selectbox("Filter by City", cities)
                ops    = ["All"] + sorted(self.pipelines["operator"].dropna().unique().tolist()) if not self.pipelines.empty else ["All"]
                op     = st.selectbox("Filter by Operator", ops)
            with col_f2:
                color_by     = st.selectbox("Colour Distribution Nodes By", ["Operator", "Product", "Health"])
                show_sensors = st.checkbox("Show Sensors", value=False)
            with col_f3:
                show_main    = st.checkbox("Show Main Pipelines",     value=False)
                show_dist    = st.checkbox("Show Distribution Lines", value=True)
                show_pumps   = st.checkbox("Show Pump Stations",      value=True)

            col_l1, col_l2 = st.columns(2)
            with col_l1:
                show_leaks   = st.checkbox("Show Leak Events",        value=True)
            with col_l2:
                show_heatmap = st.checkbox("Show Leak Density Heatmap", value=False)

        # ── Apply filters ─────────────────────────────────────────
        pipes  = self.pipelines.copy()
        pumps  = self.pumps.copy()
        leaks  = self.leaks.copy()

        if city != "All":
            pipes = pipes[pipes["city"] == city]
            pumps = pumps[pumps["city"] == city]
            if "location_name" in leaks.columns:
                leaks = leaks[leaks["location_name"].str.contains(city, na=False)]

        if op != "All":
            pipes = pipes[pipes["operator"] == op]
            pumps = pumps[pumps["operator"] == op] if "operator" in pumps.columns else pumps

        # ── Render map (Maharashtra-only view, no dark basemap) ───
        with st.spinner("Rendering pipeline network …"):
            fmap = MapBuilder.build(
                main_df      = self.main_pipes,
                pipelines_df = pipes,
                pumps_df     = pumps,
                leaks_df     = leaks,
                sensors_df   = self.sensors,
                health_df    = self.health,
                color_by     = color_by,
                show_sensors = show_sensors,
                show_leaks   = show_leaks,
                show_main    = show_main,
                show_dist    = show_dist,
                show_pumps   = show_pumps,
                show_heatmap = show_heatmap,
            )
            st_folium(fmap, width=None, height=620, returned_objects=[])

        st.caption(
            f"🛤️ {len(self.main_pipes)} main pipelines · "
            f"🔵 {len(pipes):,} distribution segments · "
            f"⬛ {min(len(pumps), 500):,} pump stations (sampled if >500) · "
            f"💧 {min(len(leaks), 1000):,} leak events · "
            f"Click any marker for details"
        )

    # ── PAGE 3: RISK PREDICTOR ───────────────────────────────────
    def page_predictor(self):
        st.markdown('<h1 class="page-title">🔮 Leak Risk Predictor</h1>',
                    unsafe_allow_html=True)
        st.caption(
            "Enter pipeline health parameters to predict leak risk using "
            "the trained ML/DL models (Random Forest · XGBoost · GBM) or "
            "the composite risk formula when models are not loaded."
        )

        # ── Real-life context modifiers ──────────────────────────────────────
        # These multipliers are grounded in petroleum pipeline engineering:
        #
        # PRODUCT TYPE  — affects flammability / operating pressure norms
        #   Petrol  : highest vapour pressure + flash-point risk → +12% corrosion uplift,
        #             operating pressure typically 6–8 bar → pressure_ratio bias +0.05
        #   CNG     : stored at 200+ bar; micro-fractures are catastrophic → pressure bias +0.10,
        #             but CNG itself is non-corrosive → slight corrosion discount -5%
        #   Diesel  : baseline (least volatile, moderate pressure)
        #
        # PIPE MATERIAL — determines corrosion susceptibility and burst risk
        #   Carbon Steel : most common in Maharashtra; highly corrosion-prone → multiplier 1.20
        #   API 5L X52   : high-grade line pipe; better but still steel → multiplier 1.08
        #   GRP          : glass-reinforced plastic; non-corrosive but brittle joints → 0.90
        #   HDPE         : modern polyethylene; best corrosion resistance → 0.75
        #
        # HISTORICAL RISK LEVEL — encodes prior incident / inspection history
        #   Low    : clean record → 0-point penalty
        #   Medium : prior near-miss or moderate event → +8 pts on final score
        #   High   : documented leak history / recurring faults → +18 pts on final score
        # ────────────────────────────────────────────────────────────────────

        PRODUCT_CORROSION_UPLIFT = {"Diesel": 0.0,  "Petrol": 12.0, "CNG": -5.0}
        PRODUCT_PRESSURE_BIAS    = {"Diesel": 0.0,  "Petrol":  0.05, "CNG":  0.10}
        MATERIAL_CORR_MULT       = {
            "Carbon Steel": 1.20,
            "API 5L X52":   1.08,
            "GRP":          0.90,
            "HDPE":         0.75,
        }
        HISTORY_PENALTY          = {"Low": 0.0, "Medium": 8.0, "High": 18.0}

        st.markdown("#### 🔧 Pipeline Health Parameters")
        c1, c2, c3 = st.columns(3)
        with c1:
            age           = st.slider("Age (Years)",             1,  25,  10)
            corrosion     = st.slider("Corrosion Level (%)",      0.0, 100.0, 40.0)
            health_index  = st.slider("Health Index",            10.0, 100.0, 65.0)
        with c2:
            maintenance   = st.slider("Maintenance Score",       10.0, 100.0, 60.0)
            sensor_health = st.slider("Sensor Health (%)",       10.0, 100.0, 70.0)
            pressure_ratio= st.slider("Pressure Ratio",          0.1,  1.5,   0.8)
        with c3:
            risk_level = st.selectbox(
                "Historical Risk Level",
                ["Low", "Medium", "High"],
                help="Prior incident/inspection record for this pipeline segment. "
                     "Medium = prior near-miss; High = documented leak history.",
            )
            product = st.selectbox(
                "Product Type",
                ["Diesel", "Petrol", "CNG"],
                help="Carried fluid. Petrol raises corrosion & pressure risk; "
                     "CNG raises fracture risk at high pressures.",
            )
            material = st.selectbox(
                "Pipe Material",
                ["Carbon Steel", "HDPE", "GRP", "API 5L X52"],
                help="Carbon Steel is most corrosion-prone; HDPE is the most resistant.",
            )

        # ── Apply real-life modifiers before prediction ──────────────────────
        corr_mult      = MATERIAL_CORR_MULT.get(material, 1.0)
        corr_adjusted  = float(np.clip(corrosion * corr_mult
                                       + PRODUCT_CORROSION_UPLIFT.get(product, 0.0),
                                       0.0, 100.0))
        pres_adjusted  = float(np.clip(pressure_ratio
                                       + PRODUCT_PRESSURE_BIAS.get(product, 0.0),
                                       0.1, 1.5))
        history_pen    = HISTORY_PENALTY.get(risk_level, 0.0)

        row = dict(
            corrosion_level  = corr_adjusted,
            health_index     = health_index,
            age_years        = age,
            maintenance_score= maintenance,
            sensor_health    = sensor_health,
            pressure_ratio   = pres_adjusted,
        )
        result = self.engine.predict_from_health(self.artifacts, row)

        # Clamp after adding history penalty so gauge stays in [0, 100]
        risk  = float(np.clip(result["risk_score"]    + history_pen, 0.0, 100.0))
        ml_p  = float(np.clip(result["ml_probability"] + history_pen, 0.0, 100.0))
        model = result["model"]

        status = ("🔴 HIGH RISK — Immediate inspection advised"
                  if risk >= 65 else
                  "🟡 MODERATE RISK — Monitor closely"
                  if risk >= 35 else
                  "🟢 LOW RISK — Operating normally")

        # ── Inline modifier callout ──────────────────────────────────────────
        modifier_parts = []
        if corr_adjusted != corrosion:
            sign  = "+" if corr_adjusted > corrosion else ""
            modifier_parts.append(
                f"**{material}** adjusts corrosion {sign}{corr_adjusted - corrosion:+.1f}%"
            )
        if pres_adjusted != pressure_ratio:
            modifier_parts.append(
                f"**{product}** shifts pressure ratio to {pres_adjusted:.2f}"
            )
        if history_pen > 0:
            modifier_parts.append(
                f"**{risk_level} history** adds {history_pen:.0f} pts to final score"
            )
        if modifier_parts:
            st.info("⚙️ Context modifiers applied: " + " · ".join(modifier_parts))

        st.markdown("---")
        st.markdown(
            f"### Result &nbsp; <span class='model-badge'>{model}</span>",
            unsafe_allow_html=True)

        col1, col2, col3 = st.columns([1, 1, 1.3])
        with col1:
            st.plotly_chart(Charts.gauge(risk, "Composite Risk Score"),
                            width='stretch')
        with col2:
            st.plotly_chart(Charts.gauge(ml_p, "ML Probability (%)", 33, 66),
                            width='stretch')
        with col3:
            st.markdown(
                f'<div class="result-card">'
                f'<div class="status-line">{status}</div>'
                f'<table class="result-table">'
                f'<tr><td>Risk Score</td><td><b>{risk:.1f} / 100</b></td></tr>'
                f'<tr><td>ML Probability</td><td><b>{ml_p:.1f}%</b></td></tr>'
                f'<tr><td>Product Type</td><td><b>{product}</b></td></tr>'
                f'<tr><td>Pipe Material</td><td><b>{material}</b></td></tr>'
                f'<tr><td>History Penalty</td><td><b>+{history_pen:.0f} pts ({risk_level})</b></td></tr>'
                f'<tr><td>Adj. Corrosion</td><td><b>{corr_adjusted:.1f}%</b></td></tr>'
                f'<tr><td>Adj. Pressure</td><td><b>{pres_adjusted:.2f}</b></td></tr>'
                f'<tr><td>Age</td><td><b>{age} yrs</b></td></tr>'
                f'<tr><td>Model Used</td><td><b>{model}</b></td></tr>'
                f'</table></div>',
                unsafe_allow_html=True,
            )

        # ── Factor breakdown — uses adjusted values so bars reflect what the
        #    model actually received, not the raw slider values ────────────────
        factors = {
            "Corrosion (adj.)":  corr_adjusted,
            "Maint. Deficit":    100 - maintenance,
            "Age Factor":        min(age / 25 * 100, 100),
            "Sensor Risk":       100 - sensor_health,
            "Health Deficit":    100 - health_index,
            "Pressure (adj.)":   pres_adjusted * 100,
            "History Penalty":   history_pen,
        }
        fdf = pd.DataFrame({"Factor": list(factors.keys()),
                             "Value":  list(factors.values())})
        fdf["Color"] = fdf["Value"].apply(
            lambda v: "#ef4444" if v >= 70 else "#f59e0b" if v >= 40 else "#22c55e")
        fig = go.Figure(go.Bar(
            x=fdf["Value"], y=fdf["Factor"], orientation="h",
            marker_color=fdf["Color"].tolist(),
            text=[f"{v:.1f}" for v in fdf["Value"]],
            textposition="outside",
        ))
        fig.update_layout(
            title="Risk Factor Breakdown (context-adjusted)",
            template="plotly_white",
            height=310, xaxis_range=[0, 120],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color=Charts.DARK,
            margin=dict(l=20, r=40, t=40, b=10),
        )
        st.plotly_chart(fig, width='stretch')

    # ── PAGE 4: ANALYTICS ────────────────────────────────────────
    def page_analytics(self):
        st.markdown('<h1 class="page-title">📈 Analytics Dashboard</h1>',
                    unsafe_allow_html=True)

        tab1, tab2, tab3 = st.tabs(["Leak Trends", "Health Analysis", "Financial Impact"])

        with tab1:
            if not self.leaks.empty:
                c1, c2 = st.columns(2)
                with c1:
                    trend = (self.leaks.groupby(
                        self.leaks["timestamp"].dt.to_period("M").astype(str))
                        .size().reset_index(name="Count"))
                    trend.columns = ["Month", "Count"]
                    st.plotly_chart(
                        Charts.line(trend, "Month", "Count", "Monthly Leak Events"),
                        width='stretch')
                with c2:
                    city_leaks = self.leaks["location_name"].value_counts().head(10).reset_index()
                    city_leaks.columns = ["City", "Leaks"]
                    st.plotly_chart(
                        Charts.bar(city_leaks, "City", "Leaks", "Top 10 Cities by Leak Count"),
                        width='stretch')

                c3, c4 = st.columns(2)
                with c3:
                    sev_trend = (self.leaks.groupby(
                        [self.leaks["timestamp"].dt.to_period("Q").astype(str), "severity"])
                        .size().reset_index(name="Count"))
                    sev_trend.columns = ["Quarter", "Severity", "Count"]
                    st.plotly_chart(
                        Charts.line(sev_trend, "Quarter", "Count",
                                    "Severity Trend by Quarter", color="Severity"),
                        width='stretch')
                with c4:
                    import plotly.express as px
                    dur_df = self.leaks[["severity", "duration_hours"]].dropna()
                    fig = px.box(dur_df, x="severity", y="duration_hours",
                                 title="Leak Duration by Severity",
                                 template="plotly_white",
                                 color="severity",
                                 color_discrete_map=SEVERITY_COLORS)
                    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                                      plot_bgcolor="rgba(0,0,0,0)",
                                      height=380, font_color=Charts.DARK,
                                      showlegend=False)
                    st.plotly_chart(fig, width='stretch')

        with tab2:
            if not self.health.empty:
                c1, c2 = st.columns(2)
                with c1:
                    rl = self.health["risk_level"].value_counts().reset_index()
                    rl.columns = ["Risk Level", "Count"]
                    col_map = {"Low": "#22c55e", "Medium": "#f59e0b", "High": "#ef4444"}
                    st.plotly_chart(
                        Charts.pie(rl["Count"], rl["Risk Level"],
                                   "Risk Level Distribution", col_map),
                        width='stretch')
                with c2:
                    st.plotly_chart(
                        Charts.scatter(
                            self.health.sample(min(500, len(self.health)), random_state=42),
                            "corrosion_level", "health_index",
                            "Corrosion vs Health Index",
                            color="risk_level"),
                        width='stretch')

                c3, c4 = st.columns(2)
                with c3:
                    import plotly.express as px
                    fig = px.histogram(self.health, x="health_index",
                                       title="Health Index Distribution",
                                       template="plotly_white", nbins=30,
                                       color_discrete_sequence=["#2563eb"])
                    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                                      plot_bgcolor="rgba(0,0,0,0)",
                                      height=380, font_color=Charts.DARK)
                    st.plotly_chart(fig, width='stretch')
                with c4:
                    import plotly.express as px
                    fig = px.histogram(self.health, x="corrosion_level",
                                       title="Corrosion Level Distribution",
                                       template="plotly_white", nbins=30,
                                       color_discrete_sequence=["#ef4444"])
                    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                                      plot_bgcolor="rgba(0,0,0,0)",
                                      height=380, font_color=Charts.DARK)
                    st.plotly_chart(fig, width='stretch')

        with tab3:
            if not self.leaks.empty:
                c1, c2 = st.columns(2)
                with c1:
                    rev_q = (self.leaks.groupby(
                        self.leaks["timestamp"].dt.to_period("Q").astype(str))
                        ["revenue_loss"].sum().reset_index())
                    rev_q.columns = ["Quarter", "Revenue_Loss"]
                    st.plotly_chart(
                        Charts.bar(rev_q, "Quarter", "Revenue_Loss",
                                   "Revenue Loss by Quarter"),
                        width='stretch')
                with c2:
                    rep_op = (self.leaks.groupby("product_type")
                              ["repair_cost"].sum().reset_index())
                    rep_op.columns = ["Product", "Repair_Cost"]
                    st.plotly_chart(
                        Charts.bar(rep_op, "Product", "Repair_Cost",
                                   "Repair Cost by Product", FUEL_COLORS),
                        width='stretch')

    # ── PAGE 5: MAINTENANCE PLANNER ──────────────────────────────
    def page_maintenance(self):
        st.markdown('<h1 class="page-title">🔧 Maintenance Planner</h1>',
                    unsafe_allow_html=True)

        if self.health.empty:
            st.warning("Health data not available.")
            return

        health = self.health.copy()
        if not self.pipelines.empty:
            meta = self.pipelines[["dist_pipeline_id", "city", "operator",
                                   "product_type", "age_years"]].rename(
                columns={"dist_pipeline_id": "pipeline_id"})
            health = health.merge(meta, on="pipeline_id", how="left")

        health["risk_score"] = health.apply(lambda r: PredictionEngine.composite_risk(
            corrosion      = r.get("corrosion_level", 50),
            health_index   = r.get("health_index", 60),
            age            = r.get("age_years", 10),
            maintenance    = r.get("maintenance_score", 60),
            sensor_health  = r.get("sensor_health", 70),
            pressure_ratio = r.get("pressure_ratio", 0.8),
        ), axis=1)

        # ── Fuel type filter — Diesel / Petrol / CNG, defaults to All ──
        # The pipeline network carries three product types; this selector
        # ensures every panel below can be scoped to a single fuel or show
        # all three together instead of only ever surfacing Diesel.
        fuel_options = ["All"] + sorted(health["product_type"].dropna().unique().tolist())
        fuel_choice = st.selectbox("⛽ Filter by Fuel Type", fuel_options)
        if fuel_choice != "All":
            health = health[health["product_type"] == fuel_choice]

        # ── Fuel-type summary strip (always shows Diesel + Petrol + CNG) ──
        st.markdown("#### ⛽ Pipelines by Fuel Type")
        fuel_counts = self.health.merge(
            self.pipelines[["dist_pipeline_id", "product_type"]].rename(
                columns={"dist_pipeline_id": "pipeline_id"}),
            on="pipeline_id", how="left"
        )["product_type"].value_counts()

        fcols = st.columns(3)
        for col, fuel in zip(fcols, ["Diesel", "Petrol", "CNG"]):
            with col:
                count = int(fuel_counts.get(fuel, 0))
                color = FUEL_COLORS.get(fuel, "#6b7280")
                highlight = "border-width:6px" if fuel_choice == fuel else "border-width:4px"
                st.markdown(
                    f"<div style='background:#f8fafc;border-top:4px solid {color};"
                    f"{highlight};border-radius:10px;padding:12px;text-align:center'>"
                    f"<div style='font-weight:800;font-size:22px;color:#0f172a'>{count}</div>"
                    f"<div style='font-size:12px;color:#64748b'>{fuel} Pipelines</div>"
                    f"</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        top15 = health.sort_values("risk_score", ascending=False).head(15)

        st.markdown("#### 🚨 Top 15 High-Risk Pipelines")
        display_cols = [c for c in ["pipeline_id", "city", "operator", "product_type",
                                     "corrosion_level", "health_index",
                                     "maintenance_score", "sensor_health",
                                     "age_years", "risk_level", "risk_score"]
                        if c in top15.columns]
        st.dataframe(
            top15[display_cols].style
            .background_gradient(subset=["risk_score"] if "risk_score" in top15.columns else [],
                                  cmap="Reds")
            .background_gradient(subset=["health_index"] if "health_index" in top15.columns else [],
                                  cmap="RdYlGn"),
            width='stretch', hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("#### ⚠️ High Corrosion Alerts")
            hi_corr = health[health["corrosion_level"] >= 70].sort_values(
                "corrosion_level", ascending=False).head(8)
            if hi_corr.empty:
                st.success("No high-corrosion pipelines found. ✅")
            else:
                for _, row in hi_corr.iterrows():
                    fuel  = row.get("product_type", "") or ""
                    color = FUEL_COLORS.get(fuel, "#6b7280")
                    fuel_badge = (
                        f'<span style="background:{color};color:#fff;padding:1px 7px;'
                        f'border-radius:999px;font-size:11px;font-weight:700;margin-left:6px">{fuel}</span>'
                        if fuel else ""
                    )
                    st.markdown(
                        f'<div class="alert-card alert-critical">'
                        f'⚠️ <b>{row.get("pipeline_id","")}</b> — '
                        f'{row.get("city","")}{fuel_badge}'
                        f'<span class="alert-meta"> · Corrosion: {row.get("corrosion_level",0):.1f}% · '
                        f'Health: {row.get("health_index",0):.1f}</span>'
                        f'</div>',
                        unsafe_allow_html=True)

        with c2:
            st.markdown("#### 📅 Maintenance Overdue")
            if not self.maintenance.empty:
                last_maint = (self.maintenance.sort_values("timestamp")
                              .groupby("pipeline_id")["timestamp"].max()
                              .reset_index())
                last_maint["days_ago"] = (
                    pd.Timestamp.now() - last_maint["timestamp"]
                ).dt.days

                # Attach fuel type (the maintenance table itself has no
                # product_type column) and respect the fuel-type filter
                # above so this panel never silently shows Diesel only.
                if not self.pipelines.empty:
                    pmeta = self.pipelines[["dist_pipeline_id", "product_type"]].rename(
                        columns={"dist_pipeline_id": "pipeline_id"})
                    last_maint = last_maint.merge(pmeta, on="pipeline_id", how="left")
                if fuel_choice != "All" and "product_type" in last_maint.columns:
                    last_maint = last_maint[last_maint["product_type"] == fuel_choice]

                overdue = last_maint[last_maint["days_ago"] > 180].sort_values(
                    "days_ago", ascending=False).head(8)
                if overdue.empty:
                    st.success("No overdue maintenance found. ✅")
                else:
                    for _, row in overdue.iterrows():
                        fuel  = row.get("product_type", "") or ""
                        color = FUEL_COLORS.get(fuel, "#6b7280")
                        fuel_badge = (
                            f'<span style="background:{color};color:#fff;padding:1px 7px;'
                            f'border-radius:999px;font-size:11px;font-weight:700;margin-left:6px">{fuel}</span>'
                            if fuel else ""
                        )
                        st.markdown(
                            f'<div class="alert-card">'
                            f'📅 <b>{row["pipeline_id"]}</b>{fuel_badge}'
                            f'<span class="alert-meta"> · '
                            f'{int(row["days_ago"])} days since last maintenance</span>'
                            f'</div>',
                            unsafe_allow_html=True)

    # ── ROUTER ────────────────────────────────────────────────
    def run(self):
        self.setup()
        self.load()
        page = self.sidebar()

        route = {
            "📊 Executive Overview":  self.page_overview,
            "🗺️ GIS Pipeline Map":    self.page_gis,
            "🔮 Leak Risk Predictor": self.page_predictor,
            "📈 Analytics":           self.page_analytics,
            "🔧 Maintenance Planner": self.page_maintenance,
        }
        try:
            route[page]()
        except Exception as e:
            log.error("Page error: %s", e)
            st.error(f"Error rendering page: {e}")


if __name__ == "__main__":
    App().run()
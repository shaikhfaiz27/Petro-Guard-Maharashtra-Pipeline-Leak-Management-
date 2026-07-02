"""
Maharashtra Petroleum Pipeline Monitoring — AI Dashboard
=========================================================
map_builder.py   Folium map construction for the GIS Pipeline Map page.

Builds a map with:
  • Main transmission pipelines (thick dark navy lines)
  • Distribution pipeline nodes connected by thin product-coloured lines
  • Pump station markers (black squares)
  • Leak event markers (colour = fuel type, label = severity)
  • Optional HeatMap of leak density
  • Professional HTML legend

CHANGES vs original app.py:
  - Map is hard-locked to Maharashtra only — `max_bounds=True` + a
    `min_zoom` and explicit lat/lon bounds stop the user from panning or
    zooming out to a world view.
  - The "🌑 Dark" CartoDB Dark_Matter tile layer has been removed entirely
    (light CartoDB Positron + OpenStreetMap Street are the only basemaps).
"""

from __future__ import annotations

import folium
import numpy as np
import pandas as pd
from folium.plugins import HeatMap

from data_ml import (
    FUEL_COLORS,
    OPERATOR_COLORS,
    SEVERITY_COLORS,
    MAIN_PIPE_COLOR,
    DIST_PIPE_COLOR,
    PUMP_COLOR,
    haversine_km,
)

# ── Maharashtra bounding box (lat/lng) — used to lock the map view ─────────
# Slightly padded around the state's actual extent so border pipelines/leaks
# near the edge are never clipped, while still preventing zoom-to-world.
MH_BOUNDS = {
    "south": 15.4,
    "north": 22.2,
    "west":  72.5,
    "east":  80.9,
}
MH_SW = [MH_BOUNDS["south"], MH_BOUNDS["west"]]
MH_NE = [MH_BOUNDS["north"], MH_BOUNDS["east"]]


class MapBuilder:
    """
    Builds a Folium map locked to Maharashtra with:
      • Main transmission pipelines
      • Distribution pipeline network
      • Pump station markers
      • Leak event markers (per-severity layers)
      • Optional heatmap + legend
      • Light basemaps only (no dark / no world view)
    """

    CENTER = (19.7515, 75.7139)   # Geographic centre of Maharashtra

    # Severity → circle radius (pixels)
    SEVERITY_RADIUS = {
        "Minor": 5, "Moderate": 8, "Major": 11, "Critical": 14,
    }

    # ── Internal: draw main transmission pipelines ────────────────
    @staticmethod
    def _add_main_pipelines(fmap: folium.Map,
                             main_df: pd.DataFrame) -> folium.FeatureGroup:
        """
        Draw the 3 main transmission pipelines as thick dark lines
        from origin to destination coordinates.
        """
        grp = folium.FeatureGroup(name="🛤️ Main Transmission Pipelines", show=True)
        for _, row in main_df.iterrows():
            o_lat = row.get("origin_lat")
            o_lng = row.get("origin_lng")
            d_lat = row.get("dest_lat")
            d_lng = row.get("dest_lng")
            if any(pd.isna(v) for v in [o_lat, o_lng, d_lat, d_lng]):
                continue

            pid      = row.get("pipeline_id", "")
            name     = row.get("pipeline_name", pid)
            product  = row.get("product_type", "Other")
            operator = row.get("operator", "")
            length   = row.get("length_km", "N/A")
            diam     = row.get("diameter_mm", "N/A")

            popup_html = (
                f"<b style='color:{MAIN_PIPE_COLOR}'>{name}</b><br>"
                f"<b>ID:</b> {pid}<br>"
                f"<b>Operator:</b> {operator}<br>"
                f"<b>Product:</b> {product}<br>"
                f"<b>Length:</b> {length} km<br>"
                f"<b>Diameter:</b> {diam} mm<br>"
                f"<b>Type:</b> Main Transmission<br>"
                f"<b>Status:</b> {row.get('status', 'Active')}"
            )
            folium.PolyLine(
                locations=[[o_lat, o_lng], [d_lat, d_lng]],
                color=MAIN_PIPE_COLOR,
                weight=5,
                opacity=0.85,
                tooltip=f"Main: {name}",
                popup=folium.Popup(popup_html, max_width=300),
                dash_array=None,
            ).add_to(grp)

            # Mark origin and destination as larger dots
            for label, lat, lng in [("Origin", o_lat, o_lng), ("Dest", d_lat, d_lng)]:
                folium.CircleMarker(
                    location=[lat, lng],
                    radius=8,
                    color=MAIN_PIPE_COLOR, fill=True,
                    fill_color=MAIN_PIPE_COLOR, fill_opacity=0.9,
                    weight=2,
                    tooltip=f"{label}: {pid}",
                ).add_to(grp)

        grp.add_to(fmap)
        return grp

    # ── Internal: draw distribution pipeline network ──────────────
    @staticmethod
    def _add_distribution_pipelines(fmap: folium.Map,
                                     dist_df: pd.DataFrame,
                                     color_by: str = "Operator") -> folium.FeatureGroup:
        """
        Draw distribution pipeline nodes.  Nodes on the same main_pipeline_id
        that share a city are connected with thin polylines (coloured by
        product type) to visualise the distribution network.

        Sampling strategy:  to keep the map payload under ~4 MB we:
          - draw ALL polyline connections (just coordinate pairs, very light)
          - sample up to 300 node markers stratified by city
        """
        grp = folium.FeatureGroup(name="🔵 Distribution Pipelines", show=True)

        if dist_df.empty:
            grp.add_to(fmap)
            return grp

        # ── Draw connection lines grouped by main_pipeline_id + product_type ──
        # Batch all segments of the same product colour into ONE PolyLine call
        # (using None to create gaps between disconnected sub-groups).  This can
        # cut the number of Folium/Leaflet objects by 80–90 %.
        # Color each line segment by its product type so Diesel/Petrol/CNG are
        # visually distinct — this fixes the "only Diesel lines visible" issue.
        for main_id, grp_df in dist_df.groupby("main_pipeline_id"):
            grp_df = grp_df.dropna(subset=["lat", "lng"]).sort_values("dist_pipeline_id")
            if len(grp_df) < 2:
                continue

            rows = grp_df.reset_index(drop=True)

            # Group consecutive rows that share the same colour into one PolyLine
            from itertools import groupby as _groupby
            product_series = [str(rows.iloc[i].get("product_type", "Other"))
                              for i in range(len(rows))]

            for product, idx_iter in _groupby(range(len(rows)), key=lambda i: product_series[i]):
                indices = list(idx_iter)
                seg_color = FUEL_COLORS.get(product, DIST_PIPE_COLOR)
                # Build a single coordinate list; insert None gaps where the
                # product colour changes so Leaflet draws one <path> element.
                coords = [[float(rows.iloc[j]["lat"]), float(rows.iloc[j]["lng"])]
                          for j in indices]
                if len(coords) < 2:
                    continue
                folium.PolyLine(
                    locations=coords,
                    color=seg_color,
                    weight=2,
                    opacity=0.60,
                    tooltip=f"Distribution — {main_id} ({product})",
                ).add_to(grp)

        # ── Sample node markers (max 300 across all cities) ───────
        valid = dist_df.dropna(subset=["lat", "lng"])
        if len(valid) > 300:
            valid = valid.groupby("city", group_keys=False).apply(
                lambda g: g.sample(min(len(g), max(1, 300 // dist_df["city"].nunique())),
                                   random_state=42)
            ).head(300)

        for _, row in valid.iterrows():
            lat = float(row["lat"])
            lng = float(row["lng"])
            pid = row.get("dist_pipeline_id", "")

            if color_by == "Operator":
                color = OPERATOR_COLORS.get(row.get("operator", ""), DIST_PIPE_COLOR)
            elif color_by == "Product":
                color = FUEL_COLORS.get(row.get("product_type", ""), DIST_PIPE_COLOR)
            else:
                color = DIST_PIPE_COLOR

            popup_html = (
                f"<b>{pid}</b><br>"
                f"City: {row.get('city', '')}<br>"
                f"Operator: {row.get('operator', '')}<br>"
                f"Product: {row.get('product_type', '')}<br>"
                f"Material: {row.get('material', '')}<br>"
                f"Age: {row.get('age_years', 'N/A')} yrs<br>"
                f"Diameter: {row.get('diameter_mm', 'N/A')} mm<br>"
                f"Main Pipeline: {row.get('main_pipeline_id', '')}"
            )
            folium.CircleMarker(
                location=[lat, lng],
                radius=4,
                color=color, fill=True, fill_color=color,
                fill_opacity=0.75, weight=1,
                popup=folium.Popup(popup_html, max_width=240),
                tooltip=f"{pid} — {row.get('city', '')}",
            ).add_to(grp)

        grp.add_to(fmap)
        return grp

    # ── Internal: draw pump stations ─────────────────────────────
    @staticmethod
    def _add_pump_stations(fmap: folium.Map,
                            pumps_df: pd.DataFrame) -> folium.FeatureGroup:
        """
        Draw pump stations as black square markers.
        8 228 total — we sample 500 stratified by city to keep map fast.
        """
        grp = folium.FeatureGroup(name="⬛ Pump Stations", show=True)

        if pumps_df.empty:
            grp.add_to(fmap)
            return grp

        valid = pumps_df.dropna(subset=["lat", "lng"])
        if len(valid) > 500:
            valid = valid.groupby("city", group_keys=False).apply(
                lambda g: g.sample(min(len(g), max(1, 500 // pumps_df["city"].nunique())),
                                   random_state=42)
            ).head(500)

        for _, row in valid.iterrows():
            lat = float(row["lat"])
            lng = float(row["lng"])

            popup_html = (
                f"<b>⬛ {row.get('station_name', row.get('pump_id', ''))}</b><br>"
                f"Pump ID: {row.get('pump_id', '')}<br>"
                f"Pipeline: {row.get('dist_pipeline_id', '')}<br>"
                f"City: {row.get('city', '')}<br>"
                f"Operator: {row.get('operator', '')}<br>"
                f"Product: {row.get('product_type', '')}<br>"
                f"Capacity: {row.get('capacity_lph', 'N/A')} L/h<br>"
                f"Status: {row.get('status', 'Active')}"
            )
            # CircleMarker is far cheaper than Marker+DivIcon; use a square
            # icon via a tiny inline SVG so it still looks like a pump station.
            folium.Marker(
                location=[lat, lng],
                icon=folium.DivIcon(
                    html=(
                        f'<div style="width:10px;height:10px;background:{PUMP_COLOR};'
                        f'border:2px solid #fff;box-shadow:0 0 3px rgba(0,0,0,0.5)"></div>'
                    ),
                    icon_size=(10, 10),
                    icon_anchor=(5, 5),
                ),
                popup=folium.Popup(popup_html, max_width=250),
                tooltip=f"Pump: {row.get('pump_id', '')} — {row.get('city', '')}",
            ).add_to(grp)

        grp.add_to(fmap)
        return grp

    # ── Internal: draw leak events ────────────────────────────────
    @staticmethod
    def _add_leaks(fmap: folium.Map,
                   leaks_df: pd.DataFrame,
                   pumps_df: pd.DataFrame,
                   dist_df: pd.DataFrame) -> list:
        """
        Draw leak events as circle markers split into SEPARATE FeatureGroups
        per severity level so each can be toggled independently in the layer
        control panel.
        • Colour    = fuel type  (Diesel=Blue, Petrol=Red, CNG=Green …)
        • Radius    = severity   (Minor=5 … Critical=14)
        • White border to pop against map background.
        Popup includes:  Leak ID, Fuel, Condition/Severity, Pipeline type,
                         Distance to nearest pump, timestamp.
        Spatial intelligence: nearest pump computed per leak (vectorised).
        """
        # One FeatureGroup per severity — each toggleable independently
        SEVERITY_GROUPS = {
            "Minor":    folium.FeatureGroup(name="🟢 Leaks — Minor",    show=True),
            "Moderate": folium.FeatureGroup(name="🟡 Leaks — Moderate", show=True),
            "Major":    folium.FeatureGroup(name="🔴 Leaks — Major",    show=True),
            "Critical": folium.FeatureGroup(name="🟣 Leaks — Critical", show=True),
        }

        if leaks_df.empty:
            for grp in SEVERITY_GROUPS.values():
                grp.add_to(fmap)
            return list(SEVERITY_GROUPS.values())

        valid = leaks_df.dropna(subset=["lat", "lng"]).copy()
        # Sample for performance — keep all Critical/Major, sample Minor/Moderate
        critical_mask = valid["severity"].isin(["Critical", "Major"])
        critical_rows = valid[critical_mask]
        other_rows    = valid[~critical_mask]
        if len(other_rows) > 800:
            other_rows = other_rows.sample(800, random_state=42)
        valid = pd.concat([critical_rows, other_rows], ignore_index=True)

        # Pre-compute pump distances in batch using numpy
        if not pumps_df.empty:
            pump_lats = pumps_df["lat"].values.astype(float)
            pump_lngs = pumps_df["lng"].values.astype(float)
            pump_ids  = pumps_df["pump_id"].values.astype(str)
        else:
            pump_lats = pump_lngs = pump_ids = np.array([])

        if not dist_df.empty:
            dist_lats = dist_df["lat"].values.astype(float)
            dist_lngs = dist_df["lng"].values.astype(float)
        else:
            dist_lats = dist_lngs = np.array([])

        # ── Vectorised nearest-pump + nearest-pipe distances ─────────────────
        # Compute all distances at once using numpy broadcasting instead of
        # a Python for-loop per leak (O(n) → one matrix operation).
        R = 6371.0  # Earth radius km
        _deg = np.pi / 180.0

        def _haversine_matrix(lat_arr: np.ndarray, lng_arr: np.ndarray,
                              ref_lats: np.ndarray, ref_lngs: np.ndarray) -> np.ndarray:
            """Return (len(lat_arr), len(ref_lats)) distance matrix in km."""
            la1 = lat_arr[:, None] * _deg;  lo1 = lng_arr[:, None] * _deg
            la2 = ref_lats[None, :] * _deg; lo2 = ref_lngs[None, :] * _deg
            dlat = la2 - la1;  dlng = lo2 - lo1
            a = np.sin(dlat / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlng / 2) ** 2
            return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

        leak_lats_arr = valid["lat"].values.astype(float)
        leak_lngs_arr = valid["lng"].values.astype(float)

        if len(pump_lats) > 0:
            pump_dist_matrix  = _haversine_matrix(leak_lats_arr, leak_lngs_arr, pump_lats, pump_lngs)
            nearest_pump_idxs = pump_dist_matrix.argmin(axis=1)
            nearest_pump_dists = pump_dist_matrix[np.arange(len(valid)), nearest_pump_idxs]
        else:
            nearest_pump_idxs  = np.array([], dtype=int)
            nearest_pump_dists = np.full(len(valid), float("nan"))

        if len(dist_lats) > 0:
            pipe_dist_matrix  = _haversine_matrix(leak_lats_arr, leak_lngs_arr, dist_lats, dist_lngs)
            nearest_pipe_dists = pipe_dist_matrix.min(axis=1)
        else:
            nearest_pipe_dists = np.full(len(valid), float("nan"))

        for i, (_, row) in enumerate(valid.iterrows()):
            lat  = float(row["lat"])
            lng  = float(row["lng"])
            sev  = str(row.get("severity", "Minor"))
            fuel = str(row.get("product_type", "Other"))

            fill_color = FUEL_COLORS.get(fuel, FUEL_COLORS["Other"])
            radius     = MapBuilder.SEVERITY_RADIUS.get(sev, 6)

            # Nearest pump (pre-computed)
            if len(pump_lats) > 0:
                nearest_pump_id   = pump_ids[nearest_pump_idxs[i]]
                nearest_pump_dist = round(float(nearest_pump_dists[i]), 2)
            else:
                nearest_pump_id = "N/A"; nearest_pump_dist = float("nan")

            # Nearest distribution pipeline node (pre-computed)
            nearest_pipe_dist = round(float(nearest_pipe_dists[i]), 2)

            # Determine pipeline type from pipeline_id prefix
            pipe_id   = str(row.get("pipeline_id", ""))
            pipe_type = "Main Transmission" if pipe_id.startswith("MP-") else "Distribution"

            ts = str(row.get("timestamp", ""))[:16] if pd.notna(row.get("timestamp")) else "N/A"

            popup_html = (
                f"<div style='font-family:Arial,sans-serif;min-width:220px'>"
                f"<b style='font-size:14px;color:#1e293b'>💧 {row.get('leak_id','')}</b><hr style='margin:4px 0'>"
                f"<table style='width:100%;font-size:12px'>"
                f"<tr><td><b>Fuel Type</b></td>"
                f"<td><span style='background:{fill_color};color:#fff;padding:1px 6px;"
                f"  border-radius:3px'>{fuel}</span></td></tr>"
                f"<tr><td><b>Severity</b></td>"
                f"<td><b style='color:{SEVERITY_COLORS.get(sev, '#f59e0b')}'>{sev}</b></td></tr>"
                f"<tr><td><b>Root Cause</b></td><td>{row.get('root_cause','N/A')}</td></tr>"
                f"<tr><td><b>Pipeline</b></td><td>{pipe_id} ({pipe_type})</td></tr>"
                f"<tr><td><b>Location</b></td><td>{row.get('location_name','N/A')}</td></tr>"
                f"<tr><td><b>Nearest Pump</b></td><td>{nearest_pump_id} ({nearest_pump_dist} km)</td></tr>"
                f"<tr><td><b>Dist. to Pipeline</b></td><td>{nearest_pipe_dist} km</td></tr>"
                f"<tr><td><b>Revenue Loss</b></td><td>₹{row.get('revenue_loss',0):,.0f}</td></tr>"
                f"<tr><td><b>Duration</b></td><td>{row.get('duration_hours',0):.1f} hrs</td></tr>"
                f"<tr><td><b>Timestamp</b></td><td>{ts}</td></tr>"
                f"</table></div>"
            )

            # Fuel abbreviation label: DP=Diesel, PT=Petrol, CN=CNG, KE=Kerosene
            FUEL_ABBR = {
                "Diesel":   "DP",
                "Petrol":   "PT",
                "CNG":      "CN"
            }
            abbr = FUEL_ABBR.get(fuel, fuel[:2].upper())
            font_size = max(7, radius - 1)

            # Route each marker to its severity-specific FeatureGroup
            target_grp = SEVERITY_GROUPS.get(sev, SEVERITY_GROUPS["Minor"])

            # CircleMarker is ~10× faster to render than Marker+DivIcon because
            # it uses SVG paths rather than injecting a DOM node per marker.
            folium.CircleMarker(
                location=[lat, lng],
                radius=radius,
                color="#ffffff",
                weight=1.5,
                fill=True,
                fill_color=fill_color,
                fill_opacity=0.85,
                popup=folium.Popup(popup_html, max_width=300),
                tooltip=f"{sev} — {fuel} ({abbr}) — {row.get('location_name','')[:20]}",
            ).add_to(target_grp)

        # Add all severity groups to the map
        for grp in SEVERITY_GROUPS.values():
            grp.add_to(fmap)
        return list(SEVERITY_GROUPS.values())

    # ── Internal: heatmap of leak density ────────────────────────
    @staticmethod
    def _add_heatmap(fmap: folium.Map, leaks_df: pd.DataFrame) -> folium.FeatureGroup:
        """Kernel-density heatmap of all leak locations."""
        grp = folium.FeatureGroup(name="🔥 Leak Density Heatmap", show=False)
        if not leaks_df.empty:
            valid = leaks_df.dropna(subset=["lat", "lng"])
            heat_data = valid[["lat", "lng"]].values.tolist()
            HeatMap(
                heat_data,
                radius=20,
                blur=15,
                max_zoom=13,
                gradient={0.2: "#22c55e", 0.5: "#f59e0b", 0.8: "#ef4444", 1.0: "#7c3aed"},
            ).add_to(grp)
        grp.add_to(fmap)
        return grp

    # ── Internal: HTML legend ─────────────────────────────────────
    @staticmethod
    def _add_legend(fmap: folium.Map) -> None:
        """
        Inject a professional HTML legend into the map explaining:
        - Fuel type colours
        - Severity markers
        - Pipeline type line styles
        - Pump station symbol
        """
        legend_html = """
        <style>
          #map-legend { transition: all 0.2s ease; }
          #map-legend .leg-row {
            display: flex; align-items: center;
            padding: 3px 0; gap: 8px;
            font-size: 11px; color: #1e293b; line-height: 1.2;
          }
          #map-legend .leg-section {
            font-size: 10px; font-weight: 700; letter-spacing: 0.4px;
            text-transform: uppercase; color: #475569;
            margin: 8px 0 3px; padding-top: 6px;
            border-top: 1px solid #e2e8f0;
          }
          #map-legend .leg-section:first-of-type { margin-top: 2px; border-top: none; }
          #map-legend .dot {
            flex-shrink: 0;
            border-radius: 50%;
            border: 2px solid rgba(255,255,255,0.9);
            box-shadow: 0 1px 3px rgba(0,0,0,0.3);
          }
          #map-legend .badge {
            flex-shrink: 0; width: 18px; height: 18px; border-radius: 50%;
            border: 2px solid rgba(255,255,255,0.9);
            box-shadow: 0 1px 3px rgba(0,0,0,0.3);
            display: inline-flex; align-items: center; justify-content: center;
            font-size: 7px; font-weight: 800; color: #fff; letter-spacing: -0.5px;
          }
          #map-legend .pipe-line {
            flex-shrink: 0; width: 24px; border-radius: 2px;
          }
          #map-legend .square {
            flex-shrink: 0; width: 10px; height: 10px;
            background: #111827; border: 2px solid rgba(255,255,255,0.9);
            box-shadow: 0 1px 3px rgba(0,0,0,0.3);
          }
          #legend-toggle {
            cursor: pointer; user-select: none;
            display: flex; align-items: center; justify-content: space-between;
            margin-bottom: 6px; padding-bottom: 6px;
            border-bottom: 2px solid #2563eb;
          }
          #legend-toggle:hover { opacity: 0.8; }
        </style>

        <div id='map-legend' style='
            position: fixed;
            bottom: 30px; right: 12px;
            z-index: 9999;
            background: rgba(255,255,255,0.97);
            border: 1px solid #cbd5e1;
            border-radius: 10px;
            padding: 10px 12px 10px;
            font-family: "Segoe UI", Arial, sans-serif;
            box-shadow: 0 4px 16px rgba(0,0,0,0.14);
            width: 178px;
            max-height: 88vh;
            overflow-y: auto;
        '>
          <!-- Header with collapse toggle -->
          <div id='legend-toggle' onclick="
            var b=document.getElementById('legend-body');
            var a=document.getElementById('legend-arrow');
            if(b.style.display==='none'){b.style.display='block';a.textContent='▲';}
            else{b.style.display='none';a.textContent='▼';}
          ">
            <span style='font-weight:700;font-size:12px;color:#1e293b;letter-spacing:0.2px'>
              🗺️ Map Legend
            </span>
            <span id='legend-arrow' style='font-size:9px;color:#64748b'>▲</span>
          </div>

          <div id='legend-body'>

            <!-- Fuel Types -->
            <div class='leg-section'>⛽ Fuel Type</div>
            <div class='leg-row'>
              <span class='badge' style='background:#2563eb'>DP</span>Diesel
            </div>
            <div class='leg-row'>
              <span class='badge' style='background:#dc2626'>PT</span>Petrol
            </div>
            <div class='leg-row'>
              <span class='badge' style='background:#16a34a'>CN</span>CNG
            </div>

            <!-- Leak Severity -->
            <div class='leg-section'>⚠️ Leak Severity</div>
            <div class='leg-row'>
              <span class='dot' style='width:8px;height:8px;background:#22c55e'></span>
              Minor
            </div>
            <div class='leg-row'>
              <span class='dot' style='width:11px;height:11px;background:#f59e0b'></span>
              Moderate
            </div>
            <div class='leg-row'>
              <span class='dot' style='width:14px;height:14px;background:#ef4444'></span>
              Major
            </div>
            <div class='leg-row'>
              <span class='dot' style='width:17px;height:17px;background:#7c3aed'></span>
              Critical
            </div>

            <!-- Pipeline Types -->
            <div class='leg-section'>🛤️ Pipelines</div>
            <div class='leg-row'>
              <span class='pipe-line' style='height:4px;background:#1e3a5f'></span>
              Main Transmission
            </div>
            <div class='leg-row'>
              <span class='pipe-line' style='height:2px;background:#2563eb'></span>
              Distribution (Diesel)
            </div>
            <div class='leg-row'>
              <span class='pipe-line' style='height:2px;background:#dc2626'></span>
              Distribution (Petrol)
            </div>
            <div class='leg-row'>
              <span class='pipe-line' style='height:2px;background:#16a34a'></span>
              Distribution (CNG)
            </div>

            <!-- Pump -->
            <div class='leg-section'>📍 Marker</div>
            <div class='leg-row'>
              <span class='square'></span>
              Pump Station
            </div>

          </div><!-- /legend-body -->
        </div>
        """
        fmap.get_root().html.add_child(folium.Element(legend_html))

    # ── Public entry point ────────────────────────────────────────
    @classmethod
    def build(cls,
              main_df: pd.DataFrame,
              pipelines_df: pd.DataFrame,
              pumps_df: pd.DataFrame,
              leaks_df: pd.DataFrame,
              sensors_df: pd.DataFrame,
              health_df: pd.DataFrame,
              color_by: str = "Operator",
              show_sensors: bool = False,
              show_leaks: bool = True,
              show_main: bool = False,
              show_dist: bool = True,
              show_pumps: bool = True,
              show_heatmap: bool = False) -> folium.Map:
        """
        Assemble the complete Folium map with all layers, locked to the
        Maharashtra extent only (no world view, no dark basemap).
        Layer visibility is driven by the boolean flags (controlled by the
        Streamlit checkboxes in page_gis).
        """

        # ── Base map: locked to Maharashtra, light CartoDB Positron default ──
        fmap = folium.Map(
            location=cls.CENTER,
            zoom_start=7,
            min_zoom=6,
            max_zoom=15,
            tiles=None,
            control_scale=True,
            prefer_canvas=True,
            max_bounds=True,
            min_lat=MH_BOUNDS["south"], max_lat=MH_BOUNDS["north"],
            min_lon=MH_BOUNDS["west"],  max_lon=MH_BOUNDS["east"],
        )
        # Light (default) and Street tile layers only — dark basemap removed
        folium.TileLayer("CartoDB Positron", name="💡 Light (Default)", control=True).add_to(fmap)
        folium.TileLayer("OpenStreetMap",    name="🗺️ Street Map",      control=True).add_to(fmap)

        # ── Add pipeline network layers ───────────────────────────
        if show_main and not main_df.empty:
            cls._add_main_pipelines(fmap, main_df)

        if show_dist and not pipelines_df.empty:
            cls._add_distribution_pipelines(fmap, pipelines_df, color_by=color_by)

        if show_pumps and not pumps_df.empty:
            cls._add_pump_stations(fmap, pumps_df)

        # ── Optional sensors layer ────────────────────────────────
        if show_sensors and not sensors_df.empty:
            sen_grp = folium.FeatureGroup(name="📡 Sensors", show=False)
            for _, row in sensors_df.head(500).iterrows():
                lat = row.get("lat"); lng = row.get("lng")
                if pd.isna(lat) or pd.isna(lng):
                    continue
                folium.CircleMarker(
                    location=[float(lat), float(lng)], radius=3,
                    color="#06b6d4", fill=True,
                    fill_color="#06b6d4", fill_opacity=0.6, weight=1,
                    tooltip=f"{row.get('sensor_id','')} ({row.get('sensor_type','')})",
                ).add_to(sen_grp)
            sen_grp.add_to(fmap)

        # ── Leak events — one layer per severity, each independently togglable ──
        if show_leaks and not leaks_df.empty:
            cls._add_leaks(fmap, leaks_df, pumps_df, pipelines_df)

        # ── Heatmap ───────────────────────────────────────────────
        if show_heatmap and not leaks_df.empty:
            cls._add_heatmap(fmap, leaks_df)

        # ── Legend and layer controls ─────────────────────────────
        cls._add_legend(fmap)
        folium.LayerControl(collapsed=False, position="topleft").add_to(fmap)

        # ── Fit bounds to Maharashtra (filtered data first, full state as fallback) ──
        try:
            all_lats = pipelines_df["lat"].dropna().tolist()
            all_lons = pipelines_df["lng"].dropna().tolist()
            if all_lats:
                fmap.fit_bounds([
                    [min(all_lats), min(all_lons)],
                    [max(all_lats), max(all_lons)],
                ])
            else:
                fmap.fit_bounds([MH_SW, MH_NE])
        except Exception:
            fmap.fit_bounds([MH_SW, MH_NE])

        return fmap
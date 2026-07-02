"""
Maharashtra Petroleum Pipeline Monitoring — AI Dashboard
=========================================================
data_ml.py   Data loading (SQLite) + ML/DL model loading + prediction engine.

Contains:
  - Global style/colour constants (severity, fuel, operator, pipe colours)
  - Spatial helpers (Haversine distance, nearest pump / pipeline)
  - DataManager   : cached SQLite loaders for every table
  - PredictionEngine : composite risk formula + ML model wrapper
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sqlite3
import streamlit as st

warnings.filterwarnings(
    "ignore",
    message=".*(does not have valid feature names|was fitted without feature names).*",
    category=UserWarning,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
log = logging.getLogger(__name__)

BASE_DIR   = Path(__file__).parent
MODELS_DIR = BASE_DIR / "pipeline_outputs" / "models"
DB_PATH    = BASE_DIR / "pipeline.db"

# ── Colour / style constants ────────────────────────────────────────────────
SEVERITY_COLORS = {
    "Low":      "#22c55e",
    "Medium":   "#f59e0b",
    "High":     "#ef4444",
    "Critical": "#7c3aed",
    "Minor":    "#22c55e",
    "Moderate": "#f59e0b",
    "Major":    "#ef4444",
}

# Fuel type → marker colour (distinct, colourblind-friendly)
FUEL_COLORS = {
    "Diesel":   "#2563eb",   # Blue
    "Petrol":   "#dc2626",   # Red
    "CNG":      "#16a34a",   # Green
    "Kerosene": "#ea580c",   # Orange
    "Other":    "#6b7280",   # Gray
}

OPERATOR_COLORS = {
    "IOCL":          "#1d4ed8",
    "BPCL":          "#dc2626",
    "HPCL":          "#16a34a",
    "Reliance":      "#7c3aed",
    "Nayara Energy": "#0891b2",
    "Adani Gas":     "#f59e0b",
}

# Pipeline line styles
MAIN_PIPE_COLOR  = "#1e3a5f"   # Dark navy — thick
DIST_PIPE_COLOR  = "#3b82f6"   # Medium blue — thin
PUMP_COLOR       = "#111827"   # Black square


# ════════════════════════════════════════════════════════════════
# SPATIAL HELPERS
# ════════════════════════════════════════════════════════════════

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Fast Haversine distance in km between two lat/lon points.
    Used for nearest-pump and nearest-pipeline calculations.
    """
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def nearest_pump_distance(leak_lat: float, leak_lng: float,
                           pumps_df: pd.DataFrame) -> tuple[str, float]:
    """
    Return (pump_id, distance_km) for the pump station closest to a leak point.
    Uses vectorised Haversine for speed.
    """
    if pumps_df.empty:
        return ("N/A", float("nan"))
    lats = pumps_df["lat"].values.astype(float)
    lngs = pumps_df["lng"].values.astype(float)
    dists = [haversine_km(leak_lat, leak_lng, la, lo) for la, lo in zip(lats, lngs)]
    idx = int(np.argmin(dists))
    return (str(pumps_df.iloc[idx].get("pump_id", "N/A")), round(dists[idx], 2))


def nearest_pipeline_distance(leak_lat: float, leak_lng: float,
                               pipes_df: pd.DataFrame) -> float:
    """
    Return distance_km to the nearest distribution pipeline node.
    """
    if pipes_df.empty:
        return float("nan")
    lats = pipes_df["lat"].values.astype(float)
    lngs = pipes_df["lng"].values.astype(float)
    dists = [haversine_km(leak_lat, leak_lng, la, lo) for la, lo in zip(lats, lngs)]
    return round(float(np.min(dists)), 2)


# ════════════════════════════════════════════════════════════════
# DATA MANAGER
# ════════════════════════════════════════════════════════════════

class DataManager:
    """
    Centralised data loader.  All methods use @st.cache_data so the DB
    is only queried once per session.  The _db argument is a plain string
    so Streamlit can hash it.
    """

    @staticmethod
    @st.cache_data(show_spinner="Loading main pipelines …")
    def load_main_pipelines(_db: str) -> pd.DataFrame:
        """Load the 3 main transmission pipelines (origin → destination coords)."""
        conn = sqlite3.connect(_db)
        df = pd.read_sql("SELECT * FROM main_pipelines", conn)
        conn.close()
        return df

    @staticmethod
    @st.cache_data(show_spinner="Loading distribution pipelines …")
    def load_pipelines(_db: str) -> pd.DataFrame:
        """Load all 683 distribution pipeline segments."""
        conn = sqlite3.connect(_db)
        df = pd.read_sql("SELECT * FROM distribution_pipelines", conn)
        conn.close()
        return df

    @staticmethod
    @st.cache_data(show_spinner="Loading pump stations …")
    def load_pumps(_db: str) -> pd.DataFrame:
        """Load pump stations (8 228 total; we sample for the map)."""
        conn = sqlite3.connect(_db)
        df = pd.read_sql("SELECT * FROM pump_stations", conn)
        conn.close()
        return df

    @staticmethod
    @st.cache_data(show_spinner="Loading sensor data …")
    def load_sensors(_db: str) -> pd.DataFrame:
        conn = sqlite3.connect(_db)
        df = pd.read_sql("SELECT * FROM sensors", conn)
        conn.close()
        return df

    @staticmethod
    @st.cache_data(show_spinner="Loading leak events …")
    def load_leaks(_db: str) -> pd.DataFrame:
        conn = sqlite3.connect(_db)
        df = pd.read_sql("SELECT * FROM leaks", conn)
        conn.close()
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df["month"]     = df["timestamp"].dt.month
        df["year"]      = df["timestamp"].dt.year
        return df

    @staticmethod
    @st.cache_data(show_spinner="Loading maintenance records …")
    def load_maintenance(_db: str) -> pd.DataFrame:
        conn = sqlite3.connect(_db)
        df = pd.read_sql("SELECT * FROM maintenance", conn)
        conn.close()
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        return df

    @staticmethod
    @st.cache_data(show_spinner="Loading pipeline health …")
    def load_health(_db: str) -> pd.DataFrame:
        conn = sqlite3.connect(_db)
        df = pd.read_sql(
            """SELECT h.* FROM pipeline_health h
               INNER JOIN (
                   SELECT pipeline_id, MAX(timestamp) AS ts
                   FROM pipeline_health GROUP BY pipeline_id
               ) latest ON h.pipeline_id = latest.pipeline_id AND h.timestamp = latest.ts""",
            conn)
        conn.close()
        return df

    @staticmethod
    @st.cache_resource(show_spinner="Loading ML/DL models …")
    def load_models(_models_dir: str) -> dict[str, Any]:
        import joblib
        mdir = Path(_models_dir)
        arts: dict[str, Any] = {}
        for key, fname in [
            ("rf",       "rf_model.pkl"),
            ("xgb",      "xgb_model.pkl"),
            ("lgb",      "lgb_model.pkl"),
            ("catboost", "catboost_model.pkl"),
            ("lstm",     "lstm.pkl"),
            ("bilstm",   "bilstm.pkl"),
            ("scaler",   "scaler.pkl"),
            ("imputer",  "imputer.pkl"),
            ("encoders", "le_encoders.pkl"),
        ]:
            try:
                arts[key] = joblib.load(mdir / fname)
            except Exception as e:
                log.warning("Could not load %s: %s", fname, e)
                arts[key] = None
        return arts


# ════════════════════════════════════════════════════════════════
# PREDICTION ENGINE
# ════════════════════════════════════════════════════════════════

class PredictionEngine:
    """
    Composite risk scorer + ML model wrapper.
    Mirrors feature engineering from ml.py.
    """

    RISK_WEIGHTS = {
        "corrosion":    0.28,
        "health_index": 0.25,
        "age":          0.18,
        "maintenance":  0.15,
        "sensor_health":0.09,
        "pressure":     0.05,
    }

    @classmethod
    def composite_risk(cls, corrosion: float, health_index: float,
                       age: float, maintenance: float,
                       sensor_health: float, pressure_ratio: float) -> float:
        w = cls.RISK_WEIGHTS
        corr_f   = np.clip(corrosion / 100, 0, 1)
        health_f = 1 - np.clip(health_index / 100, 0, 1)
        age_f    = np.clip(age / 25, 0, 1)
        maint_f  = 1 - np.clip(maintenance / 100, 0, 1)
        sens_f   = 1 - np.clip(sensor_health / 100, 0, 1)
        pres_f   = np.clip(pressure_ratio, 0, 1)
        score = 100 * (
            w["corrosion"]    * corr_f +
            w["health_index"] * health_f +
            w["age"]          * age_f +
            w["maintenance"]  * maint_f +
            w["sensor_health"]* sens_f +
            w["pressure"]     * pres_f
        )
        return float(np.clip(score, 0, 100))

    @classmethod
    def predict_from_health(cls, artifacts: dict, row: dict) -> dict:
        risk = cls.composite_risk(
            corrosion     = row.get("corrosion_level", 50),
            health_index  = row.get("health_index",    60),
            age           = row.get("age_years",       10),
            maintenance   = row.get("maintenance_score",60),
            sensor_health = row.get("sensor_health",   70),
            pressure_ratio= row.get("pressure_ratio",  0.8),
        )
        for key in ["rf", "xgb", "lgb", "catboost"]:
            mdl = artifacts.get(key)
            if mdl is None:
                continue
            try:
                vec = _build_feature_vector(row, artifacts)
                if vec is not None:
                    prob = float(mdl.predict_proba(vec)[0, 1])
                    return {"risk_score": risk, "ml_probability": prob * 100,
                            "model": key.upper(), "use_ml": True}
            except Exception:
                pass
        return {"risk_score": risk, "ml_probability": risk,
                "model": "Composite", "use_ml": False}


def _build_feature_vector(row: dict, artifacts: dict):
    try:
        scaler = artifacts.get("scaler")
        if scaler is None:
            return None
        feats = np.array([[
            row.get("pressure_ratio", 0.8),
            row.get("corrosion_level", 50),
            row.get("maintenance_score", 60),
            row.get("sensor_health", 70),
            row.get("health_index", 60),
            row.get("age_years", 10),
        ]], dtype=np.float32)
        return feats
    except Exception:
        return None
"""WasteOps - RR Nagar focused waste collection & fleet optimization dashboard.

Standalone Streamlit workspace for demonstration: session-scoped data,
OR-Tools CVRP route optimization, fuzzy priority scoring, and transparent
trend-based overflow estimation from telemetry history.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from math import asin, cos, radians, sin, sqrt
from uuid import uuid4

import numpy as np
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium

from person4_optimization import solve_vrp
from person3_fuzzy_logic import calculate_priority as fuzzy_priority
from wasteops_operations import (
    complete_collection as _complete_collection,
    record_telemetry as _record_telemetry,
    route_distance_for_bins as _route_distance_for_bins,
)

st.set_page_config(
    page_title="WasteOps - RR Nagar",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Design system
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { color-scheme: dark; }
    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
      font-family: 'DM Sans', sans-serif;
    }
    .stApp {
      background:
        radial-gradient(ellipse at 10% 0%, rgba(37,105,77,.18), transparent 32%),
        radial-gradient(ellipse at 95% 8%, rgba(39,94,104,.13), transparent 27%),
        #08120f;
      color: #edf5ef;
    }
    [data-testid="stHeader"] { background: rgba(8,18,15,.82); }
    [data-testid="stToolbar"], #MainMenu, footer { visibility:hidden; }
    [data-testid="stSidebar"] {
      background: linear-gradient(180deg,#0d1d17 0%,#0a1712 100%);
      border-right: 1px solid rgba(159,199,173,.12);
    }
    [data-testid="stSidebar"] > div { padding-top: 1.2rem; }
    .block-container { max-width: 1500px; padding: 1.5rem 2rem 3rem; }
    h1,h2,h3 { font-family:'Manrope',sans-serif !important; letter-spacing:-.7px; }
    h1 { font-size:2.1rem !important; font-weight:800 !important; }
    h2 { font-size:1.45rem !important; font-weight:750 !important; }
    h3 { font-size:1.05rem !important; font-weight:700 !important; }
    p, label, .stMarkdown { color:#dce9e0; }
    .brand { display:flex; align-items:center; gap:11px; padding:8px 4px 22px; }
    .brand-icon { width:42px;height:42px;border-radius:13px;display:grid;place-items:center;
      color:#082016;background:linear-gradient(145deg,#a8e6c1,#58c89a);font-size:23px;
      box-shadow:0 8px 28px rgba(73,196,141,.16); }
    .brand-name { color:#f2fbf5;font:800 19px 'Manrope',sans-serif;letter-spacing:-.7px; }
    .brand-sub { color:#86a494;font-size:10px;letter-spacing:2px;text-transform:uppercase; }
    .eyebrow { color:#8fe0b2;font-size:10px;font-weight:700;letter-spacing:2px;text-transform:uppercase; }
    .muted { color:#91a99a !important; }
    .panel { background:linear-gradient(145deg,rgba(19,42,31,.92),rgba(12,29,22,.94));
      border:1px solid rgba(169,210,185,.13);border-radius:17px;padding:18px 20px;
      box-shadow:0 16px 42px rgba(0,0,0,.12); }
    .metric-label { color:#8fa99a;font-size:11px;font-weight:600;letter-spacing:.7px;text-transform:uppercase; }
    .metric-value { color:#f2faf4;font:800 30px 'Manrope',sans-serif;margin-top:5px; }
    .metric-foot { color:#83d6a5;font-size:11px;margin-top:4px; }
    .pill { display:inline-block;border-radius:99px;padding:4px 9px;font-size:10px;
      font-weight:700;letter-spacing:.4px;background:rgba(143,224,178,.12);color:#9be8bb; }
    .section-head { display:flex;align-items:center;justify-content:space-between;margin:22px 0 12px; }
    .section-head span { color:#8fe0b2;font-size:10px;font-weight:700;letter-spacing:1.7px;text-transform:uppercase; }
    .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
      border:1px solid rgba(143,224,178,.22);border-radius:10px;background:#8fe0b2;color:#082016;
      font-weight:750;min-height:42px;transition:all .15s ease;
    }
    .stButton > button:hover,.stDownloadButton > button:hover,.stFormSubmitButton > button:hover {
      background:#b0edc9;color:#082016;border-color:#b0edc9;
    }
    .stButton > button[kind="secondary"] { background:#14271e;color:#dce9e0;border:1px solid #2c4939; }
    [data-testid="stMetric"] { background:linear-gradient(145deg,#14281f,#102219);
      border:1px solid rgba(169,210,185,.12);padding:15px 17px;border-radius:15px; }
    [data-testid="stMetricLabel"] { color:#91a99a; }
    [data-testid="stMetricValue"] { color:#f2faf4; }
    [data-testid="stDataFrame"] { border:1px solid rgba(169,210,185,.12);border-radius:12px;overflow:hidden; }
    [data-baseweb="select"] > div, [data-baseweb="input"] > div, textarea {
      background:#102219 !important;border-color:#2c4939 !important;
    }
    hr { border-color:rgba(169,210,185,.12) !important; }
    .stProgress > div > div { background:#79d8a2; }
    [data-testid="stSidebar"] .stRadio label { padding:7px 4px; }
    @media(max-width:760px) {
      .block-container { padding:1rem .85rem 2rem; }
      h1 { font-size:1.65rem !important; }
      .metric-value { font-size:25px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# RR Nagar configuration (simulated demonstration locations)
# ---------------------------------------------------------------------------
DEPOT = (12.9249, 77.5195)  # RR Nagar operations depot (approx.)
LOCALITY_CENTERS = {
    "Rajarajeshwari Nagar": (12.9249, 77.5195),
    "BEML Layout": (12.9272, 77.5271),
    "Ideal Homes Township": (12.9235, 77.5130),
    "BHEL Layout": (12.9208, 77.5280),
    "Kenchenahalli": (12.9155, 77.5190),
    "Jnanabharathi": (12.9305, 77.5095),
    "Pattanagere": (12.9185, 77.5055),
}
AREAS = list(LOCALITY_CENTERS.keys())
BIN_TYPES = ["Wet", "Dry", "Mixed"]
STATUS_NORMAL = "Normal"
STATUS_ALMOST = "Almost Full"
STATUS_FULL = "Full / Overflow Risk"

def _status_for_fill(fill_pct: float) -> str:
    if fill_pct >= 80:
        return STATUS_FULL
    if fill_pct >= 65:
        return STATUS_ALMOST
    return STATUS_NORMAL


def make_workspace() -> dict:
    """Create a simulated RR Nagar workspace (demonstration data)."""
    rng = np.random.default_rng(42)
    now = datetime.now().replace(second=0, microsecond=0)

    # Realistic initial fill distribution for 30 bins (demonstration scenario).
    fill_buckets = (
        [rng.uniform(5, 25) for _ in range(5)] +
        [rng.uniform(26, 50) for _ in range(7)] +
        [rng.uniform(51, 70) for _ in range(8)] +
        [rng.uniform(71, 85) for _ in range(6)] +
        [rng.uniform(86, 100) for _ in range(4)]
    )
    rng.shuffle(fill_buckets)

    bins = []
    for i in range(1, 31):
        area = AREAS[(i - 1) % len(AREAS)]
        center_lat, center_lon = LOCALITY_CENTERS[area]
        fill = round(float(fill_buckets[i - 1]), 1)
        capacity = int(rng.choice([120, 240, 360, 660]))
        last_collected_hours = int(rng.integers(4, 72))
        bins.append({
            "id": f"BIN-{i:03d}",
            "area": area,
            "type": BIN_TYPES[(i - 1) % len(BIN_TYPES)],
            "latitude": round(center_lat + float(rng.uniform(-0.0035, 0.0035)), 6),
            "longitude": round(center_lon + float(rng.uniform(-0.0035, 0.0035)), 6),
            "capacity_l": capacity,
            "fill_pct": fill,
            "temperature_c": round(float(rng.uniform(24, 37)), 1),
            "criticality": ["High", "Medium", "Low"][(i - 1) % 3],
            "last_collected": (now - timedelta(hours=last_collected_hours)).isoformat(timespec="minutes"),
            "status": _status_for_fill(fill),
            "battery_pct": int(rng.integers(62, 100)),
        })
    vehicles = [
        {"id": "TRK-01", "driver": "Ramesh Kumar", "type": "Compactor", "capacity_l": 1200, "available": True, "fuel_pct": 82, "zone": "RR Nagar Central", "latitude": DEPOT[0], "longitude": DEPOT[1], "route_progress_pct": 0.0},
        {"id": "TRK-02", "driver": "Suresh Gowda", "type": "Tipper", "capacity_l": 900, "available": True, "fuel_pct": 67, "zone": "BEML / BHEL", "latitude": DEPOT[0], "longitude": DEPOT[1], "route_progress_pct": 0.0},
        {"id": "TRK-03", "driver": "Manjunath R", "type": "Compactor", "capacity_l": 1500, "available": True, "fuel_pct": 91, "zone": "Ideal Homes / Pattanagere", "latitude": DEPOT[0], "longitude": DEPOT[1], "route_progress_pct": 0.0},
        {"id": "TRK-04", "driver": "Lakshmi N", "type": "Mini truck", "capacity_l": 600, "available": True, "fuel_pct": 54, "zone": "Jnanabharathi / Kenchenahalli", "latitude": DEPOT[0], "longitude": DEPOT[1], "route_progress_pct": 0.0},
    ]
    # Seed a couple of realistic detected requests for the highest-fill bins.
    high_bins = sorted(bins, key=lambda b: b["fill_pct"], reverse=True)[:2]
    jobs = []
    for idx, hb in enumerate(high_bins, start=1):
        jobs.append({
            "id": f"JOB-{1043 - idx}",
            "bin_id": hb["id"],
            "area": hb["area"],
            "priority": "High" if hb["fill_pct"] >= 85 else "Medium",
            "status": "Detected",
            "vehicle": "Unassigned",
            "created": (now - timedelta(hours=idx)).strftime("%d %b, %H:%M"),
        })
    history = []
    for hour in range(23, -1, -1):
        ts = now - timedelta(hours=hour)
        history.append({"time": ts.strftime("%H:%M"), "collected": 0, "requests": 0})
    telemetry_history = []
    for row in bins:
        for offset in range(5, -1, -1):
            stamp = now - timedelta(hours=offset)
            fill_at_stamp = max(0.0, row["fill_pct"] - offset * 2.2)
            telemetry_history.append({
                "bin_id": row["id"],
                "time": stamp.isoformat(timespec="minutes"),
                "fill_pct": round(fill_at_stamp, 1),
                "battery_pct": row["battery_pct"],
                "temperature_c": row["temperature_c"],
            })
    for job in jobs:
        match = next((row for row in bins if row["id"] == job["bin_id"]), None)
        if match:
            job["area"] = match["area"]
    return {
        "bins": bins,
        "vehicles": vehicles,
        "jobs": jobs,
        "history": history,
        "telemetry_history": telemetry_history,
        "simulation_time": now.isoformat(timespec="minutes"),
        "simulation_cycles": 0,
        "routes": {},
        "route_order": [],
        "events": [],
        "next_job": 1043,
        "next_bin": 31,
    }


if "wasteops" not in st.session_state:
    st.session_state.wasteops = make_workspace()
if "active_page" not in st.session_state:
    st.session_state.active_page = "RR Nagar Dashboard"

data = st.session_state.wasteops
bins = data["bins"]
vehicles = data["vehicles"]
jobs = data["jobs"]


def workspace_time() -> datetime:
    return datetime.fromisoformat(data.get("simulation_time", datetime.now().isoformat(timespec="minutes")))


def priority_score(row: dict) -> float:
    age = max(0.0, (workspace_time() - datetime.fromisoformat(row["last_collected"])).total_seconds() / 3600)
    return fuzzy_priority(float(row["fill_pct"]), min(age, 72), row["criticality"])


def distance_km(a, b) -> float:
    lat1, lon1 = map(radians, a)
    lat2, lon2 = map(radians, b)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    value = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 6371 * 2 * asin(sqrt(value))


def log_event(message: str):
    data["events"].insert(0, {"time": workspace_time().strftime("%d %b · %H:%M"), "message": message})
    data["events"] = data["events"][:30]


def refresh_bin_status(row: dict):
    row["status"] = _status_for_fill(float(row["fill_pct"]))


def record_telemetry(row: dict, stamp: datetime | None = None):
    _record_telemetry(data, row, stamp or workspace_time())


def route_distance_for_bins(bin_ids: list[str]) -> float:
    return _route_distance_for_bins(bin_ids, bins, DEPOT)


def record_collection_completion(job: dict):
    _complete_collection(data, bins, vehicles, jobs, job, workspace_time(), DEPOT)
    # ensure status label matches RR Nagar naming after completion helper sets "Normal"
    for row in bins:
        refresh_bin_status(row)

def advance_operations(hours: int = 1):
    """Advance the local training scenario through the operational state model."""
    if not 1 <= int(hours) <= 6:
        raise ValueError("Advance between 1 and 6 hours at a time.")
    data.setdefault("telemetry_history", [])
    rng = np.random.default_rng(4200 + int(data.get("simulation_cycles", 0)))
    created_jobs = 0
    for _ in range(int(hours)):
        stamp = workspace_time() + timedelta(hours=1)
        hour_jobs = 0
        for row in bins:
            growth = float(rng.uniform(1.0, 4.8))
            if row["type"] == "Wet":
                growth *= 1.18
            row["fill_pct"] = round(min(100.0, row["fill_pct"] + growth), 1)
            row["temperature_c"] = round(float(np.clip(row["temperature_c"] + rng.normal(0, .45), 18, 46)), 1)
            row["battery_pct"] = max(8, int(row["battery_pct"] - rng.choice([0, 0, 0, 1])))
            refresh_bin_status(row)
            record_telemetry(row, stamp)
            has_open_job = any(j["bin_id"] == row["id"] and j["status"] != "Completed" for j in jobs)
            if row["fill_pct"] >= 80 and not has_open_job:
                jid = f'JOB-{data["next_job"]}'; data["next_job"] += 1
                pr = "High" if row["fill_pct"] >= 90 or priority_score(row) >= 75 else "Medium"
                jobs.insert(0, {"id": jid, "bin_id": row["id"], "area": row["area"], "priority": pr, "status": "Detected", "vehicle": "Unassigned", "created": stamp.strftime("%d %b, %H:%M")})
                created_jobs += 1
                hour_jobs += 1
        for vehicle in vehicles:
            active = [j for j in jobs if j["vehicle"] == vehicle["id"] and j["status"] in ("Assigned", "In progress")]
            if active:
                vehicle["available"] = False
                current = active[0]
                current["status"] = "In progress"
                if rng.random() < 0.45:
                    record_collection_completion(current)
                    current["status"] = "Completed"
                    log_event(f'{current["id"]} completed at {current["bin_id"]} by {vehicle["id"]}')
                remaining = [j for j in jobs if j["vehicle"] == vehicle["id"] and j["status"] in ("Assigned", "In progress")]
                if remaining:
                    route_points = [DEPOT] + [(next(b for b in bins if b["id"] == j["bin_id"])["latitude"], next(b for b in bins if b["id"] == j["bin_id"])["longitude"]) for j in remaining] + [DEPOT]
                    total = len(remaining)
                    progress = min(0.95, 0.25 + (1 - (len(remaining) / max(total, 1))) * 0.5 + rng.uniform(0.0, 0.15))
                    # place vehicle along route
                    segment = min(int(progress * (len(route_points) - 1)), len(route_points) - 2)
                    frac = max(0.0, min(1.0, progress * (len(route_points) - 1) - segment))
                    vehicle["latitude"] = route_points[segment][0] + (route_points[segment + 1][0] - route_points[segment][0]) * frac
                    vehicle["longitude"] = route_points[segment][1] + (route_points[segment + 1][1] - route_points[segment][1]) * frac
                    vehicle["route_progress_pct"] = round(progress * 100, 1)
                else:
                    vehicle["available"] = True
                    vehicle["route_progress_pct"] = 0.0
                    vehicle["latitude"], vehicle["longitude"] = DEPOT
            else:
                if not any(j["vehicle"] == vehicle["id"] and j["status"] in ("Assigned", "In progress") for j in jobs):
                    vehicle["available"] = True
                    vehicle["route_progress_pct"] = 0.0
                    vehicle["latitude"], vehicle["longitude"] = DEPOT
        data["history"].append({"time": stamp.strftime("%H:%M"), "collected": 0, "requests": hour_jobs})
        data["history"] = data["history"][-24:]
        data["simulation_time"] = stamp.isoformat(timespec="minutes")
        data["simulation_cycles"] = int(data.get("simulation_cycles", 0)) + 1
    data["telemetry_history"] = data["telemetry_history"][-3000:]
    log_event(f"Operations advanced {hours} hour(s) - {created_jobs} new collection requests")


def trend_estimate(row: dict) -> dict:
    """Transparent trend-based overflow estimate from recent telemetry (estimate only)."""
    readings = sorted(
        [item for item in data.get("telemetry_history", []) if item["bin_id"] == row["id"]],
        key=lambda item: item["time"],
    )
    result = {
        "rate_pct_per_hr": None,
        "eta_hours": None,
        "status": "Insufficient historical data",
        "history_points": len(readings),
    }
    current_fill = float(row.get("fill_pct", 0.0))
    if current_fill >= 100.0:
        result["status"] = "Bin is full (100% or above)"
        result["eta_hours"] = 0.0
        # still compute rate if possible for display
    if len(readings) < 2:
        return result

    recent = readings[-6:]
    parsed = []
    for item in recent:
        try:
            ts = datetime.fromisoformat(str(item["time"]))
            fill = float(item["fill_pct"])
        except Exception:
            continue
        if not np.isfinite(fill):
            continue
        parsed.append((ts, fill))
    if len(parsed) < 2:
        result["status"] = "Insufficient historical data"
        return result

    parsed.sort(key=lambda x: x[0])
    t0, f0 = parsed[0]
    t1, f1 = parsed[-1]
    hours_span = (t1 - t0).total_seconds() / 3600.0
    if hours_span < 0.25:
        result["status"] = "Insufficient historical data (readings too close together)"
        return result

    rate = (f1 - f0) / hours_span  # % points per hour
    if not np.isfinite(rate) or abs(rate) > 50:
        result["status"] = "Estimate unavailable (abnormal reading change)"
        result["rate_pct_per_hr"] = round(float(rate), 2) if np.isfinite(rate) else None
        return result

    result["rate_pct_per_hr"] = round(rate, 2)
    if current_fill >= 100.0:
        result["status"] = "Bin is full (100% or above)"
        result["eta_hours"] = 0.0
        return result
    if rate <= 0.01:
        result["status"] = "Not currently showing an increasing fill trend"
        result["eta_hours"] = None
        return result

    remaining = max(0.0, 100.0 - current_fill)
    eta = remaining / rate
    if not np.isfinite(eta) or eta < 0:
        result["status"] = "Estimate unavailable"
        result["eta_hours"] = None
        return result
    # cap unrealistic very large ETAs for display clarity
    result["eta_hours"] = round(eta, 1)
    result["status"] = "Estimated from recent telemetry trend"
    return result

def build_map(selected_ids=None, route_lines=None):
    selected_ids = set(selected_ids or [])
    m = folium.Map(location=[DEPOT[0], DEPOT[1]], zoom_start=14, tiles="OpenStreetMap", control_scale=True)
    folium.Circle(
        DEPOT,
        radius=260,
        color="#58c89a",
        fill=True,
        fill_color="#58c89a",
        fill_opacity=0.12,
        weight=1,
    ).add_to(m)
    folium.Marker(DEPOT, tooltip="RR Nagar Depot", icon=folium.Icon(color="green", icon="home")).add_to(m)
    for row in bins:
        if row["status"] == STATUS_FULL:
            color = "#f05b5b"
        elif row["status"] == STATUS_ALMOST:
            color = "#f2bd55"
        else:
            color = "#55c98b"
        is_selected = row["id"] in selected_ids
        folium.CircleMarker(
            [row["latitude"], row["longitude"]],
            radius=9 if is_selected else 6,
            color="#ffffff" if is_selected else color,
            weight=2 if is_selected else 1.5,
            fill=True,
            fill_color=color,
            fill_opacity=0.92,
            tooltip=f'{row["id"]} - {row["fill_pct"]:.0f}% full ({row["area"]})',
            popup=(
                f'<div style="font-family:sans-serif;min-width:170px">'
                f'<b>{row["id"]}</b> - {row["area"]}<br>'
                f'Category: {row["type"]}<br>'
                f'Fill: <b>{row["fill_pct"]:.1f}%</b><br>'
                f'Status: {row["status"]}<br>'
                f'Capacity: {row["capacity_l"]} L<br>'
                f'Priority: {priority_score(row):.0f}/100'
                f'</div>'
            ),
        ).add_to(m)
    for vehicle in vehicles:
        if vehicle.get("latitude") is not None and vehicle.get("longitude") is not None:
            folium.Marker(
                [vehicle["latitude"], vehicle["longitude"]],
                tooltip=f'{vehicle["id"]} - {vehicle["driver"]}',
                popup=f'<b>{vehicle["id"]}</b><br>{vehicle["driver"]}<br>{vehicle.get("route_progress_pct",0):.0f}% route progress',
                icon=folium.Icon(color="blue", icon="truck", prefix="fa"),
            ).add_to(m)
    route_colors = ["#73d7a0", "#69aee8", "#e6b65f", "#c28be8"]
    for route_index, (vehicle, ordered) in enumerate((route_lines or {}).items()):
        if not ordered:
            continue
        route_color = route_colors[route_index % len(route_colors)]
        stop_coords = []
        for bid in ordered:
            bmatch = next((b for b in bins if b["id"] == bid), None)
            if bmatch:
                stop_coords.append([bmatch["latitude"], bmatch["longitude"]])
        coords = [DEPOT] + stop_coords + [DEPOT]
        if len(coords) > 2:
            folium.PolyLine(coords, color=route_color, weight=4, opacity=0.88, tooltip=f"{vehicle} - {len(ordered)} stops").add_to(m)
            for stop_num, (bid, sc) in enumerate(zip(ordered, stop_coords), start=1):
                folium.Marker(
                    sc,
                    tooltip=f"{vehicle} Stop #{stop_num}: {bid}",
                    icon=folium.DivIcon(
                        html=(
                            f'<div style="background:{route_color};color:#081411;font-weight:800;'
                            f'font-size:10px;width:18px;height:18px;border-radius:50%;'
                            f'display:flex;align-items:center;justify-content:center;'
                            f'border:1.5px solid #081411;box-shadow:0 2px 6px rgba(0,0,0,.45)">'
                            f'{stop_num}</div>'
                        )
                    ),
                ).add_to(m)
    return m


def make_route_plan(threshold: int = 65, capacity_override: int | None = None, selected_vehicle_ids=None):
    active_bin_ids = {job["bin_id"] for job in jobs if job["status"] in ("Assigned", "In progress")}
    candidates = sorted(
        [b for b in bins if b["fill_pct"] >= threshold and b["id"] not in active_bin_ids],
        key=priority_score,
        reverse=True,
    )
    if not candidates:
        return False, "No unassigned collection points currently meet this service threshold."
    vehicle_rows = [v for v in vehicles if v["available"] and (selected_vehicle_ids is None or v["id"] in selected_vehicle_ids)]
    if not vehicle_rows:
        return False, "No available vehicles. Mark a vehicle as available before planning routes."
    if len(vehicle_rows) < 1:
        return False, "At least one available vehicle is required."

    capacities = [min(capacity_override, vehicle["capacity_l"]) if capacity_override else vehicle["capacity_l"] for vehicle in vehicle_rows]
    if any((not isinstance(c, (int, float))) or c <= 0 for c in capacities):
        return False, "Vehicle capacities must be positive."

    demands = [max(1, int(round(b["capacity_l"] * b["fill_pct"] / 100))) for b in candidates]
    if max(demands) > max(capacities):
        return False, "A collection point exceeds the capacity of every available vehicle."

    total_demand = sum(demands)
    total_capacity = sum(capacities)
    if total_demand > total_capacity:
        return False, (
            f"Total collection demand ({total_demand} L) exceeds total available vehicle capacity ({total_capacity} L). "
            "Reduce the threshold, increase capacity, or deploy more vehicles."
        )

    # Validate coordinates before calling OR-Tools.
    for b in candidates:
        lat, lon = b.get("latitude"), b.get("longitude")
        if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)) or not (-90 <= float(lat) <= 90) or not (-180 <= float(lon) <= 180):
            return False, f"Invalid coordinates for bin {b.get('id', '?')}."
    if not (-90 <= float(DEPOT[0]) <= 90 and -180 <= float(DEPOT[1]) <= 180):
        return False, "Invalid depot coordinates."

    try:
        optimized, meta = solve_vrp(
            [{"latitude": b["latitude"], "longitude": b["longitude"], "waste_volume": d} for b, d in zip(candidates, demands)],
            num_vehicles=len(vehicle_rows),
            vehicle_capacity=capacities,
            depot_location=list(DEPOT),
            time_limit_seconds=5,
            return_meta=True,
        )
    except Exception as exc:
        return False, f"Route planning could not complete: {exc}"

    routes = {}
    for index, (vehicle_key, result) in enumerate(optimized.items()):
        vehicle = vehicle_rows[index]
        route_bins = [candidates[i]["id"] for i in result["route_bin_indices"]]
        coords = [DEPOT] + [[next(b for b in bins if b["id"] == bid)["latitude"], next(b for b in bins if b["id"] == bid)["longitude"]] for bid in route_bins] + [DEPOT]
        km = sum(distance_km(coords[i], coords[i + 1]) for i in range(len(coords) - 1)) if len(route_bins) > 0 else 0.0
        routes[vehicle["id"]] = {
            "bins": route_bins,
            "load_l": int(result["total_load"]),
            "capacity_l": capacities[index],
            "distance_km": km,
        }

    if not any(r["bins"] for r in routes.values()):
        return False, "The optimizer did not produce any non-empty vehicle route. Try a different threshold or fleet capacity."

    active_vehicle_ids = {job["vehicle"] for job in jobs if job["vehicle"] != "Unassigned" and job["status"] in ("Assigned", "In progress")}
    preserved = {vehicle_id: route for vehicle_id, route in data.get("routes", {}).items() if vehicle_id in active_vehicle_ids}
    preserved.update(routes)
    data["routes"] = preserved
    data["route_order"] = [v["id"] for v in vehicle_rows] + [vid for vid in preserved if vid not in {v["id"] for v in vehicle_rows}]

    used = sum(1 for r in routes.values() if r["bins"])
    total_bins = sum(len(r["bins"]) for r in routes.values())
    message = f"Optimized {used}/{len(vehicle_rows)} vehicle routes covering {total_bins} collection points (OR-Tools CVRP, 5s limit)."
    if used < len(vehicle_rows):
        message += f" {len(vehicle_rows) - used} vehicle(s) have no assigned bins because there were not enough feasible bin assignments for all vehicles."
    return True, message

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-icon">&#9851;</div><div><div class="brand-name">WasteOps</div><div class="brand-sub">RR Nagar &middot; Bengaluru</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="eyebrow">Navigation</div>', unsafe_allow_html=True)
    pages = [
        "RR Nagar Dashboard",
        "Bin Monitoring",
        "Overflow Prediction",
        "Route Optimization",
    ]
    selected = st.radio("Navigation", pages, label_visibility="collapsed", key="active_page")
    st.divider()
    st.markdown('<div class="eyebrow">Coverage</div>', unsafe_allow_html=True)
    st.caption("Rajarajeshwari Nagar, BEML Layout, Ideal Homes Township, BHEL Layout, Kenchenahalli, Jnanabharathi, Pattanagere")
    st.caption("Simulated demonstration bin locations within RR Nagar.")
    st.divider()
    st.markdown('<div class="eyebrow">Scenario controls</div>', unsafe_allow_html=True)
    st.caption("Advance the simulation to generate new telemetry.")
    advance_hours = st.selectbox("Advance by", [1, 2, 3, 6], index=0, format_func=lambda v: f"{v} hour" if v == 1 else f"{v} hours", key="advance_hours")
    if st.button("Advance operations", width="stretch"):
        advance_operations(advance_hours)
        st.success(f"Operations advanced by {advance_hours} hour(s).")
        st.rerun()
    st.caption(f"Scenario time: {workspace_time().strftime('%d %b %H:%M')}")
    st.divider()
    if st.button("Reset workspace", width="stretch", type="secondary"):
        st.session_state.wasteops = make_workspace()
        st.rerun()
    st.divider()
    st.markdown('<div class="eyebrow">Exports</div>', unsafe_allow_html=True)
    export_bins = pd.DataFrame([{
        "Bin ID": b["id"],
        "Locality": b["area"],
        "Latitude": b["latitude"],
        "Longitude": b["longitude"],
        "Waste Category": b["type"],
        "Fill %": b["fill_pct"],
        "Capacity (L)": b["capacity_l"],
        "Status": b["status"],
        "Priority Score": round(priority_score(b), 1),
        "Last Collected": b["last_collected"],
    } for b in bins])
    st.download_button(
        "Download bins (CSV)",
        export_bins.to_csv(index=False).encode("utf-8"),
        file_name="wasteops-rrnagar-bins.csv",
        mime="text/csv",
        width="stretch",
    )
    st.download_button(
        "Download jobs (CSV)",
        pd.DataFrame(jobs).to_csv(index=False).encode("utf-8"),
        file_name="wasteops-rrnagar-jobs.csv",
        mime="text/csv",
        width="stretch",
    )
    st.caption("WasteOps - RR Nagar")


# ---------------------------------------------------------------------------
# Shared header and computed state
# ---------------------------------------------------------------------------
now = workspace_time()
full_bins = [b for b in bins if b["status"] == STATUS_FULL]
almost_bins = [b for b in bins if b["status"] == STATUS_ALMOST]
normal_bins = [b for b in bins if b["status"] == STATUS_NORMAL]
completed = [j for j in jobs if j["status"] == "Completed"]
active_jobs = [j for j in jobs if j["status"] in ("Assigned", "In progress")]
pending_jobs = [j for j in jobs if j["status"] in ("Detected", "Assigned", "In progress")]
avg_fill = float(np.mean([b["fill_pct"] for b in bins])) if bins else 0.0

header_titles = {
    "RR Nagar Dashboard": ("RR Nagar operations dashboard", "Live overview of waste collection across Rajarajeshwari Nagar, Bengaluru."),
    "Bin Monitoring": ("Bin monitoring", "Track bin fill levels, waste category, status, and location across RR Nagar."),
    "Overflow Prediction": ("Overflow prediction", "Identify bins at overflow risk using fuzzy priority and transparent trend-based estimates from telemetry."),
    "Route Optimization": ("Route optimization", "Plan capacity-aware collection routes using Google OR-Tools (CVRP)."),
}
title, subtitle = header_titles[selected]
left, right = st.columns([3, 1])
with left:
    st.markdown('<div class="eyebrow">WasteOps - RR Nagar</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="muted" style="margin-top:-8px">{subtitle}</p>', unsafe_allow_html=True)
with right:
    st.markdown(
        f'<div style="text-align:right;padding-top:14px;color:#9bb3a3;font-size:12px">{now.strftime("%A, %d %B %Y")}<br>'
        f'<b style="color:#e8f4eb">{now.strftime("%H:%M")}</b><br>'
        f'<span style="color:#7ea892">Rajarajeshwari Nagar, Bengaluru</span></div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# A. RR Nagar Dashboard
# ---------------------------------------------------------------------------
if selected == "RR Nagar Dashboard":
    st.markdown('<div class="section-head"><span>Key metrics</span><span>RR Nagar coverage</span></div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total waste bins", len(bins), border=True, help="All monitored bins across the 7 RR Nagar localities.")
    c2.metric("Normal bins", len(normal_bins), border=True)
    c3.metric("Almost-full bins", len(almost_bins), delta=f"{len(almost_bins)} need attention" if almost_bins else "None", delta_color="inverse" if almost_bins else "off", border=True)
    c4.metric("Full / overflow-risk bins", len(full_bins), delta="Action required" if full_bins else "No overflow risk", delta_color="inverse" if full_bins else "off", border=True)

    c5, c6, c7, c8 = st.columns(4)
    available_vehicles = sum(1 for v in vehicles if v["available"])
    c5.metric("Available collection vehicles", f"{available_vehicles}/{len(vehicles)}", border=True)
    c6.metric("Pending collections", len(pending_jobs), border=True)
    c7.metric("Completed collections", len(completed), border=True)
    c8.metric("Average fill level", f"{avg_fill:.0f}%", border=True)

    left_col, right_col = st.columns([1.65, 1])
    with left_col:
        st.markdown('<div class="section-head"><span>RR Nagar bin map</span><span>Live status</span></div>', unsafe_allow_html=True)
        route_lines = {v: r["bins"] for v, r in data.get("routes", {}).items()}
        st_folium(build_map(route_lines=route_lines), width=None, height=430, key="dashboard_map", returned_objects=[])
        st.caption("Green = Normal, Orange = Almost Full, Red = Full / Overflow Risk. Blue markers = vehicles.")
    with right_col:
        st.markdown('<div class="section-head"><span>Priority bins</span><span>Top attention</span></div>', unsafe_allow_html=True)
        ranked = sorted(bins, key=priority_score, reverse=True)[:7]
        for row in ranked:
            score = priority_score(row)
            color = "#f07878" if row["status"] == STATUS_FULL else "#e6b65f" if row["status"] == STATUS_ALMOST else "#75d69b"
            st.markdown(
                f'<div class="panel" style="padding:12px 14px;margin-bottom:9px">'
                f'<div style="display:flex;justify-content:space-between;align-items:center">'
                f'<b>{row["id"]}</b><span style="color:{color};font-size:12px;font-weight:700">{row["status"]}</span></div>'
                f'<div style="color:#91a99a;font-size:11px;margin:4px 0 8px">{row["area"]} · {row["type"]} waste · Priority {score:.0f}/100</div>'
                f'<div style="height:6px;background:#263c30;border-radius:9px">'
                f'<div style="height:6px;width:{min(100,row["fill_pct"])}%;background:{color};border-radius:9px"></div></div>'
                f'<div style="display:flex;justify-content:space-between;color:#a9c0b1;font-size:11px;margin-top:5px">'
                f'<span>{row["fill_pct"]:.0f}% full</span><span>{row["capacity_l"]} L</span></div></div>',
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------------
# B. Bin Monitoring
# ---------------------------------------------------------------------------
elif selected == "Bin Monitoring":
    filters = st.columns([1.5, 1, 1, 1])
    with filters[0]:
        search = st.text_input("Search bins", placeholder="Search by ID or locality")
    with filters[1]:
        status_filter = st.selectbox("Status", ["All", STATUS_FULL, STATUS_ALMOST, STATUS_NORMAL])
    with filters[2]:
        type_filter = st.selectbox("Waste category", ["All"] + BIN_TYPES)
    with filters[3]:
        area_filter = st.selectbox("Locality", ["All"] + AREAS)

    filtered = [
        b for b in bins
        if (not search or search.lower() in b["id"].lower() or search.lower() in b["area"].lower())
        and (status_filter == "All" or b["status"] == status_filter)
        and (type_filter == "All" or b["type"] == type_filter)
        and (area_filter == "All" or b["area"] == area_filter)
    ]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Bins shown", len(filtered))
    m2.metric("Normal", sum(1 for b in filtered if b["status"] == STATUS_NORMAL))
    m3.metric("Almost Full", sum(1 for b in filtered if b["status"] == STATUS_ALMOST))
    m4.metric("Full / Overflow Risk", sum(1 for b in filtered if b["status"] == STATUS_FULL))

    tab1, tab2 = st.tabs(["Map view", "Bin details"])
    with tab1:
        st_folium(build_map([b["id"] for b in filtered]), width=None, height=500, key="bins_map", returned_objects=[])
        st.caption("Green = Normal, Orange = Almost Full, Red = Full / Overflow Risk.")
    with tab2:
        table = pd.DataFrame(filtered)
        if not table.empty:
            table["priority"] = table.apply(lambda r: priority_score(r.to_dict()), axis=1)
            display = table[["id", "area", "type", "fill_pct", "capacity_l", "status", "priority", "last_collected"]].rename(
                columns={
                    "id": "Bin ID",
                    "area": "Location (Locality)",
                    "type": "Waste Category",
                    "fill_pct": "Fill %",
                    "capacity_l": "Capacity (L)",
                    "status": "Status",
                    "priority": "Priority Score",
                    "last_collected": "Last Collected",
                }
            )
            st.dataframe(
                display,
                width="stretch",
                hide_index=True,
                column_config={
                    "Fill %": st.column_config.ProgressColumn("Fill %", min_value=0, max_value=100, format="%.1f%%"),
                    "Priority Score": st.column_config.NumberColumn("Priority Score", format="%.1f"),
                },
            )
        else:
            st.info("No bins match the selected filters.")

    if filtered:
        st.markdown('<div class="section-head"><span>Historical fill-level readings</span><span>Telemetry</span></div>', unsafe_allow_html=True)
        selected_bin_id = st.selectbox("Select bin for history", [row["id"] for row in filtered], key="telemetry_bin")
        chosen_bin = next(b for b in filtered if b["id"] == selected_bin_id)
        readings = [item for item in data.get("telemetry_history", []) if item["bin_id"] == selected_bin_id]
        if readings:
            t1, t2 = st.columns([3, 1])
            with t1:
                trend = pd.DataFrame(readings).sort_values("time").tail(24).set_index("time")
                st.line_chart(trend[["fill_pct"]], height=220, color="#72d69d")
            with t2:
                st.metric("Current fill", f'{chosen_bin["fill_pct"]:.1f}%', border=True)
                st.metric("Status", chosen_bin["status"], border=True)
                st.caption(f"Location: {chosen_bin['area']}")
                st.caption(f"Category: {chosen_bin['type']}")
        else:
            st.info("No telemetry history is available for this bin yet.")

    st.markdown('<div class="section-head"><span>Update bin reading (simulation)</span></div>', unsafe_allow_html=True)
    with st.form("bin_update_form"):
        e1, e2, e3 = st.columns([1, 1, 1])
        with e1:
            chosen = st.selectbox("Bin", [b["id"] for b in bins])
        selected_bin = next(b for b in bins if b["id"] == chosen)
        with e2:
            fill = st.slider("Current fill level (%)", 0, 100, int(selected_bin["fill_pct"]))
        with e3:
            battery = st.slider("Battery level (%)", 0, 100, int(selected_bin["battery_pct"]))
        submitted = st.form_submit_button("Save bin reading")
    if submitted:
        selected_bin["fill_pct"] = float(fill)
        selected_bin["battery_pct"] = int(battery)
        refresh_bin_status(selected_bin)
        record_telemetry(selected_bin)
        log_event(f"{chosen} updated - {fill}% fill ({selected_bin['status']})")
        st.success(f"{chosen} updated successfully.")

# ---------------------------------------------------------------------------
# C. Overflow Prediction
# ---------------------------------------------------------------------------
elif selected == "Overflow Prediction":
    st.markdown('<div class="panel" style="margin-bottom:16px"><div class="eyebrow">OVERFLOW RISK (TREND ESTIMATE)</div>'
                '<div style="font:700 17px Manrope;color:#eff8f1;margin:6px 0">Overflow estimate &amp; collection priority</div>'
                '<div style="color:#9bb3a5;font-size:12px">Transparent estimate based on recent telemetry history (not a guaranteed prediction). '
                'Filling rate is calculated as <code>(current fill - previous fill) / time difference</code> over the recent reading window. '
                'Estimated time to full is <code>(100 - current fill) / filling rate</code> when the trend is increasing. '
                'Collection priority uses the existing fuzzy priority score (fill level, time since last collection, criticality) together with fill/rate/ETA signals.</div></div>',
                unsafe_allow_html=True)

    rows = []
    for b in bins:
        trend = trend_estimate(b)
        score = priority_score(b)
        rate = trend["rate_pct_per_hr"]
        eta_hours = trend["eta_hours"]
        fill = float(b["fill_pct"])

        # Collection priority (Low/Medium/High) using fill, filling rate, ETA, and existing fuzzy score.
        if fill >= 100 or fill >= 85 or (eta_hours is not None and eta_hours <= 6) or score >= 75:
            priority = "High"
        elif fill >= 60 or (eta_hours is not None and eta_hours <= 24) or score >= 45 or (rate is not None and rate > 2.0 and fill >= 40):
            priority = "Medium"
        else:
            priority = "Low"

        rows.append({
            "Bin ID": b["id"],
            "Locality": b["area"],
            "Current Fill %": round(fill, 1),
            "Filling Rate (%/hr)": trend["rate_pct_per_hr"],
            "Estimated Time to Full (hrs)": eta_hours,
            "Collection Priority": priority,
            "Fuzzy Priority Score": round(score, 1),
            "Estimate Status": trend["status"],
            "History Readings": trend["history_points"],
            "Waste Category": b["type"],
            "Status": b["status"],
        })
    pred_df = pd.DataFrame(rows)
    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    pred_df["_po"] = pred_df["Collection Priority"].map(priority_order)
    pred_df = pred_df.sort_values(["_po", "Current Fill %", "Fuzzy Priority Score"], ascending=[True, False, False]).drop(columns=["_po"])

    k1, k2, k3, k4 = st.columns(4)
    high_priority = pred_df[pred_df["Collection Priority"] == "High"]
    k1.metric("High-priority bins", len(high_priority), border=True)
    increasing = pred_df[pred_df["Filling Rate (%/hr)"].notna() & (pred_df["Filling Rate (%/hr)"] > 0.01)]
    k2.metric("Bins with increasing trend", len(increasing), border=True, help="Bins whose recent telemetry shows a positive fill-rate estimate.")
    eta_soon = pred_df[pred_df["Estimated Time to Full (hrs)"].notna() & (pred_df["Estimated Time to Full (hrs)"] <= 6)]
    k3.metric("ETA <= 6 hours (estimate)", len(eta_soon), border=True, help="Trend-based estimate from recent telemetry. Not a guaranteed prediction.")
    insufficient = pred_df["Estimate Status"].astype(str).str.startswith("Insufficient historical data").sum()
    k4.metric("Insufficient history", int(insufficient), border=True)

    st.markdown('<div class="section-head"><span>Bin overflow estimates (trend-based)</span></div>', unsafe_allow_html=True)
    st.dataframe(
        pred_df[[
            "Bin ID", "Locality", "Waste Category", "Current Fill %", "Filling Rate (%/hr)",
            "Estimated Time to Full (hrs)", "Collection Priority", "Fuzzy Priority Score", "Estimate Status", "History Readings", "Status"
        ]],
        width="stretch",
        hide_index=True,
        column_config={
            "Current Fill %": st.column_config.ProgressColumn("Current Fill %", min_value=0, max_value=100, format="%.1f%%"),
            "Filling Rate (%/hr)": st.column_config.NumberColumn("Filling Rate (%/hr)", format="%.2f"),
            "Estimated Time to Full (hrs)": st.column_config.NumberColumn("Estimated Time to Full (hrs)", format="%.1f"),
            "Fuzzy Priority Score": st.column_config.NumberColumn("Fuzzy Priority Score", format="%.1f"),
            "History Readings": st.column_config.NumberColumn("History Readings", format="%d"),
        },
    )

    st.markdown('<div class="section-head"><span>High-priority bins requiring collection</span></div>', unsafe_allow_html=True)
    urgent = pred_df[pred_df["Collection Priority"] == "High"].head(10)
    if urgent.empty:
        st.success("No high-priority bins currently require urgent collection.")
    else:
        for _, r in urgent.iterrows():
            rate_txt = f'{r["Filling Rate (%/hr)"]:.2f} %/hr' if pd.notna(r["Filling Rate (%/hr)"]) else "N/A"
            eta_txt = f'{r["Estimated Time to Full (hrs)"]:.1f} hrs' if pd.notna(r["Estimated Time to Full (hrs)"]) else "N/A"
            st.markdown(
                f'<div class="panel" style="padding:12px 14px;margin-bottom:8px">'
                f'<div style="display:flex;justify-content:space-between;align-items:center">'
                f'<b>{r["Bin ID"]}</b><span style="color:#f07878;font-weight:700">{r["Collection Priority"]} priority</span></div>'
                f'<div style="color:#9bb3a5;font-size:12px;margin-top:4px">{r["Locality"]} - {r["Waste Category"]} waste - '
                f'Fill {r["Current Fill %"]:.1f}% - Rate: {rate_txt} - ETA to full (estimate): {eta_txt} - '
                f'Fuzzy score: {r["Fuzzy Priority Score"]:.0f} - {r["Estimate Status"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-head"><span>Historical fill-level readings (selected bin)</span></div>', unsafe_allow_html=True)
    selected_history_bin = st.selectbox("Select bin to inspect history", [b["id"] for b in bins], key="overflow_history_bin")
    hist_rows = sorted(
        [item for item in data.get("telemetry_history", []) if item["bin_id"] == selected_history_bin],
        key=lambda item: item["time"],
    )
    if not hist_rows:
        st.info("No historical readings available for this bin yet.")
    else:
        hist_df = pd.DataFrame(hist_rows)[["time", "fill_pct", "temperature_c", "battery_pct"]].rename(
            columns={"time": "Timestamp", "fill_pct": "Fill %", "temperature_c": "Temperature (C)", "battery_pct": "Battery %"}
        )
        st.dataframe(hist_df.tail(12), width="stretch", hide_index=True)
        st.caption("Estimates use the recent telemetry window shown above; they are trend-based estimates, not guaranteed predictions.")

# ---------------------------------------------------------------------------
# D. Route Optimization
# ---------------------------------------------------------------------------
elif selected == "Route Optimization":
    st.markdown('<div class="panel" style="margin-bottom:16px"><div class="eyebrow">FLEET OPTIMIZATION (OR-TOOLS CVRP)</div>'
                '<div style="font:700 17px Manrope;color:#eff8f1;margin:6px 0">Capacity-aware collection routes for RR Nagar</div>'
                '<div style="color:#9bb3a5;font-size:12px">Routes are optimized with Google OR-Tools Capacitated VRP using RR Nagar bin coordinates and vehicle capacities. '
                'Distance shown is a coordinate-based planning estimate.</div></div>', unsafe_allow_html=True)

    active_bin_ids = {j["bin_id"] for j in jobs if j["status"] in ("Assigned", "In progress")}
    eligible = [b for b in bins if b["fill_pct"] >= 65 and b["id"] not in active_bin_ids]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Bins needing service (>=65%)", len(eligible))
    available_vehicles = [v for v in vehicles if v["available"]]
    k2.metric("Available vehicles", len(available_vehicles))
    k3.metric("Estimated collection volume", f'{sum(b["capacity_l"] * b["fill_pct"] / 100 for b in eligible):,.0f} L')
    total_capacity = sum(v["capacity_l"] for v in available_vehicles)
    k4.metric("Available fleet capacity", f"{total_capacity:,.0f} L")

    r1, r2 = st.columns([1, 2])
    with r1:
        st.markdown('<div class="section-head"><span>Planning controls</span></div>', unsafe_allow_html=True)
        threshold = st.slider("Collection threshold (%)", 40, 95, 65, 5)
        max_vehicles = max(1, len(available_vehicles))
        active_vehicle_count = st.slider("Vehicles to deploy", 1, max_vehicles, max_vehicles)
        capacity_override = st.selectbox("Vehicle capacity limit", ["Use fleet capacity", "600 L", "900 L", "1,200 L", "1,500 L"])
        if st.button("Optimize collection routes", width="stretch"):
            candidates = [b for b in bins if b["fill_pct"] >= threshold and b["id"] not in active_bin_ids]
            selected_vehicles = available_vehicles[:active_vehicle_count]
            cap = int(capacity_override.replace(" L", "").replace(",", "")) if capacity_override != "Use fleet capacity" else None
            if not candidates:
                st.warning("No unassigned bins currently meet this threshold.")
            elif not selected_vehicles:
                st.error("No available vehicles. Mark a vehicle as available before planning routes.")
            else:
                with st.spinner("Optimizing routes with OR-Tools CVRP..."):
                    ok, message = make_route_plan(threshold, cap, [v["id"] for v in selected_vehicles])
                if ok:
                    log_event("Collection routes optimized for RR Nagar - " + str(len(data["routes"])) + " vehicle(s) assigned")
                    data["route_version"] = data.get("route_version", 0) + 1
                    data["last_route_message"] = {"type": "success", "text": message}
                    st.rerun()
                else:
                    data["last_route_message"] = {"type": "error", "text": message}
                    st.rerun()

        route_msg = data.pop("last_route_message", None)
        if route_msg:
            if route_msg["type"] == "success":
                st.success(route_msg["text"])
            else:
                st.error(route_msg["text"])
    with r2:
        st.markdown('<div class="section-head"><span>RR Nagar route map</span></div>', unsafe_allow_html=True)
        route_lines = {v: r["bins"] for v, r in data.get("routes", {}).items()}
        st_folium(build_map([b["id"] for b in eligible], route_lines), width=None, height=440, key=f"routes_map_{data.get('route_version', 0)}", returned_objects=[])

    st.markdown('<div class="section-head"><span>Available collection vehicles</span></div>', unsafe_allow_html=True)
    veh_df = pd.DataFrame([{
        "Vehicle": v["id"],
        "Driver": v["driver"],
        "Type": v["type"],
        "Capacity (L)": v["capacity_l"],
        "Zone": v["zone"],
        "Available": "Yes" if v["available"] else "No",
        "Fuel %": v["fuel_pct"],
    } for v in vehicles])
    st.dataframe(veh_df, width="stretch", hide_index=True)

    if data["routes"]:
        st.markdown('<div class="section-head"><span>Optimized vehicle routes</span></div>', unsafe_allow_html=True)
        for vehicle_id in data.get("route_order", []):
            route = data["routes"].get(vehicle_id)
            if not route:
                continue
            vehicle = next((v for v in vehicles if v["id"] == vehicle_id), None)
            if not vehicle:
                continue
            utilization = (route["load_l"] / route["capacity_l"] * 100) if route["capacity_l"] else 0
            with st.container(border=True):
                a, b, c, d = st.columns([2, 1, 1, 1])
                a.markdown(f'**{vehicle_id}** - {vehicle["driver"]} ({vehicle["type"]})')
                b.metric("Assigned load", f'{route["load_l"]} L')
                c.metric("Distance (est.)", f'{route["distance_km"]:.1f} km')
                d.metric("Capacity utilization", f"{utilization:.0f}%")
                st.progress(min(1.0, route["load_l"] / max(1, route["capacity_l"])))
                if route["bins"]:
                    st.caption("Route: " + " -> ".join(["Depot (RR Nagar)"] + route["bins"] + ["Depot"]))
                    detail_rows = []
                    for bid in route["bins"]:
                        brow = next((x for x in bins if x["id"] == bid), None)
                        if brow:
                            detail_rows.append({
                                "Bin ID": bid,
                                "Locality": brow["area"],
                                "Waste Category": brow["type"],
                                "Fill %": brow["fill_pct"],
                                "Load (L)": int(round(brow["capacity_l"] * brow["fill_pct"] / 100)),
                            })
                    if detail_rows:
                        st.dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True)

                    if st.button(f"Assign bins to {vehicle_id} (create jobs)", key=f"jobs_{vehicle_id}"):
                        assigned_count = 0
                        for bid in route["bins"]:
                            existing = next((j for j in jobs if j["bin_id"] == bid and j["status"] != "Completed"), None)
                            if existing and existing["status"] == "Detected":
                                existing["status"] = "Assigned"
                                existing["vehicle"] = vehicle_id
                                assigned_count += 1
                            elif existing is None:
                                row = next(b for b in bins if b["id"] == bid)
                                jid = f'JOB-{data["next_job"]}'; data["next_job"] += 1
                                jobs.insert(0, {
                                    "id": jid,
                                    "bin_id": bid,
                                    "area": row["area"],
                                    "priority": "High" if priority_score(row) >= 75 else "Medium",
                                    "status": "Assigned",
                                    "vehicle": vehicle_id,
                                    "created": workspace_time().strftime("%d %b, %H:%M"),
                                })
                                assigned_count += 1
                        if assigned_count:
                            vehicle["available"] = False
                            log_event(f"{assigned_count} collection job(s) assigned to {vehicle_id}")
                            st.success(f"{assigned_count} collection job(s) assigned to {vehicle_id}.")
                            st.rerun()
                        else:
                            st.info("All bins on this route already have an active assignment.")
                else:
                    st.info("No bins assigned to this vehicle for the current optimization result (not enough feasible assignments for all vehicles).")
    else:
        st.info("Set a threshold and click 'Optimize collection routes' to generate vehicle schedules.")

st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(
    '<div style="display:flex;justify-content:space-between;color:#688574;font-size:10px;letter-spacing:1px">'
    '<span>WASTEOPS - RR NAGAR | RAJARAJESHWARI NAGAR, BENGALURU</span>'
    '<span>SMART WASTE COLLECTION &amp; FLEET OPTIMIZATION</span></div>',
    unsafe_allow_html=True,
)

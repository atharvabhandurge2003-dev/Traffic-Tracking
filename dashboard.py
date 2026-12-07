"""Explore completed TrafficVision runs."""

import json

import pandas as pd
import streamlit as st

from traffic_analytics import flow_by_minute
from main import OUTPUT_ROOT

st.set_page_config(page_title="TrafficVision")
st.title("Traffic analytics")
if st.button("Refresh runs"):
    st.rerun()

runs = sorted((path.parent for path in OUTPUT_ROOT.glob("*/summary.json")), reverse=True)
if not runs:
    st.info("Process a video to see its reports here. The dashboard reads run folders under output/.")
    st.stop()

run = st.selectbox("Run", runs, format_func=lambda path: path.name)
summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
events = pd.read_csv(run / "vehicle_events.csv")
occupancy = pd.read_csv(run / "occupancy.csv")
st.subheader(summary["source"])
crossings, flow, speed = st.columns(3)
crossings.metric("Crossings", len(events))
flow.metric("Vehicles / min", f"{len(events) * 60 / summary['duration_s']:.1f}")
speed.metric("Processing FPS", f"{summary['processing_fps']:.1f}")

flow_rows = pd.DataFrame(flow_by_minute(events.timestamp_s.tolist(), summary["duration_s"]))
st.subheader("Flow by minute")
st.bar_chart(flow_rows, x="minute", y="vehicles_per_minute", x_label="Source minute", y_label="Vehicles / min")
st.subheader("Occupancy over time")
st.line_chart(occupancy, x="timestamp_s", y="occupancy", x_label="Source seconds", y_label="Vehicles")
st.dataframe(occupancy, hide_index=True)

st.subheader("Crossing events")
if events.empty:
    st.info("No tracked vehicle crossed the configured line.")
else:
    st.bar_chart(events.groupby(["vehicle", "direction"]).size().rename("count").reset_index(),
                 x="vehicle", y="count", color="direction", stack=True)
    st.dataframe(events, hide_index=True)
st.download_button("Download events CSV", (run / "vehicle_events.csv").read_bytes(), "vehicle_events.csv", "text/csv")

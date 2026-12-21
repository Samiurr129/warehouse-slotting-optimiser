"""Interactive demo: warehouse slotting optimiser.

Loads the verified assignments and summary produced by main.py and
recomputes the economics live as the sliders move.
Run: streamlit run streamlit_app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
POLICIES = ["Random", "ABC velocity", "Optimised (annealing)"]
COLOURS = {"Random": "#9aa5b1", "ABC velocity": "#2e6fbb",
           "Optimised (annealing)": "#0f8b6c"}

st.set_page_config(page_title="Warehouse Slotting Optimiser",
                   layout="wide")


@st.cache_data
def load():
    summary = json.loads(
        (ROOT / "outputs" / "summary.json").read_text(encoding="utf-8"))
    assignments = pd.read_csv(ROOT / "outputs" / "assignments.csv")
    convergence = pd.read_csv(ROOT / "outputs" / "convergence.csv")
    aisle_shares = pd.read_csv(
        ROOT / "outputs" / "aisle_pick_shares.csv", index_col=0)
    return summary, assignments, convergence, aisle_shares


summary, assignments, convergence, aisle_shares = load()
headline = summary["headline"]

st.title("Warehouse Slotting Optimiser")
st.caption(
    "Simulated annealing slotting that balances pick velocity and "
    "product affinity, judged on 3,000 held-out orders. "
    "Synthetic data, seed 42. Built by Samiur Rahman."
)

with st.sidebar:
    st.header("Your warehouse economics")
    orders_per_day = st.slider("Orders per day", 100, 3000, 800, 50)
    working_days = st.slider("Working days per year", 200, 365, 250, 5)
    picker_speed = st.slider(
        "Picker travel speed (metres per second)", 0.4, 1.6, 0.8, 0.05)
    labour_cost = st.slider(
        "Picker labour cost (£ per hour)", 10.0, 30.0, 14.0, 0.5)
    st.caption(
        "Savings compare the optimised layout with ABC velocity "
        "slotting, the usual warehouse baseline.")

abc = summary["ABC velocity"]["mean_travel_m"]
opt = summary["Optimised (annealing)"]["mean_travel_m"]
rand = summary["Random"]["mean_travel_m"]
saved_m_per_order = abc - opt
hours_saved = (saved_m_per_order / picker_speed
               * orders_per_day * working_days / 3600)
money_saved = hours_saved * labour_cost

c1, c2, c3, c4 = st.columns(4)
c1.metric("Optimised travel per order", f"{opt:.1f} m",
          f"{headline['optimised_vs_abc_pct']:.1f}% below ABC")
c2.metric("ABC velocity travel", f"{abc:.1f} m",
          f"{headline['abc_vs_random_pct']:.1f}% below random")
c3.metric("Random layout travel", f"{rand:.1f} m")
c4.metric("Estimated saving per year", f"£{money_saved:,.0f}",
          f"{hours_saved:,.0f} picker hours")

tab_layout, tab_results, tab_method = st.tabs(
    ["Warehouse layout", "Results and congestion", "How it works"])

with tab_layout:
    policy = st.radio("Slotting policy", POLICIES, index=2,
                      horizontal=True)
    part = assignments[assignments["policy"] == policy]
    grid = (part.groupby(["bay", "aisle"])["pick_probability"].sum()
            .unstack(fill_value=0))
    fig = px.imshow(
        grid, origin="lower", aspect="auto", color_continuous_scale="YlOrRd",
        labels={"x": "Aisle (depot at front centre, below the plot)",
                "y": "Bay (0 = nearest the front cross-aisle)",
                "color": "Share of picks"},
        title=f"{policy}: pick share by slot position")
    fig.update_layout(height=480)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Hot slots near the front centre are where most picks happen. "
        "The optimised layout keeps velocity near the depot while "
        "also grouping products that are ordered together.")
    top = (part.sort_values("pick_probability", ascending=False)
           .head(12)[["sku_code", "family", "weight_kg", "aisle",
                      "bay", "level", "pick_probability"]])
    st.subheader("Twelve most-picked SKUs and where they sit")
    st.dataframe(top, use_container_width=True, hide_index=True)

with tab_results:
    st.subheader("Travel per held-out order by policy")
    frame = pd.DataFrame(
        [{"policy": p,
          "mean_travel_m": summary[p]["mean_travel_m"],
          "p90_travel_m": summary[p]["p90_travel_m"]}
         for p in POLICIES])
    fig = go.Figure()
    fig.add_bar(x=frame["policy"], y=frame["mean_travel_m"],
                name="Mean travel",
                marker_color=[COLOURS[p] for p in POLICIES])
    fig.add_bar(x=frame["policy"], y=frame["p90_travel_m"],
                name="90th percentile",
                marker_color=[COLOURS[p] for p in POLICIES],
                opacity=0.45)
    fig.update_layout(barmode="group", height=430,
                      yaxis_title="Metres per order")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Pick concentration by aisle")
    fig2 = go.Figure()
    for p in POLICIES:
        fig2.add_scatter(x=aisle_shares.index + 1,
                         y=aisle_shares[p] * 100, mode="lines+markers",
                         name=p, line={"color": COLOURS[p]})
    fig2.update_layout(height=400, xaxis_title="Aisle",
                       yaxis_title="Share of picks (%)")
    st.plotly_chart(fig2, use_container_width=True)
    st.caption(
        "The honest trade-off: the optimised layout concentrates "
        f"{summary['Optimised (annealing)']['max_aisle_pick_share']*100:.1f}% "
        "of picks in its busiest aisle against "
        f"{summary['ABC velocity']['max_aisle_pick_share']*100:.1f}% "
        "for ABC, so picker congestion needs watching at peak.")

with tab_method:
    st.subheader("Simulated annealing convergence")
    fig3 = px.line(convergence, x="iteration", y="best_proxy",
                   labels={"iteration": "Annealing iterations",
                           "best_proxy": "Best proxy objective"},
                   title="Proxy objective over 150,000 swap proposals")
    fig3.update_traces(line_color="#0f8b6c")
    fig3.update_layout(height=400)
    st.plotly_chart(fig3, use_container_width=True)
    sweep = pd.DataFrame(
        headline["annealing"]["weight_sweep_train"])
    st.subheader("Affinity weight chosen on training orders only")
    st.dataframe(sweep, use_container_width=True, hide_index=True)
    st.markdown(
        "The optimiser minimises a proxy objective: pick frequency "
        "times slot distance from the depot, plus a weighted "
        "affinity term for products ordered together. Heavy SKUs "
        "over 12 kg are constrained to ground-level slots. The "
        "affinity weight was selected by simulated travel on the "
        "3,000 training orders; the 3,000 test orders were used "
        "once, for the reported results. Travel uses return "
        "routing: up each visited aisle to the furthest pick and "
        "back to the front cross-aisle.")

"""
Statistics & Analytics Dashboard
==================================
Visualizes memory strength distributions, review history,
STDP weight trajectories, and simulated review intervals.
"""

import numpy as np

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import streamlit as st

from db.models import (
    get_connection, initialize_db, list_decks,
    get_cards_in_deck, get_review_history, get_deck_stats,
)
from benchmark.chart import draw
from benchmark.policies import POLICIES
from snn.scheduler import CardScheduler


def render():
    st.header("📊 Statistics")

    conn = get_connection()
    initialize_db(conn)

    decks = list_decks(conn)
    if not decks:
        st.info("No decks yet. Create one in **Manage Cards**.")
        return

    deck_options = {d["name"]: d["id"] for d in decks}
    chosen = st.selectbox("Select deck", list(deck_options.keys()))
    deck_id = deck_options[chosen]

    stats = get_deck_stats(conn, deck_id)
    cards = get_cards_in_deck(conn, deck_id)

    # -- Summary metrics --
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Cards", stats["total"])
    col2.metric("Reviewed", stats["reviewed"])
    col3.metric("New (unseen)", stats["new"])
    col4.metric("Avg Memory Strength", f"{stats['avg_weight']:.3f}")

    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Memory Distribution", "Review History", "Weight Trajectories", "Algorithm Comparison"
    ])

    with tab1:
        _memory_distribution(cards)

    with tab2:
        _review_history(conn, deck_id)

    with tab3:
        _weight_trajectories(conn, deck_id)

    with tab4:
        _algorithm_comparison()


def _memory_distribution(cards):
    st.subheader("Memory Strength Distribution")
    if not cards:
        st.info("No cards yet.")
        return

    weights = [c["weight"] for c in cards]
    labels = []
    for w in weights:
        if w < 0.15:
            labels.append("New")
        elif w < 0.35:
            labels.append("Learning")
        elif w < 0.60:
            labels.append("Familiar")
        elif w < 0.80:
            labels.append("Strong")
        else:
            labels.append("Mastered")

    df = pd.DataFrame({"weight": weights, "stability": labels})

    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(
            df, x="weight", nbins=20,
            title="Weight Distribution",
            color_discrete_sequence=["#3a86ff"],
            labels={"weight": "Memory Strength (w)", "count": "Cards"}
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        count_df = df["stability"].value_counts().reset_index()
        count_df.columns = ["Stability", "Count"]
        color_map = {
            "New": "#888888", "Learning": "#e07b39",
            "Familiar": "#3a86ff", "Strong": "#06a77d", "Mastered": "#8338ec"
        }
        fig2 = px.pie(
            count_df, names="Stability", values="Count",
            title="Cards by Stability",
            color="Stability", color_discrete_map=color_map
        )
        st.plotly_chart(fig2, use_container_width=True)


def _review_history(conn, deck_id):
    st.subheader("Recent Review History")
    history = get_review_history(conn, limit=100, deck_id=deck_id)
    if not history:
        st.info("No reviews yet. Start studying!")
        return

    df = pd.DataFrame([dict(r) for r in history])
    df["reviewed_at"] = pd.to_datetime(df["reviewed_at"], unit="s")
    df["rating_label"] = df["rating"].map({1: "Again", 2: "Hard", 3: "Good", 4: "Easy"})

    col1, col2 = st.columns(2)

    with col1:
        daily = df.set_index("reviewed_at").resample("D").size().reset_index()
        daily.columns = ["date", "reviews"]
        fig = px.bar(daily, x="date", y="reviews", title="Reviews per Day",
                     color_discrete_sequence=["#3a86ff"])
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        dist = df["rating_label"].value_counts().reset_index()
        dist.columns = ["Rating", "Count"]
        color_map = {"Again": "#c0392b", "Hard": "#e07b39", "Good": "#06a77d", "Easy": "#3a86ff"}
        fig2 = px.bar(dist, x="Rating", y="Count", title="Rating Distribution",
                      color="Rating", color_discrete_map=color_map)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Last 20 Reviews")
    display_df = df[["reviewed_at", "deck_name", "front", "rating_label", "weight_before", "weight_after"]].head(20)
    display_df.columns = ["Time", "Deck", "Card", "Rating", "w Before", "w After"]
    display_df["Card"] = display_df["Card"].str[:50] + "..."
    st.dataframe(display_df, use_container_width=True)


def _weight_trajectories(conn, deck_id: int):
    st.subheader("Memory Strength Over Time")
    st.caption("Weight trajectories for recently reviewed cards.")

    history = get_review_history(conn, limit=500, deck_id=deck_id)
    if not history:
        st.info("No review history yet.")
        return

    df = pd.DataFrame([dict(r) for r in history])

    df["reviewed_at"] = pd.to_datetime(df["reviewed_at"], unit="s")
    df = df.sort_values("reviewed_at")

    top_cards = df["card_id"].value_counts().head(10).index.tolist()
    df_top = df[df["card_id"].isin(top_cards)]

    fig = go.Figure()
    for card_id in top_cards:
        cdf = df_top[df_top["card_id"] == card_id].sort_values("reviewed_at")
        label = cdf["front"].iloc[0][:30] + "..."
        fig.add_trace(go.Scatter(
            x=cdf["reviewed_at"], y=cdf["weight_after"],
            mode="lines+markers", name=label
        ))

    fig.update_layout(
        title="Weight Trajectories (Top 10 Cards)",
        xaxis_title="Date", yaxis_title="Memory Strength (w)",
        yaxis=dict(range=[0, 1]),
        legend=dict(font=dict(size=10))
    )
    st.plotly_chart(fig, use_container_width=True)


def interval_examples(ratings):
    """Replay identical grades at the due times proposed by each policy, in days."""
    ids = np.array([0])
    result = {}
    for policy in POLICIES:
        model = policy(1)
        now = np.zeros(1)
        intervals = []
        for rating in ratings:
            interval = model.update(ids, now, np.array([rating]))
            intervals.append(float(interval[0]))
            now += interval
        result[model.name] = intervals
    return result


def _algorithm_comparison():
    st.subheader("Review intervals by rating sequence")
    patterns = {
        "All Good": [3] * 15,
        "All Easy": [4] * 15,
        "Mixed Good/Hard": ([3, 2] * 8)[:15],
        "Forget and recover": ([3, 3, 4, 1] * 4)[:15],
    }
    ratings = patterns[st.selectbox("Rating scenario", list(patterns))]
    intervals = interval_examples(ratings)
    df = pd.DataFrame(intervals, index=pd.RangeIndex(1, len(ratings)+1, name="Review"))
    fig = px.line(df, markers=True, log_y=True, labels={"value": "Next interval (days)", "variable": "Model"})
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df.assign(Rating=ratings), use_container_width=True)
    st.caption("Each model reviews at its own due time. Days are shown on a logarithmic scale.")
    times = np.r_[0, np.cumsum(intervals["Dual trace"][:-1])]
    st.pyplot(draw(times, ratings))
    st.code("python -m benchmark run", language="bash")

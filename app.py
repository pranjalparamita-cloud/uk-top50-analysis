# ============================================================
#  app.py
#  Atlantic Recording Corporation
#  UK Top 50 — Streamlit Analytics Dashboard
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from analysis import (
    load_data, validate_data, explode_artists,
    artist_appearance_counts, compute_artist_concentration_index,
    compute_diversity_score, unique_artists_per_day,
    add_collaboration_flag, collaboration_by_rank_group,
    build_collaboration_network, collaboration_ratio,
    explicit_share, explicit_by_rank_group, explicit_avg_popularity,
    album_type_distribution, album_size_vs_inclusion, single_vs_album_ratio,
    add_duration_features, duration_vs_popularity,
    content_variety_index, compute_all_kpis
)

# ─────────────────────────────────────────────
# PAGE CONFIG & THEME
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="🇬🇧 UK Top 50 | Atlantic Recording Corp",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for premium look
st.markdown("""
<style>
    /* Main background */
    .main { background-color: #0e1117; }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #1a1f2e, #252b3b);
        border: 1px solid #2d3347;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1117 0%, #161b27 100%);
        border-right: 1px solid #2d3347;
    }

    /* Headers */
    h1 { color: #ffffff !important; }
    h2 { color: #e2e8f0 !important; }
    h3 { color: #cbd5e1 !important; }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #1a1f2e;
        border-radius: 10px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: #94a3b8;
        border-radius: 8px;
        padding: 8px 20px;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        color: white !important;
    }

    /* Divider */
    hr { border-color: #2d3347; }

    /* Banner */
    .banner {
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #4c1d95 100%);
        padding: 30px 40px;
        border-radius: 16px;
        margin-bottom: 24px;
        border: 1px solid #4338ca;
        box-shadow: 0 8px 32px rgba(99, 102, 241, 0.2);
    }
    .banner h1 {
        font-size: 2.2rem;
        margin: 0;
        font-weight: 700;
        background: linear-gradient(90deg, #a5b4fc, #e879f9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .banner p {
        color: #94a3b8;
        margin: 8px 0 0 0;
        font-size: 1rem;
    }

    /* KPI card labels */
    [data-testid="stMetricLabel"] { color: #94a3b8 !important; font-size: 0.85rem; }
    [data-testid="stMetricValue"] { color: #a5b4fc !important; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# Plotly common theme
PLOTLY_THEME = "plotly_dark"
PRIMARY_COLOR = "#6366f1"
SECONDARY_COLOR = "#8b5cf6"
ACCENT_COLOR  = "#e879f9"
GREEN_COLOR   = "#10b981"
RED_COLOR     = "#ef4444"
GOLD_COLOR    = "#f59e0b"

COLOR_SEQUENCE = [
    "#6366f1", "#8b5cf6", "#e879f9", "#10b981",
    "#f59e0b", "#ef4444", "#3b82f6", "#ec4899",
    "#14b8a6", "#f97316",
]

def styled_plotly(fig, title_size=16):
    fig.update_layout(
        template=PLOTLY_THEME,
        paper_bgcolor="rgba(26,31,46,0.8)",
        plot_bgcolor="rgba(26,31,46,0.5)",
        font=dict(family="Inter, sans-serif", color="#cbd5e1"),
        title_font=dict(size=title_size, color="#e2e8f0", family="Inter, sans-serif"),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(0,0,0,0)"),
        margin=dict(t=50, b=30, l=30, r=30),
    )
    fig.update_xaxes(gridcolor="#2d3347", zerolinecolor="#2d3347")
    fig.update_yaxes(gridcolor="#2d3347", zerolinecolor="#2d3347")
    return fig

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 20px 0;'>
        <div style='font-size:3rem;'>🎵</div>
        <div style='font-size:1.1rem; font-weight:700; color:#a5b4fc;'>Atlantic Recording Corp</div>
        <div style='font-size:0.8rem; color:#64748b;'>UK Market Intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📂 Data Upload")
    uploaded_file = st.file_uploader(
        "Upload UK Top 50 CSV",
        type=["csv"],
        help="Upload your uk_top50.csv dataset"
    )

    if uploaded_file:
        st.success("✅ File uploaded successfully!")

    st.markdown("---")
    st.markdown("### 🎛️ Filters")

    # Filters (populated after data load)
    filter_placeholder = st.empty()

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.75rem; color:#475569; text-align:center; padding-top:10px;'>
        Atlantic Recording Corporation<br>
        UK Top 50 Analytics Dashboard<br>
        <span style='color:#6366f1;'>v1.0.0</span>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# BANNER
# ─────────────────────────────────────────────

st.markdown("""
<div class='banner'>
    <h1>🇬🇧 UK Top 50 — Market Intelligence Dashboard</h1>
    <p>Artist Diversity · Collaboration Dynamics · Content Analysis · Release Strategy · Market Structure</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────

@st.cache_data(show_spinner="Loading & processing dataset...")
def get_data(uploaded):
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        # mimic load_data normalisation
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        for col in ["position", "popularity", "duration_ms", "total_tracks"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "is_explicit" in df.columns:
            if df["is_explicit"].dtype == object:
                df["is_explicit"] = df["is_explicit"].str.strip().str.lower().map(
                    {"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False}
                )
            df["is_explicit"] = df["is_explicit"].fillna(False).astype(bool)
        for col in ["song", "artist", "album_type"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip()
        if "album_type" in df.columns:
            df["album_type"] = df["album_type"].str.capitalize()
        return df
    return None

df_raw = get_data(uploaded_file)

# ─── NO DATA STATE ───────────────────────────
if df_raw is None:
    st.markdown("""
    <div style='
        background: linear-gradient(135deg, #1a1f2e, #252b3b);
        border: 2px dashed #4338ca;
        border-radius: 16px;
        padding: 60px;
        text-align: center;
        margin-top: 40px;
    '>
        <div style='font-size:4rem;'>📊</div>
        <h2 style='color:#a5b4fc; margin:16px 0 8px 0;'>Upload Your Dataset to Begin</h2>
        <p style='color:#64748b; font-size:1rem;'>
            Use the sidebar to upload your <code style='color:#e879f9;'>uk_top50.csv</code> file.<br>
            The dashboard will automatically populate all 6 analysis modules.
        </p>
        <div style='margin-top:24px; color:#475569; font-size:0.85rem;'>
            Required columns: date · position · song · artist · popularity ·<br>
            duration_ms · album_type · total_tracks · is_explicit
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ─── PREPARE DERIVED DATA ─────────────────────
df = df_raw.copy()
df_collab  = add_collaboration_flag(df)
df_exploded = explode_artists(df)
df_duration = add_duration_features(df)

# ─── SIDEBAR FILTERS (now data is loaded) ─────
with filter_placeholder.container():
    # Date range
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()
    date_range = st.date_input(
        "📅 Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    # Album type
    album_types = ["All"] + sorted(df["album_type"].dropna().unique().tolist())
    selected_album = st.selectbox("💿 Album Type", album_types)

    # Solo vs Collab
    collab_filter = st.selectbox(
        "🤝 Track Type",
        ["All", "Solo Only", "Collaboration Only"]
    )

    # Artist search
    all_artists = sorted(df_exploded["artist_clean"].dropna().unique().tolist())
    selected_artists = st.multiselect(
        "🎤 Filter by Artist(s)",
        options=all_artists,
        placeholder="Search artists..."
    )

# Apply filters
df_f = df.copy()
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    df_f = df_f[(df_f["date"] >= start) & (df_f["date"] <= end)]

if selected_album != "All":
    df_f = df_f[df_f["album_type"] == selected_album]

df_f_collab = add_collaboration_flag(df_f)
if collab_filter == "Solo Only":
    df_f = df_f[df_f_collab["is_collab"] == False]
elif collab_filter == "Collaboration Only":
    df_f = df_f[df_f_collab["is_collab"] == True]

if selected_artists:
    df_f_exp = explode_artists(df_f)
    matching_songs = df_f_exp[df_f_exp["artist_clean"].isin(selected_artists)]["song"].unique()
    df_f = df_f[df_f["song"].isin(matching_songs)]

# Recalculate derived with filtered data
df_f_collab   = add_collaboration_flag(df_f)
df_f_exploded = explode_artists(df_f)
df_f_duration = add_duration_features(df_f)

# ─────────────────────────────────────────────
# KPI BANNER ROW
# ─────────────────────────────────────────────

st.markdown("### 📐 Key Performance Indicators")
kpis = compute_all_kpis(df_f, df_f_exploded)

kpi_cols = st.columns(4)
kpi_list = list(kpis.items())
for i, (name, value) in enumerate(kpi_list[:4]):
    with kpi_cols[i]:
        formatted = f"{value:.2%}" if "Share" in name and value <= 1 else \
                    f"{value:.4f}" if isinstance(value, float) else str(value)
        st.metric(label=name, value=formatted)

kpi_cols2 = st.columns(5)
for i, (name, value) in enumerate(kpi_list[4:]):
    with kpi_cols2[i]:
        formatted = f"{value:.2f}" if isinstance(value, float) else str(value)
        st.metric(label=name, value=formatted)

st.markdown("---")

# ─────────────────────────────────────────────
# MAIN TABS
# ─────────────────────────────────────────────

tabs = st.tabs([
    "🎤 Artist Dominance",
    "🤝 Collaborations",
    "🔞 Explicit Content",
    "💿 Album & Release",
    "⏱️ Track Duration",
    "📊 Market Structure",
    "🔎 Data Validation",
])

# ══════════════════════════════════════════════
# TAB 1 — ARTIST DOMINANCE
# ══════════════════════════════════════════════

with tabs[0]:
    st.markdown("## 🎤 Artist Dominance & Diversity Analysis")
    st.markdown("Understanding how chart presence is distributed across artists in the UK market.")

    col1, col2 = st.columns([2, 1])

    with col1:
        top_n = st.slider("Top N Artists", 5, 30, 15, key="top_n_slider")
        top_artists = artist_appearance_counts(df_f_exploded, top_n=top_n)

        fig = px.bar(
            top_artists,
            x="appearances",
            y="artist",
            orientation="h",
            title=f"🏆 Top {top_n} Artists by Playlist Appearances",
            color="appearances",
            color_continuous_scale=["#312e81", "#6366f1", "#e879f9"],
            labels={"appearances": "Total Appearances", "artist": "Artist"},
            text="appearances",
        )
        fig.update_traces(textposition="outside", textfont_color="#e2e8f0")
        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            showlegend=False,
            coloraxis_showscale=False,
            height=500,
        )
        st.plotly_chart(styled_plotly(fig), use_container_width=True)

    with col2:
        st.markdown("#### 🧮 Artist Dominance Metrics")

        aci = compute_artist_concentration_index(df_f_exploded)
        ds  = compute_diversity_score(df_f, df_f_exploded)

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=aci * 100,
            title={"text": "Artist Concentration Index (%)", "font": {"color": "#e2e8f0"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                "bar": {"color": PRIMARY_COLOR},
                "steps": [
                    {"range": [0, 33], "color": "#1e3a2f"},
                    {"range": [33, 66], "color": "#3b2f1a"},
                    {"range": [66, 100], "color": "#3b1a1a"},
                ],
                "threshold": {
                    "line": {"color": ACCENT_COLOR, "width": 3},
                    "thickness": 0.75,
                    "value": aci * 100,
                },
                "bgcolor": "#1a1f2e",
            },
            number={"suffix": "%", "font": {"color": "#a5b4fc"}},
        ))
        fig_gauge.update_layout(
            paper_bgcolor="rgba(26,31,46,0.8)",
            font={"color": "#cbd5e1"},
            height=280,
            margin=dict(t=60, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        st.markdown(f"""
        <div style='background:#1a1f2e; border-radius:12px; padding:16px; border:1px solid #2d3347;'>
            <div style='font-size:0.85rem; color:#64748b;'>Diversity Score</div>
            <div style='font-size:1.8rem; font-weight:700; color:#10b981;'>{ds:.4f}</div>
            <div style='font-size:0.75rem; color:#475569; margin-top:4px;'>Unique Artists / Total Entries</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        unique_count = df_f_exploded["artist_clean"].nunique()
        st.markdown(f"""
        <div style='background:#1a1f2e; border-radius:12px; padding:16px; border:1px solid #2d3347;'>
            <div style='font-size:0.85rem; color:#64748b;'>Unique Artists</div>
            <div style='font-size:1.8rem; font-weight:700; color:#6366f1;'>{unique_count}</div>
            <div style='font-size:0.75rem; color:#475569; margin-top:4px;'>In filtered date range</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Unique artists over time
    if df_f["date"].nunique() > 1:
        daily_unique = unique_artists_per_day(df_f_exploded)
        fig2 = px.area(
            daily_unique,
            x="date",
            y="unique_artists",
            title="📅 Unique Artists per Day in UK Top 50",
            labels={"date": "Date", "unique_artists": "Unique Artists"},
            color_discrete_sequence=[PRIMARY_COLOR],
        )
        fig2.update_traces(fill="tozeroy", fillcolor="rgba(99,102,241,0.15)", line_color=PRIMARY_COLOR)
        st.plotly_chart(styled_plotly(fig2), use_container_width=True)

    # Artist leaderboard table
    st.markdown("#### 🏅 Artist Leaderboard")
    leaderboard = artist_appearance_counts(df_f_exploded, top_n=50)
    leaderboard.insert(0, "🏅 Rank", range(1, len(leaderboard) + 1))
    leaderboard.columns = ["🏅 Rank", "Artist", "Appearances", "Internal Rank"]
    leaderboard = leaderboard.drop(columns=["Internal Rank"])
    st.dataframe(
        leaderboard.style.background_gradient(subset=["Appearances"], cmap="Purples"),
        use_container_width=True,
        height=400,
    )


# ══════════════════════════════════════════════
# TAB 2 — COLLABORATIONS
# ══════════════════════════════════════════════

with tabs[1]:
    st.markdown("## 🤝 Collaboration Structure Analysis")
    st.markdown("Mapping the UK chart's collaboration ecosystem — who works with whom, and how often.")

    col1, col2, col3 = st.columns(3)

    c_ratio = collaboration_ratio(df_f)
    df_fc = add_collaboration_flag(df_f)
    collab_types = df_fc["collab_type"].value_counts()

    with col1:
        st.markdown(f"""
        <div style='background:linear-gradient(135deg,#1e1b4b,#312e81); border-radius:12px;
                    padding:20px; text-align:center; border:1px solid #4338ca;'>
            <div style='font-size:0.85rem; color:#a5b4fc;'>Collaboration Ratio</div>
            <div style='font-size:2.5rem; font-weight:800; color:#e879f9;'>{c_ratio:.1%}</div>
            <div style='font-size:0.75rem; color:#64748b;'>of tracks are collaborations</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        solo_n = int(collab_types.get("Solo", 0))
        st.markdown(f"""
        <div style='background:linear-gradient(135deg,#064e3b,#065f46); border-radius:12px;
                    padding:20px; text-align:center; border:1px solid #10b981;'>
            <div style='font-size:0.85rem; color:#6ee7b7;'>Solo Tracks</div>
            <div style='font-size:2.5rem; font-weight:800; color:#10b981;'>{solo_n}</div>
            <div style='font-size:0.75rem; color:#64748b;'>single-artist tracks</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        collab_n = int(df_fc["is_collab"].sum())
        st.markdown(f"""
        <div style='background:linear-gradient(135deg,#4c1d95,#6d28d9); border-radius:12px;
                    padding:20px; text-align:center; border:1px solid #7c3aed;'>
            <div style='font-size:0.85rem; color:#c4b5fd;'>Collaboration Tracks</div>
            <div style='font-size:2.5rem; font-weight:800; color:#a78bfa;'>{collab_n}</div>
            <div style='font-size:0.75rem; color:#64748b;'>multi-artist tracks</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        # Collab type donut
        ct_df = collab_types.reset_index()
        ct_df.columns = ["Type", "Count"]
        fig_donut = px.pie(
            ct_df,
            values="Count",
            names="Type",
            title="🎭 Solo vs Duo vs Multi-Artist Distribution",
            hole=0.55,
            color_discrete_sequence=COLOR_SEQUENCE,
        )
        fig_donut.update_traces(
            textposition="outside",
            textinfo="label+percent",
            textfont_color="#e2e8f0",
        )
        st.plotly_chart(styled_plotly(fig_donut), use_container_width=True)

    with col_b:
        # Collaboration by rank group
        collab_rank = collaboration_by_rank_group(df_f)
        fig_rank = px.bar(
            collab_rank,
            x="rank_group",
            y="collab_rate_%",
            title="📊 Collaboration Rate by Rank Group",
            color="rank_group",
            color_discrete_sequence=COLOR_SEQUENCE,
            labels={"rank_group": "Rank Group", "collab_rate_%": "Collaboration Rate (%)"},
            text="collab_rate_%",
        )
        fig_rank.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(styled_plotly(fig_rank), use_container_width=True)

    # Collaboration Network
    st.markdown("---")
    st.markdown("#### 🕸️ Artist Collaboration Network")

    G = build_collaboration_network(df_f)
    if len(G.nodes) > 0:
        min_edge_weight = st.slider(
            "Minimum Collaboration Frequency (edge weight)",
            1, max(nx.get_edge_attributes(G, "weight").values(), default=1), 1
        )

        G_filtered = nx.Graph([
            (u, v, d) for u, v, d in G.edges(data=True)
            if d["weight"] >= min_edge_weight
        ])

        if len(G_filtered.nodes) > 0:
            pos = nx.spring_layout(G_filtered, seed=42, k=1.5)
            degrees = dict(G_filtered.degree())

            edge_x, edge_y = [], []
            for edge in G_filtered.edges():
                x0, y0 = pos[edge[0]]
                x1, y1 = pos[edge[1]]
                edge_x += [x0, x1, None]
                edge_y += [y0, y1, None]

            node_x = [pos[n][0] for n in G_filtered.nodes()]
            node_y = [pos[n][1] for n in G_filtered.nodes()]
            node_sizes = [10 + degrees[n] * 8 for n in G_filtered.nodes()]
            node_labels = list(G_filtered.nodes())

            fig_net = go.Figure()
            fig_net.add_trace(go.Scatter(
                x=edge_x, y=edge_y,
                mode="lines",
                line=dict(width=1, color="rgba(99,102,241,0.3)"),
                hoverinfo="none",
            ))
            fig_net.add_trace(go.Scatter(
                x=node_x, y=node_y,
                mode="markers+text",
                text=node_labels,
                textposition="top center",
                textfont=dict(size=9, color="#cbd5e1"),
                hovertemplate="<b>%{text}</b><br>Connections: %{marker.size}<extra></extra>",
                marker=dict(
                    size=node_sizes,
                    color=[degrees[n] for n in G_filtered.nodes()],
                    colorscale=[[0, "#312e81"], [0.5, "#6366f1"], [1, "#e879f9"]],
                    showscale=True,
                    colorbar=dict(title="Degree", tickfont=dict(color="#94a3b8")),
                    line=dict(width=1, color="#1a1f2e"),
                ),
            ))
            fig_net.update_layout(
                template=PLOTLY_THEME,
                paper_bgcolor="rgba(26,31,46,0.8)",
                plot_bgcolor="rgba(26,31,46,0.5)",
                showlegend=False,
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                height=500,
                title="🕸️ UK Artist Collaboration Network",
                title_font=dict(color="#e2e8f0"),
                margin=dict(t=50, b=20, l=20, r=20),
            )
            st.plotly_chart(fig_net, use_container_width=True)

            st.markdown(f"""
            <div style='display:flex; gap:16px; flex-wrap:wrap;'>
                <div style='background:#1a1f2e; border-radius:10px; padding:12px 20px; border:1px solid #2d3347;'>
                    <span style='color:#64748b; font-size:0.8rem;'>Network Nodes</span><br>
                    <span style='color:#6366f1; font-weight:700; font-size:1.3rem;'>{len(G_filtered.nodes)}</span>
                </div>
                <div style='background:#1a1f2e; border-radius:10px; padding:12px 20px; border:1px solid #2d3347;'>
                    <span style='color:#64748b; font-size:0.8rem;'>Collaboration Edges</span><br>
                    <span style='color:#8b5cf6; font-weight:700; font-size:1.3rem;'>{len(G_filtered.edges)}</span>
                </div>
                <div style='background:#1a1f2e; border-radius:10px; padding:12px 20px; border:1px solid #2d3347;'>
                    <span style='color:#64748b; font-size:0.8rem;'>Avg Connections</span><br>
                    <span style='color:#e879f9; font-weight:700; font-size:1.3rem;'>{np.mean(list(degrees.values())):.2f}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("No collaboration pairs meet the minimum frequency threshold.")
    else:
        st.info("No collaboration data available for the current filters.")


# ══════════════════════════════════════════════
# TAB 3 — EXPLICIT CONTENT
# ══════════════════════════════════════════════

with tabs[2]:
    st.markdown("## 🔞 Explicit Content Analysis")
    st.markdown("Understanding UK listener sensitivity and cultural content preferences.")

    exp = explicit_share(df_f)
    col1, col2 = st.columns([1, 2])

    with col1:
        # Donut chart
        fig_exp = go.Figure(go.Pie(
            labels=["🔞 Explicit", "✅ Clean"],
            values=[exp["explicit"], exp["clean"]],
            hole=0.65,
            marker=dict(colors=[RED_COLOR, GREEN_COLOR]),
            textinfo="label+percent",
            textfont=dict(color="#e2e8f0", size=13),
        ))
        fig_exp.add_annotation(
            text=f"{exp['explicit_pct']}%<br><span style='font-size:12px'>Explicit</span>",
            x=0.5, y=0.5,
            font=dict(size=18, color="#ef4444"),
            showarrow=False,
        )
        fig_exp.update_layout(
            paper_bgcolor="rgba(26,31,46,0.8)",
            font=dict(color="#cbd5e1"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            title="Explicit vs Clean Content Split",
            title_font=dict(color="#e2e8f0"),
            height=350,
            margin=dict(t=50, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_exp, use_container_width=True)

        st.markdown(f"""
        <div style='display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:10px;'>
            <div style='background:#1a1f2e; border-radius:10px; padding:14px; text-align:center; border:1px solid #ef4444;'>
                <div style='font-size:0.8rem; color:#ef4444;'>🔞 Explicit</div>
                <div style='font-size:1.6rem; font-weight:700; color:#fca5a5;'>{exp['explicit']}</div>
                <div style='font-size:0.7rem; color:#64748b;'>{exp['explicit_pct']}%</div>
            </div>
            <div style='background:#1a1f2e; border-radius:10px; padding:14px; text-align:center; border:1px solid #10b981;'>
                <div style='font-size:0.8rem; color:#10b981;'>✅ Clean</div>
                <div style='font-size:1.6rem; font-weight:700; color:#6ee7b7;'>{exp['clean']}</div>
                <div style='font-size:0.7rem; color:#64748b;'>{exp['clean_pct']}%</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        # Explicit by rank group
        exp_rank = explicit_by_rank_group(df_f)
        fig_erg = px.bar(
            exp_rank,
            x="rank_group",
            y="explicit_%",
            title="🔞 Explicit Content Rate by Chart Position Group",
            color="explicit_%",
            color_continuous_scale=["#064e3b", "#f59e0b", "#ef4444"],
            labels={"rank_group": "Rank Group", "explicit_%": "Explicit Content (%)"},
            text="explicit_%",
        )
        fig_erg.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_erg.update_layout(coloraxis_showscale=False, height=350)
        st.plotly_chart(styled_plotly(fig_erg), use_container_width=True)

    st.markdown("---")

    # Explicit vs popularity
    exp_pop = explicit_avg_popularity(df_f)
    exp_pop["Type"] = exp_pop["Explicit"].map({True: "🔞 Explicit", False: "✅ Clean"})
    col3, col4 = st.columns(2)

    with col3:
        fig_pop = px.bar(
            exp_pop,
            x="Type",
            y="Avg Popularity",
            title="📈 Average Popularity: Explicit vs Clean",
            color="Type",
            color_discrete_sequence=[RED_COLOR, GREEN_COLOR],
            text="Avg Popularity",
        )
        fig_pop.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        st.plotly_chart(styled_plotly(fig_pop), use_container_width=True)

    with col4:
        fig_med = px.bar(
            exp_pop,
            x="Type",
            y="Median Popularity",
            title="📊 Median Popularity: Explicit vs Clean",
            color="Type",
            color_discrete_sequence=[RED_COLOR, GREEN_COLOR],
            text="Median Popularity",
        )
        fig_med.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        st.plotly_chart(styled_plotly(fig_med), use_container_width=True)

    # Explicit over time
    if df_f["date"].nunique() > 1:
        daily_exp = df_f.groupby("date")["is_explicit"].mean().reset_index()
        daily_exp.columns = ["date", "explicit_rate"]
        daily_exp["explicit_rate_pct"] = daily_exp["explicit_rate"] * 100

        fig_time = px.line(
            daily_exp,
            x="date",
            y="explicit_rate_pct",
            title="📅 Explicit Content Rate Over Time",
            labels={"date": "Date", "explicit_rate_pct": "Explicit Rate (%)"},
            color_discrete_sequence=[RED_COLOR],
        )
        fig_time.add_hline(
            y=daily_exp["explicit_rate_pct"].mean(),
            line_dash="dash",
            line_color=GOLD_COLOR,
            annotation_text=f"Avg: {daily_exp['explicit_rate_pct'].mean():.1f}%",
            annotation_font_color=GOLD_COLOR,
        )
        st.plotly_chart(styled_plotly(fig_time), use_container_width=True)


# ══════════════════════════════════════════════
# TAB 4 — ALBUM & RELEASE
# ══════════════════════════════════════════════

with tabs[3]:
    st.markdown("## 💿 Album Structure & Release Strategy Analysis")
    st.markdown("How release format — single vs album — shapes chart performance in the UK.")

    col1, col2 = st.columns([1, 1])

    with col1:
        album_dist = album_type_distribution(df_f)
        fig_alb = px.pie(
            album_dist,
            values="count",
            names="album_type",
            title="💿 Album Type Distribution",
            hole=0.55,
            color_discrete_sequence=COLOR_SEQUENCE,
        )
        fig_alb.update_traces(
            textinfo="label+percent+value",
            textfont_color="#e2e8f0",
        )
        st.plotly_chart(styled_plotly(fig_alb), use_container_width=True)

    with col2:
        sar = single_vs_album_ratio(df_f)
        st.markdown(f"""
        <div style='background:linear-gradient(135deg,#1e1b4b,#312e81); border-radius:16px;
                    padding:30px; text-align:center; border:1px solid #4338ca; margin-bottom:16px;'>
            <div style='font-size:0.9rem; color:#a5b4fc;'>Single vs Album Ratio</div>
            <div style='font-size:3rem; font-weight:800; color:#e879f9;'>{sar:.2f}</div>
            <div style='font-size:0.8rem; color:#64748b; margin-top:8px;'>
                {'Singles dominate the UK chart ✅' if sar > 1 else 'Albums dominate the UK chart 📀'}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Album type vs avg popularity
        alb_pop = df_f.groupby("album_type").agg(
            avg_pop=("popularity", "mean"),
            avg_pos=("position", "mean"),
            count=("song", "count"),
        ).reset_index().round(2)

        fig_alb2 = px.bar(
            alb_pop,
            x="album_type",
            y="avg_pop",
            title="🎯 Average Popularity by Album Type",
            color="album_type",
            color_discrete_sequence=COLOR_SEQUENCE,
            text="avg_pop",
        )
        fig_alb2.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        st.plotly_chart(styled_plotly(fig_alb2), use_container_width=True)

    st.markdown("---")
    st.markdown("#### 📦 Album Size vs Chart Inclusion")

    alb_size = album_size_vs_inclusion(df_f)
    col3, col4 = st.columns(2)

    with col3:
        fig_size = px.bar(
            alb_size,
            x="album_size_bucket",
            y="count",
            title="📦 Chart Presence by Album Size",
            color="album_size_bucket",
            color_discrete_sequence=COLOR_SEQUENCE,
            text="count",
            labels={"album_size_bucket": "Album Size", "count": "Chart Entries"},
        )
        fig_size.update_traces(textposition="outside")
        st.plotly_chart(styled_plotly(fig_size), use_container_width=True)

    with col4:
        fig_size2 = px.scatter(
            alb_size,
            x="avg_position",
            y="avg_popularity",
            size="count",
            color="album_size_bucket",
            color_discrete_sequence=COLOR_SEQUENCE,
            title="🎯 Album Size: Avg Position vs Popularity",
            labels={
                "avg_position": "Avg Chart Position (lower = better)",
                "avg_popularity": "Avg Popularity Score",
            },
            text="album_size_bucket",
        )
        fig_size2.update_traces(textposition="top center", textfont_size=10)
        fig_size2.update_xaxes(autorange="reversed")
        st.plotly_chart(styled_plotly(fig_size2), use_container_width=True)

    st.markdown("#### 📋 Album Size Summary Table")
    st.dataframe(
        alb_size.style.background_gradient(subset=["avg_popularity"], cmap="Purples"),
        use_container_width=True,
    )


# ══════════════════════════════════════════════
# TAB 5 — TRACK DURATION
# ══════════════════════════════════════════════

with tabs[4]:
    st.markdown("## ⏱️ Track Duration & Format Analysis")
    st.markdown("Examining how track length correlates with popularity and chart position in the UK.")

    col1, col2 = st.columns(2)

    with col1:
        # Duration histogram
        fig_hist = px.histogram(
            df_f_duration.dropna(subset=["duration_min"]),
            x="duration_min",
            nbins=40,
            title="📊 Track Duration Distribution",
            color_discrete_sequence=[PRIMARY_COLOR],
            labels={"duration_min": "Duration (minutes)", "count": "Track Count"},
        )
        fig_hist.add_vline(
            x=df_f_duration["duration_min"].mean(),
            line_dash="dash",
            line_color=GOLD_COLOR,
            annotation_text=f"Mean: {df_f_duration['duration_min'].mean():.2f} min",
            annotation_font_color=GOLD_COLOR,
        )
        fig_hist.add_vline(
            x=df_f_duration["duration_min"].median(),
            line_dash="dot",
            line_color=GREEN_COLOR,
            annotation_text=f"Median: {df_f_duration['duration_min'].median():.2f} min",
            annotation_font_color=GREEN_COLOR,
        )
        st.plotly_chart(styled_plotly(fig_hist), use_container_width=True)

    with col2:
        # Duration bucket distribution
        bucket_dist = df_f_duration["duration_bucket"].value_counts().reset_index()
        bucket_dist.columns = ["bucket", "count"]
        fig_bkt = px.bar(
            bucket_dist,
            x="bucket",
            y="count",
            title="⏱️ Short-Form vs Long-Form Track Breakdown",
            color="bucket",
            color_discrete_sequence=COLOR_SEQUENCE,
            text="count",
            labels={"bucket": "Duration Category", "count": "Track Count"},
        )
        fig_bkt.update_traces(textposition="outside")
        st.plotly_chart(styled_plotly(fig_bkt), use_container_width=True)

    st.markdown("---")

    dur_pop = duration_vs_popularity(df_f)
    col3, col4 = st.columns(2)

    with col3:
        fig_dp = px.bar(
            dur_pop,
            x="duration_bucket",
            y="avg_popularity",
            title="🎯 Avg Popularity by Duration Category",
            color="duration_bucket",
            color_discrete_sequence=COLOR_SEQUENCE,
            text="avg_popularity",
            labels={"duration_bucket": "Duration", "avg_popularity": "Avg Popularity"},
        )
        fig_dp.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        st.plotly_chart(styled_plotly(fig_dp), use_container_width=True)

    with col4:
        fig_dpos = px.bar(
            dur_pop,
            x="duration_bucket",
            y="avg_position",
            title="📍 Avg Chart Position by Duration Category",
            color="duration_bucket",
            color_discrete_sequence=COLOR_SEQUENCE,
            text="avg_position",
            labels={"duration_bucket": "Duration", "avg_position": "Avg Position (lower = better)"},
        )
        fig_dpos.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig_dpos.update_yaxes(autorange="reversed")
        st.plotly_chart(styled_plotly(fig_dpos), use_container_width=True)

    # Duration vs popularity scatter
    st.markdown("#### 🔬 Duration vs Popularity (Individual Tracks)")
    fig_scatter = px.scatter(
        df_f_duration.dropna(subset=["duration_min", "popularity"]),
        x="duration_min",
        y="popularity",
        color="duration_bucket",
        size="popularity",
        hover_data=["song", "artist", "position"],
        title="⏱️ Duration vs Popularity — All Tracks",
        color_discrete_sequence=COLOR_SEQUENCE,
        labels={"duration_min": "Duration (minutes)", "popularity": "Popularity Score"},
        opacity=0.7,
    )
    fig_scatter.update_layout(height=450)
    st.plotly_chart(styled_plotly(fig_scatter), use_container_width=True)

    st.markdown("#### 📋 Duration Summary by Category")
    st.dataframe(
        dur_pop.style.background_gradient(subset=["avg_popularity"], cmap="Purples"),
        use_container_width=True,
    )


# ══════════════════════════════════════════════
# TAB 6 — MARKET STRUCTURE
# ══════════════════════════════════════════════

with tabs[5]:
    st.markdown("## 📊 UK Market Structure — Comprehensive View")
    st.markdown("Holistic market intelligence combining all structural dimensions of the UK Top 50.")

    # Full KPI dashboard
    st.markdown("### 🧮 All KPIs — Detailed View")
    kpis_full = compute_all_kpis(df_f, df_f_exploded)

    kpi_df = pd.DataFrame([
        {
            "KPI": k,
            "Value": f"{v:.4f}" if isinstance(v, float) else str(v),
            "Interpretation": {
                "Artist Concentration Index": "0=diverse, 1=monopoly. Top-5 artists' share.",
                "Unique Artist Count": "Total distinct artists in filtered period.",
                "Collaboration Ratio": "Share of chart entries featuring multiple artists.",
                "Explicit Content Share (%)": "% of tracks flagged as explicit.",
                "Single vs Album Ratio": ">1 means Singles dominate; <1 Albums dominate.",
                "Content Variety Index": "0=homogeneous, 1=highly varied market.",
                "Avg Artists Per Collab Track": "Mean number of artists on collab tracks.",
                "Total Unique Songs": "Distinct track titles in filtered dataset.",
                "Total Snapshot Days": "Number of daily snapshots included.",
            }.get(k, "—")
        }
        for k, v in kpis_full.items()
    ])
    st.dataframe(kpis_full, use_container_width=True)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        # Radar / Spider chart of market structure
        cats = ["Artist\nDiversity", "Collab\nPrevalence", "Explicit\nContent",
                "Single\nDominance", "Content\nVariety"]

        aci_val = compute_artist_concentration_index(df_f_exploded)
        ds_val  = compute_diversity_score(df_f, df_f_exploded)
        cr_val  = collaboration_ratio(df_f)
        exp_val = df_f["is_explicit"].mean()
        sar_val = min(single_vs_album_ratio(df_f), 5) / 5  # normalise 0-1
        cvi_val = content_variety_index(df_f, df_f_exploded)

        vals = [
            ds_val,
            cr_val,
            exp_val,
            sar_val,
            cvi_val,
        ]

        fig_radar = go.Figure(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=cats + [cats[0]],
            fill="toself",
            fillcolor="rgba(99,102,241,0.2)",
            line=dict(color=PRIMARY_COLOR, width=2),
            name="UK Market",
            marker=dict(color=ACCENT_COLOR, size=8),
        ))
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1], tickfont=dict(color="#94a3b8")),
                angularaxis=dict(tickfont=dict(color="#e2e8f0")),
                bgcolor="rgba(26,31,46,0.5)",
            ),
            showlegend=False,
            paper_bgcolor="rgba(26,31,46,0.8)",
            title=dict(text="🕷️ UK Market Structure Radar", font=dict(color="#e2e8f0")),
            height=400,
            margin=dict(t=60, b=40, l=60, r=60),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with col2:
        # Popularity distribution
        fig_pop_box = px.box(
            df_f,
            x="album_type",
            y="popularity",
            title="🎯 Popularity Distribution by Album Type",
            color="album_type",
            color_discrete_sequence=COLOR_SEQUENCE,
            points="all",
        )
        fig_pop_box.update_layout(showlegend=False, height=400)
        st.plotly_chart(styled_plotly(fig_pop_box), use_container_width=True)

    # Heatmap: Artist appearances by position bucket
    st.markdown("---")
    st.markdown("#### 🌡️ Artist Position Heatmap (Top Artists × Rank Buckets)")

    top10_artists = artist_appearance_counts(df_f_exploded, top_n=10)["artist"].tolist()
    df_heat = df_f_exploded[df_f_exploded["artist_clean"].isin(top10_artists)].copy()

    def pos_bucket(p):
        if p <= 10: return "Top 10"
        elif p <= 25: return "11–25"
        else: return "26–50"

    df_heat["pos_bucket"] = df_heat["position"].apply(pos_bucket)
    heat_pivot = df_heat.pivot_table(
        index="artist_clean",
        columns="pos_bucket",
        values="song",
        aggfunc="count",
        fill_value=0,
    ).reindex(columns=["Top 10", "11–25", "26–50"], fill_value=0)

    fig_hmap = px.imshow(
        heat_pivot,
        title="🌡️ Artist Appearances by Position Bucket",
        color_continuous_scale=[[0, "#0e1117"], [0.5, "#312e81"], [1, "#e879f9"]],
        aspect="auto",
        labels=dict(x="Chart Position Group", y="Artist", color="Appearances"),
    )
    fig_hmap.update_layout(
        paper_bgcolor="rgba(26,31,46,0.8)",
        plot_bgcolor="rgba(26,31,46,0.5)",
        font=dict(color="#cbd5e1"),
        title_font=dict(color="#e2e8f0"),
        height=400,
        margin=dict(t=60, b=30, l=30, r=30),
    )
    st.plotly_chart(fig_hmap, use_container_width=True)


# ══════════════════════════════════════════════
# TAB 7 — DATA VALIDATION
# ══════════════════════════════════════════════

with tabs[6]:
    st.markdown("## 🔎 Data Validation & Quality Report")
    st.markdown("Ensuring dataset integrity before drawing business conclusions.")

    report = validate_data(df)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Rows", f"{report['total_rows']:,}")
    with col2:
        st.metric("Unique Dates", report["unique_dates"])
    with col3:
        st.metric("Unique Songs", f"{report['unique_songs']:,}")
    with col4:
        st.metric("Duplicate Rows", report["duplicate_rows"])

    st.markdown("---")
    col5, col6 = st.columns(2)

    with col5:
        st.markdown("#### 📅 Date Range")
        st.markdown(f"""
        <div style='background:#1a1f2e; border-radius:12px; padding:20px; border:1px solid #2d3347;'>
            <div style='display:flex; justify-content:space-between; margin-bottom:10px;'>
                <div>
                    <div style='font-size:0.8rem; color:#64748b;'>From</div>
                    <div style='font-size:1.2rem; font-weight:700; color:#a5b4fc;'>
                        {report['date_range'][0].strftime('%d %b %Y') if hasattr(report['date_range'][0], 'strftime') else 'N/A'}
                    </div>
                </div>
                <div style='color:#4338ca; font-size:1.5rem;'>→</div>
                <div>
                    <div style='font-size:0.8rem; color:#64748b;'>To</div>
                    <div style='font-size:1.2rem; font-weight:700; color:#a5b4fc;'>
                        {report['date_range'][1].strftime('%d %b %Y') if hasattr(report['date_range'][1], 'strftime') else 'N/A'}
                    </div>
                </div>
            </div>
            <div style='font-size:0.75rem; color:#475569;'>Position Range: {report['position_range'][0]} → {report['position_range'][1]}</div>
        </div>
        """, unsafe_allow_html=True)

    with col6:
        st.markdown("#### ❓ Missing Values")
        missing = {k: v for k, v in report["missing_values"].items() if v > 0}
        if missing:
            miss_df = pd.DataFrame(list(missing.items()), columns=["Column", "Missing Count"])
            miss_df["Missing %"] = (miss_df["Missing Count"] / report["total_rows"] * 100).round(2)
            fig_miss = px.bar(
                miss_df,
                x="Column",
                y="Missing %",
                color="Missing %",
                color_continuous_scale=["#065f46", "#f59e0b", "#ef4444"],
                text="Missing %",
                title="Missing Values by Column",
            )
            fig_miss.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_miss.update_layout(coloraxis_showscale=False, height=280, margin=dict(t=40))
            st.plotly_chart(styled_plotly(fig_miss), use_container_width=True)
        else:
            st.markdown("""
            <div style='background:linear-gradient(135deg,#064e3b,#065f46); border-radius:12px;
                        padding:30px; text-align:center; border:1px solid #10b981; margin-top:10px;'>
                <div style='font-size:2rem;'>✅</div>
                <div style='color:#6ee7b7; font-weight:700; font-size:1.1rem;'>No Missing Values!</div>
                <div style='color:#64748b; font-size:0.85rem; margin-top:6px;'>Dataset is complete</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📋 Raw Dataset Preview")

    search_song = st.text_input("🔍 Search song or artist", "")
    display_df = df.copy()
    if search_song:
        mask = (
            display_df["song"].str.contains(search_song, case=False, na=False) |
            display_df["artist"].str.contains(search_song, case=False, na=False)
        )
        display_df = display_df[mask]

    st.dataframe(
        display_df.head(200),
        use_container_width=True,
        height=400,
    )
    st.caption(f"Showing {min(200, len(display_df))} of {len(display_df):,} rows")

    # Download filtered data
    csv_export = df_f.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Filtered Dataset as CSV",
        data=csv_export,
        file_name="uk_top50_filtered.csv",
        mime="text/csv",
        type="primary",
    )

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align:center; padding:20px 0; color:#475569; font-size:0.8rem;'>
    <span style='color:#6366f1; font-weight:600;'>Atlantic Recording Corporation</span> · 
    UK Top 50 Market Intelligence Dashboard · 
    Built with Streamlit & Plotly · 
    <span style='color:#8b5cf6;'>v1.0.0</span>
</div>
""", unsafe_allow_html=True)
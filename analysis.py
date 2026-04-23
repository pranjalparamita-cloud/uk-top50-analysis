# ============================================================
#  analysis.py
#  Atlantic Recording Corporation — UK Top 50 Analysis Engine
# ============================================================

import pandas as pd
import numpy as np
import networkx as nx
from collections import Counter

# ─────────────────────────────────────────────
# 1. DATA LOADING & VALIDATION
# ─────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the UK Top 50 CSV dataset and enforce schema.
    Automatically parses dates and normalises column names.
    """
    df = pd.read_csv(filepath)

    # Normalise column names (lowercase, strip spaces)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Parse date column
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Ensure numeric types
    for col in ["position", "popularity", "duration_ms", "total_tracks"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Normalise is_explicit to boolean
    if "is_explicit" in df.columns:
        if df["is_explicit"].dtype == object:
            df["is_explicit"] = df["is_explicit"].str.strip().str.lower().map(
                {"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False}
            )
        df["is_explicit"] = df["is_explicit"].astype(bool)

    # Normalise text fields
    for col in ["song", "artist", "album_type"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Normalise album_type capitalisation
    if "album_type" in df.columns:
        df["album_type"] = df["album_type"].str.capitalize()

    return df


def validate_data(df: pd.DataFrame) -> dict:
    """
    Run data quality checks and return a validation report dictionary.
    """
    report = {
        "total_rows": len(df),
        "date_range": (df["date"].min(), df["date"].max()) if "date" in df.columns else ("N/A", "N/A"),
        "unique_dates": df["date"].nunique() if "date" in df.columns else 0,
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": df.duplicated().sum(),
        "position_range": (df["position"].min(), df["position"].max()) if "position" in df.columns else ("N/A", "N/A"),
        "unique_songs": df["song"].nunique() if "song" in df.columns else 0,
        "unique_artists_raw": df["artist"].nunique() if "artist" in df.columns else 0,
    }
    return report


# ─────────────────────────────────────────────
# 2. ARTIST PARSING & NORMALISATION
# ─────────────────────────────────────────────

def split_artists(artist_str: str) -> list:
    """
    Split a raw artist string into a clean list of individual artists.
    Handles delimiters: &, feat., ft., x, with, ,
    """
    import re
    if pd.isna(artist_str):
        return []
    # Replace common delimiters with a standard separator
    artist_str = re.sub(
        r'\s*(feat\.|ft\.|featuring|x(?=\s)|with|&)\s*',
        '|', artist_str, flags=re.IGNORECASE
    )
    # Also split on commas not inside parentheses
    artist_str = re.sub(r',(?![^(]*\))', '|', artist_str)
    artists = [a.strip() for a in artist_str.split('|') if a.strip()]
    return artists


def explode_artists(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create an exploded dataframe where each row = one artist appearance.
    Adds 'artist_clean' column.
    """
    df = df.copy()
    df["artist_list"] = df["artist"].apply(split_artists)
    df_exploded = df.explode("artist_list").rename(columns={"artist_list": "artist_clean"})
    df_exploded["artist_clean"] = df_exploded["artist_clean"].str.strip()
    return df_exploded


# ─────────────────────────────────────────────
# 3. ARTIST DOMINANCE & DIVERSITY KPIs
# ─────────────────────────────────────────────

def artist_appearance_counts(df_exploded: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """
    Count total playlist appearances per artist.
    Returns a ranked DataFrame of top N artists.
    """
    counts = (
        df_exploded["artist_clean"]
        .value_counts()
        .reset_index()
    )
    counts.columns = ["artist", "appearances"]
    counts["rank"] = range(1, len(counts) + 1)
    return counts.head(top_n)


def compute_artist_concentration_index(df_exploded: pd.DataFrame, top_n: int = 5) -> float:
    """
    Artist Concentration Index (ACI):
    Share of total appearances held by the top N artists.
    Range: 0 (perfectly diverse) → 1 (fully concentrated).
    """
    counts = df_exploded["artist_clean"].value_counts()
    total = counts.sum()
    top_share = counts.head(top_n).sum() / total if total > 0 else 0
    return round(float(top_share), 4)


def compute_diversity_score(df: pd.DataFrame, df_exploded: pd.DataFrame) -> float:
    """
    Diversity Score = Unique Artists / Total Entries.
    Measures how spread-out the chart is across different artists.
    """
    unique_artists = df_exploded["artist_clean"].nunique()
    total_entries = len(df)
    return round(unique_artists / total_entries, 4) if total_entries > 0 else 0


def unique_artists_per_day(df_exploded: pd.DataFrame) -> pd.DataFrame:
    """
    Count unique artists appearing in the Top 50 per day.
    """
    return (
        df_exploded.groupby("date")["artist_clean"]
        .nunique()
        .reset_index()
        .rename(columns={"artist_clean": "unique_artists"})
    )


# ─────────────────────────────────────────────
# 4. COLLABORATION ANALYSIS
# ─────────────────────────────────────────────

def add_collaboration_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tag each track as solo or collaboration.
    Adds: 'artist_count', 'is_collab', 'collab_type' columns.
    """
    df = df.copy()
    df["artist_list"] = df["artist"].apply(split_artists)
    df["artist_count"] = df["artist_list"].apply(len)
    df["is_collab"] = df["artist_count"] > 1
    df["collab_type"] = df["artist_count"].apply(
        lambda x: "Solo" if x == 1 else ("Duo" if x == 2 else "Multi-Artist")
    )
    return df


def collaboration_by_rank_group(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare collaboration rates across rank groups:
    Top 10, Ranks 11–30, Ranks 31–50.
    """
    df = df.copy()
    df = add_collaboration_flag(df)

    def rank_group(pos):
        if pos <= 10:
            return "Top 10"
        elif pos <= 30:
            return "Ranks 11–30"
        else:
            return "Ranks 31–50"

    df["rank_group"] = df["position"].apply(rank_group)

    summary = (
        df.groupby("rank_group")
        .agg(
            total_tracks=("song", "count"),
            collab_tracks=("is_collab", "sum"),
        )
        .reset_index()
    )
    summary["collab_rate_%"] = (summary["collab_tracks"] / summary["total_tracks"] * 100).round(2)
    return summary


def build_collaboration_network(df: pd.DataFrame) -> nx.Graph:
    """
    Build a NetworkX graph where:
    - Nodes = artists
    - Edges = collaborations (weighted by frequency)
    """
    G = nx.Graph()
    collab_df = add_collaboration_flag(df)
    collab_only = collab_df[collab_df["is_collab"]]

    for _, row in collab_only.iterrows():
        artists = row["artist_list"]
        for i in range(len(artists)):
            for j in range(i + 1, len(artists)):
                a1, a2 = artists[i].strip(), artists[j].strip()
                if G.has_edge(a1, a2):
                    G[a1][a2]["weight"] += 1
                else:
                    G.add_edge(a1, a2, weight=1)
    return G


def collaboration_ratio(df: pd.DataFrame) -> float:
    """
    Collaboration Ratio = Collaborative Tracks / Total Tracks.
    """
    df_c = add_collaboration_flag(df)
    return round(df_c["is_collab"].mean(), 4)


# ─────────────────────────────────────────────
# 5. EXPLICIT CONTENT ANALYSIS
# ─────────────────────────────────────────────

def explicit_share(df: pd.DataFrame) -> dict:
    """
    Compute explicit vs clean content share.
    """
    total = len(df)
    explicit_count = df["is_explicit"].sum()
    clean_count = total - explicit_count
    return {
        "explicit": int(explicit_count),
        "clean": int(clean_count),
        "explicit_pct": round(explicit_count / total * 100, 2) if total > 0 else 0,
        "clean_pct": round(clean_count / total * 100, 2) if total > 0 else 0,
    }


def explicit_by_rank_group(df: pd.DataFrame) -> pd.DataFrame:
    """
    Show explicit content share broken down by rank group.
    """
    df = df.copy()

    def rank_group(pos):
        if pos <= 10:
            return "Top 10"
        elif pos <= 30:
            return "Ranks 11–30"
        else:
            return "Ranks 31–50"

    df["rank_group"] = df["position"].apply(rank_group)
    result = (
        df.groupby("rank_group")
        .agg(
            total=("is_explicit", "count"),
            explicit=("is_explicit", "sum"),
        )
        .reset_index()
    )
    result["explicit_%"] = (result["explicit"] / result["total"] * 100).round(2)
    return result


def explicit_avg_popularity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare average popularity between explicit and clean tracks.
    """
    return (
        df.groupby("is_explicit")["popularity"]
        .agg(["mean", "median", "count"])
        .reset_index()
        .rename(columns={"is_explicit": "Explicit", "mean": "Avg Popularity",
                         "median": "Median Popularity", "count": "Track Count"})
    )


# ─────────────────────────────────────────────
# 6. ALBUM STRUCTURE & RELEASE STRATEGY
# ─────────────────────────────────────────────

def album_type_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Count and percentage of Single vs Album tracks.
    """
    dist = df["album_type"].value_counts().reset_index()
    dist.columns = ["album_type", "count"]
    dist["percentage"] = (dist["count"] / dist["count"].sum() * 100).round(2)
    return dist


def album_size_vs_inclusion(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyse how total_tracks (album size) relates to chart inclusion.
    Buckets: 1 track, 2–5 tracks, 6–15 tracks, 16+ tracks.
    """
    df = df.copy()

    def bucket(t):
        if pd.isna(t):
            return "Unknown"
        elif t == 1:
            return "Single (1 track)"
        elif t <= 5:
            return "Mini Album (2–5)"
        elif t <= 15:
            return "Standard Album (6–15)"
        else:
            return "Large Album (16+)"

    df["album_size_bucket"] = df["total_tracks"].apply(bucket)
    result = (
        df.groupby("album_size_bucket")
        .agg(
            count=("song", "count"),
            avg_popularity=("popularity", "mean"),
            avg_position=("position", "mean"),
        )
        .reset_index()
    )
    result["avg_popularity"] = result["avg_popularity"].round(2)
    result["avg_position"] = result["avg_position"].round(2)
    return result


def single_vs_album_ratio(df: pd.DataFrame) -> float:
    """
    Ratio of Single entries vs Album entries.
    >1 means Singles dominate.
    """
    counts = df["album_type"].value_counts()
    singles = counts.get("Single", 0)
    albums = counts.get("Album", 0)
    return round(singles / albums, 4) if albums > 0 else float("inf")


# ─────────────────────────────────────────────
# 7. TRACK DURATION ANALYSIS
# ─────────────────────────────────────────────

def add_duration_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert duration_ms to seconds/minutes.
    Bucket tracks into: Short (<2.5 min), Standard (2.5–4 min), Long (>4 min).
    """
    df = df.copy()
    df["duration_sec"] = df["duration_ms"] / 1000
    df["duration_min"] = df["duration_sec"] / 60

    def duration_bucket(d):
        if pd.isna(d):
            return "Unknown"
        elif d < 2.5:
            return "Short (<2.5 min)"
        elif d <= 4.0:
            return "Standard (2.5–4 min)"
        else:
            return "Long (>4 min)"

    df["duration_bucket"] = df["duration_min"].apply(duration_bucket)
    return df


def duration_vs_popularity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average popularity and position by duration bucket.
    """
    df = add_duration_features(df)
    return (
        df.groupby("duration_bucket")
        .agg(
            track_count=("song", "count"),
            avg_popularity=("popularity", "mean"),
            avg_position=("position", "mean"),
        )
        .reset_index()
        .round(2)
    )


# ─────────────────────────────────────────────
# 8. MARKET STRUCTURE METRICS
# ─────────────────────────────────────────────

def content_variety_index(df: pd.DataFrame, df_exploded: pd.DataFrame) -> float:
    """
    Content Variety Index (CVI):
    Weighted combination of artist diversity, album type variety,
    and explicit content balance.
    Range: 0 (no variety) → 1 (maximum variety).
    """
    # Artist diversity component
    diversity = compute_diversity_score(df, df_exploded)

    # Album type variety component (0 = all same type, 1 = perfectly split)
    album_counts = df["album_type"].value_counts(normalize=True)
    album_variety = 1 - album_counts.max() if not album_counts.empty else 0

    # Explicit balance component
    exp_share = df["is_explicit"].mean()
    explicit_balance = 1 - abs(exp_share - 0.5) * 2  # max at 50/50 split

    cvi = (diversity * 0.5) + (album_variety * 0.3) + (explicit_balance * 0.2)
    return round(float(cvi), 4)


def compute_all_kpis(df: pd.DataFrame, df_exploded: pd.DataFrame) -> dict:
    """
    Master KPI function — returns all KPIs in one dict.
    """
    df_c = add_collaboration_flag(df)
    return {
        "Artist Concentration Index": compute_artist_concentration_index(df_exploded),
        "Unique Artist Count": int(df_exploded["artist_clean"].nunique()),
        "Collaboration Ratio": collaboration_ratio(df),
        "Explicit Content Share (%)": round(df["is_explicit"].mean() * 100, 2),
        "Single vs Album Ratio": single_vs_album_ratio(df),
        "Content Variety Index": content_variety_index(df, df_exploded),
        "Avg Artists Per Collab Track": round(
            df_c[df_c["is_collab"]]["artist_count"].mean(), 2
        ) if df_c["is_collab"].any() else 0,
        "Total Unique Songs": int(df["song"].nunique()),
        "Total Snapshot Days": int(df["date"].nunique()) if "date" in df.columns else 0,
    }
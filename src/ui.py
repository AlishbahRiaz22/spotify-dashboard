"""Shared Streamlit building blocks: cached data loading, sidebar filters,
KPI row and page header. Pages stay thin: they call these + analysis + charts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src import analysis as A
from src import config as C
from src.genre_map import PARENT_GENRES, PARENT_ORDER

REQUIRED = [C.SONGS_PATH, C.SONG_GENRE_PATH, C.FEATURES_Z_PATH, C.PCA_LOADINGS_PATH,
            C.K_SELECTION_PATH, C.CENTROIDS_PATH, C.META_PATH]

MIN_SONGS = 10   # below this, statistics (deciles, quartiles, correlations) are meaningless


# ====================================================================== data
@st.cache_data(show_spinner="Loading preprocessed data…")
def load_data() -> dict:
    """Cached wrapper: files are read once per server process, not on every click."""
    return A.load_processed()


def check_data_or_stop() -> None:
    """Friendly message instead of a stack trace when preprocess.py hasn't run."""
    missing = [p.name for p in REQUIRED if not p.exists()]
    if missing:
        st.error("Preprocessed data not found: " + ", ".join(missing))
        st.markdown("Run this once from the project root, then reload:\n\n"
                    "```bash\npython src/preprocess.py\n```\n"
                    "It needs the raw Kaggle file at `data/raw/dataset.csv`.")
        st.stop()


# ====================================================================== sidebar
_KEYS = {  # widget key -> default value
    "f_parents": [], "f_subs": [], "f_clusters": [],
    "f_explicit": "All", "f_mode": "All",
    "f_popularity": (0, 100), "f_duration": (0.0, A.DURATION_SLIDER_MAX),
    "f_zero": True,
}


def _reset_filters() -> None:
    """Button callback: runs before the rerun, so widgets pick up the defaults."""
    for k, v in _KEYS.items():
        st.session_state[k] = v


def render_sidebar(data: dict) -> dict:
    """Draw the global filters and return them as a plain dict for apply_filters()."""
    # Initialise once so widgets can be driven purely by session_state keys
    # (this is what makes "Reset filters" possible).
    for k, v in _KEYS.items():
        st.session_state.setdefault(k, v)

    names = data["meta"]["cluster_names"]
    present = set(data["pairs"]["parent_genre"].unique())
    parent_opts = [p for p in PARENT_ORDER if p in present]

    sb = st.sidebar
    sb.header("Filters")
    sb.button("Reset filters", on_click=_reset_filters, width="stretch")

    sb.multiselect("Parent genre", parent_opts, key="f_parents",
                   placeholder="All parent genres")

    # Sub-genre options depend on the chosen parents. Drop stale picks BEFORE
    # the widget is drawn (Streamlit rejects values that aren't in options).
    chosen = st.session_state["f_parents"] or parent_opts
    sub_opts = sorted(s for p in chosen for s in PARENT_GENRES.get(p, []))
    st.session_state["f_subs"] = [s for s in st.session_state["f_subs"] if s in sub_opts]
    sb.multiselect("Sub-genre", sub_opts, key="f_subs", placeholder="All sub-genres",
                   help="Options follow the parent genres chosen above. A song with several "
                        "genre labels is included if ANY of them matches.")

    sb.multiselect("Sound cluster", sorted(int(c) for c in names), key="f_clusters",
                   format_func=lambda c: f"C{c} · {names[str(c)]}", placeholder="All clusters")

    sb.radio("Explicit lyrics", ["All", "Clean", "Explicit"], key="f_explicit", horizontal=True)
    sb.radio("Mode", ["All", "Major", "Minor"], key="f_mode", horizontal=True)
    sb.slider("Popularity", 0, 100, key="f_popularity")
    sb.slider("Duration (min)", 0.0, A.DURATION_SLIDER_MAX, step=0.5, key="f_duration",
              help=f"The right end ({A.DURATION_SLIDER_MAX:.0f}) means '{A.DURATION_SLIDER_MAX:.0f} min "
                   "or longer', so very long tracks are kept by default.")
    sb.checkbox("Exclude popularity = 0", key="f_zero",
                help="About 4.7k songs have popularity 0. On Spotify this mostly marks tracks "
                     "with almost no recent plays, duplicates or region-locked uploads, not "
                     "'the least liked songs'. Keeping them piles a spike at 0 that distorts "
                     "averages and correlations.")

    return {
        "parents": st.session_state["f_parents"], "subs": st.session_state["f_subs"],
        "clusters": st.session_state["f_clusters"], "explicit": st.session_state["f_explicit"],
        "mode": st.session_state["f_mode"], "popularity": st.session_state["f_popularity"],
        "duration": st.session_state["f_duration"], "exclude_zero_pop": st.session_state["f_zero"],
    }


# ====================================================================== page furniture
def ctx() -> dict:
    """The data + filtered view prepared by app.py for the current run."""
    return st.session_state["_ctx"]


def kpi_row(df: pd.DataFrame, full: dict) -> None:
    k = A.kpis(df)
    cols = st.columns(5)
    cols[0].metric("Songs", f"{k['songs']:,}", help="Unique songs after cleaning & dedup, filtered.")
    cols[1].metric("Artists", f"{k['artists']:,}", help="Distinct credited artists (incl. features).")
    delta = k["avg_popularity"] - full["avg_popularity"] if k["songs"] else None
    cols[2].metric("Avg popularity", f"{k['avg_popularity']:.1f}" if k["songs"] else "–",
                   delta=f"{delta:+.1f} vs all songs" if delta is not None else None,
                   help="Mean Spotify popularity (0–100). Delta compares with the full, unfiltered data.")
    cols[3].metric("Median duration", f"{k['median_duration']:.2f} min" if k["songs"] else "–")
    cols[4].metric("Explicit", f"{k['pct_explicit']:.1f}%" if k["songs"] else "–")


def page_header(title: str, question: str, min_songs: int = MIN_SONGS) -> dict:
    """Title + research question + KPI row. Stops the page gracefully if
    the filters leave too few songs to analyse."""
    c = ctx()
    st.title(title)
    st.subheader(question, divider="blue")
    kpi_row(c["df"], c["data"]["full_kpis"])
    n = len(c["df"])
    if n == 0 and min_songs > 0:
        st.info("No songs match the current filters. Widen them or press **Reset filters** in the sidebar.")
        st.stop()
    if n < min_songs:
        st.info(f"Only {n} song(s) match the current filters, too few for meaningful statistics "
                f"(need at least {min_songs}). Widen the filters or press **Reset filters**.")
        st.stop()
    return c


def how_to_read(text: str) -> None:
    """One-line reading guide under a chart."""
    st.caption(f"**How to read this:** {text}")


def show(fig) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def link_column(label: str = "Spotify"):
    return st.column_config.LinkColumn(label, display_text="Open ↗")


def songs_table(df: pd.DataFrame, extra_cols: list[str] | None = None) -> pd.DataFrame:
    """Readable table with a Spotify link column."""
    names = ctx()["data"]["meta"]["cluster_names"]
    out = pd.DataFrame({
        "Title": df["track_name"], "Artists": df["artists"].str.replace(";", ", "),
        "Genre": df["track_genre"], "Popularity": df["popularity"],
        "Cluster": df["cluster"].map(lambda c: f"C{c} · {names[str(c)]}"),
    })
    for col in extra_cols or []:
        out[col] = df[col] if col in df else np.nan
    out["Spotify"] = df["song_id"].map(A.spotify_url)
    return out

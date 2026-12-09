"""Streamlit entry point.

    streamlit run app.py

HOW the multipage app works: this file runs on every interaction. It loads the
cached data, draws the global sidebar filters, applies them once, and stores
the filtered view in session_state; st.navigation then runs the selected file
from pages/, which reads that shared view. So every page always sees the same
filters, and filtering logic lives in one place.
"""
import streamlit as st

from src import analysis as A
from src import ui

st.set_page_config(
    page_title="Spotify: The Science Behind Music",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

ui.check_data_or_stop()
data = ui.load_data()

pages = [
    st.Page("pages/1_overview.py", title="Overview", icon="📊", default=True),
    st.Page("pages/2_audio_features.py", title="Audio Features", icon="🎚️"),
    st.Page("pages/3_popularity.py", title="Popularity", icon="⭐"),
    st.Page("pages/4_similarity.py", title="Musical Similarity", icon="🧭"),
    st.Page("pages/5_genres.py", title="Genre Comparison", icon="🎸"),
    st.Page("pages/6_song_explorer.py", title="Song Explorer", icon="🔎"),
    st.Page("pages/7_data_quality.py", title="Data Quality & Method", icon="🧹"),
]
nav = st.navigation(pages)   # navigation menu sits at the top of the sidebar

filters = ui.render_sidebar(data)
df, pairs = A.apply_filters(data["songs"], data["pairs"], filters)
st.session_state["_ctx"] = {"data": data, "df": df, "pairs": pairs, "filters": filters}

st.sidebar.caption("Data: Spotify Tracks Dataset (Kaggle, M. Pandya). "
                   "Popularity is a snapshot from the time of scraping.")

nav.run()

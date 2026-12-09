"""Page 1 – Overview: What does the dataset contain?"""
import streamlit as st

from src import analysis as A
from src import charts as ch
from src import ui

c = ui.page_header("Overview", "What does the dataset contain?")
df, pairs = c["df"], c["pairs"]

# Popularity distribution: 1-point bins over the fixed 0–100 scale so bars
# don't shift when filters change.
ui.show(ch.histogram(df["popularity"], "Popularity (0–100)", "Distribution of song popularity",
                     xbins=dict(start=-0.5, end=100.5, size=1)))
ui.how_to_read("Each bar counts songs with that popularity score. Most songs sit in the low-to-middle "
               "range; only a few reach above 80.")

by_parent = A.songs_by_parent(df, pairs)
left, right = st.columns(2)
with left:
    ui.show(ch.hbar(by_parent, "parent_genre", "songs", "Songs (count)", "Songs per parent genre"))
    ui.how_to_read("Longer bar = more songs. A song with labels in two parent genres counts in both, "
                   "so bars can add up to more than the song total.")
with right:
    ui.show(ch.hbar(by_parent, "parent_genre", "avg_popularity", "Mean popularity (0–100)",
                    "Average popularity per parent genre", fmt=".1f", hover_extra="songs"))
    ui.how_to_read("Bars are sorted by mean popularity. Compare lengths, and treat genres "
                   "with few songs (see hover) with caution.")

st.subheader("Top 10 most popular songs")
top = df.nlargest(10, "popularity")
st.dataframe(ui.songs_table(top), hide_index=True, width="stretch",
             column_config={"Spotify": ui.link_column(),
                            "Popularity": st.column_config.ProgressColumn(
                                "Popularity", min_value=0, max_value=100, format="%d")})
ui.how_to_read("The ten highest-popularity songs under the current filters; 'Open ↗' plays the "
               "track on Spotify.")

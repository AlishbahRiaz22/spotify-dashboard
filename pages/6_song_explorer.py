"""Page 6 – Song Explorer: Which songs sound most similar to a given song?"""
import streamlit as st

from src import analysis as A
from src import charts as ch
from src import config as C
from src import ui

c = ui.page_header("Song Explorer", "Which songs sound most similar to a given song?", min_songs=2)
df, data = c["df"], c["data"]
songs, Z, names = data["songs"], data["Z"], data["meta"]["cluster_names"]

query = st.text_input("Search by song title or artist", value="", key="se_query",
                      placeholder="e.g. Bohemian Rhapsody, Taylor Swift, Daft Punk")
hits = A.search_songs(df, query) if query.strip() else df.nlargest(50, "popularity")
if hits.empty:
    st.info(f"No song matches “{query}” under the current filters. Try another spelling or reset the filters.")
    st.stop()
if not query.strip():
    st.caption("No search yet: showing the 50 most popular songs under the current filters.")

row = st.selectbox(
    f"Choose a song ({len(hits)} match{'es' if len(hits) != 1 else ''}, most popular first)",
    hits.index, key="se_song",
    format_func=lambda i: f"{songs.at[i, 'track_name']} — {songs.at[i, 'artists'].replace(';', ', ')} "
                          f"(popularity {songs.at[i, 'popularity']})")
song = songs.loc[row]

st.markdown(f"**{song['track_name']}** by {song['artists'].replace(';', ', ')} · "
            f"{song['track_genre']} ({song['parent_genre']}) · "
            f"cluster {ch.cluster_name(int(song['cluster']), names)} · "
            f"[Open on Spotify ↗]({A.spotify_url(song['song_id'])})")

# ---- the song's features vs the (filtered) dataset average, both scaled 0-1
feats = C.MODEL_FEATURES
bounds = data["bounds"][feats]
avg_raw = df[feats].mean()
ui.show(ch.song_vs_average(A.minmax_scale(song[feats].astype(float), bounds),
                           A.minmax_scale(avg_raw, bounds), feats, "Selected song",
                           "Selected song vs dataset average", raw_song=song[feats], raw_avg=avg_raw))
ui.how_to_read("Blue bars = this song, grey = the average of the filtered songs. All features are scaled "
               "0–1 so they share one axis; hover shows the raw value (dB, BPM, …).")

# ---- nearest neighbours among the filtered songs
st.subheader("10 most similar songs")
nn = A.nearest_neighbours(Z, int(row), df.index.to_numpy(), k=10)
if nn.empty:
    st.info("No other songs to compare with under the current filters.")
else:
    neigh = songs.loc[nn["row"]]
    table = ui.songs_table(neigh)
    table.insert(0, "Distance", nn["distance"].round(2).values)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Spotify": ui.link_column(),
                                "Distance": st.column_config.NumberColumn(
                                    "Distance", help="Euclidean distance on z-scored features "
                                                     "(0 = identical sound profile).", format="%.2f")})
    ui.how_to_read("Songs whose 8 audio features (danceability, energy, loudness, speechiness, "
                   "acousticness, instrumentalness, valence, tempo) are closest after standardisation. "
                   "Smaller distance = more similar sound; genre and popularity are not used.")

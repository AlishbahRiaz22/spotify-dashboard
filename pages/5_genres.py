"""Page 5 – Genre Comparison: How do genres differ musically?"""
import streamlit as st

from src import analysis as A
from src import charts as ch
from src import config as C
from src import ui

c = ui.page_header("Genre Comparison", "How do genres differ musically?")
df, pairs, data = c["df"], c["pairs"], c["data"]
feats = C.MODEL_FEATURES

level_name = st.radio("Compare at", ["Parent genre", "Sub-genre"], horizontal=True, key="gc_level")
level = "parent_genre" if level_name == "Parent genre" else "track_genre"

# Options = genres that still have songs under the current filters, largest first.
counts = (A.parent_pairs(pairs)["parent_genre"] if level == "parent_genre"
          else pairs["track_genre"]).value_counts()
options = list(counts.index)
# Keep only still-valid picks; default to the 4 largest groups.
key = f"gc_pick_{level}"
prev = st.session_state.get(key)
valid = [g for g in (prev or []) if g in options]
# First visit, or a sidebar filter removed every pick -> fall back to defaults.
# (If the user cleared the picks themselves, prev is [] and we respect that.)
st.session_state[key] = valid if (prev == [] or valid) else options[:4]
picked = st.multiselect(f"{level_name}s to compare (up to 4)", options, key=key, max_selections=4,
                        format_func=lambda g: f"{g} ({counts[g]:,} songs)")
if not picked:
    st.info("Pick at least one genre to compare.")
    st.stop()

prof = A.genre_profiles(df, pairs, level, picked, feats)
scaled = A.minmax_scale(prof[feats], data["bounds"][feats])

left, right = st.columns([3, 2])
with left:
    ui.show(ch.radar(scaled, feats, "Average sound profile"))
    ui.how_to_read("Each axis is a feature scaled 0–1 (loudness and tempo min-max scaled over all "
                   "songs). Shapes that differ on an axis = genres that differ on that feature.")
with right:
    st.markdown("##### Comparison table (raw means)")
    # Rows = metrics, columns = genres: fits the narrow column and reads like
    # a side-by-side spec sheet. Values are pre-formatted with their units.
    fmt = {"songs": "{:,.0f}", "avg_popularity": "{:.1f}", "loudness": "{:.1f} dB",
           "tempo": "{:.0f} BPM"}
    table = prof.T.apply(lambda row: row.map(lambda v: fmt.get(row.name, "{:.2f}").format(v)), axis=1)
    table.index = ["Songs", "Avg popularity"] + [ch.short(f) for f in feats]
    st.dataframe(table, width="stretch")
    ui.how_to_read("Unscaled means per genre: 0–1 features plus loudness in dB and tempo in BPM.")

st.divider()
top = A.top_subgenres_by_popularity(df, pairs, n=20)
if top.empty:
    st.info("No sub-genre has at least 30 songs under the current filters.")
else:
    top = top.assign(label=top["track_genre"] + " (" + top["parent_genre"] + ")")
    ui.show(ch.hbar(top, "label", "avg_popularity", "Mean popularity (0–100)",
                    "Top 20 sub-genres by average popularity", fmt=".1f", hover_extra="songs"))
    ui.how_to_read("Sub-genres with ≥ 30 songs ranked by mean popularity; the parent genre is in "
                   "brackets. Popularity reflects Spotify's sampling per genre as much as taste.")

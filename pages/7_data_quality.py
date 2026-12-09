"""Page 7 – Data Quality & Method: How was the data cleaned and modelled?"""
import pandas as pd
import streamlit as st

from src import analysis as A
from src import charts as ch
from src import config as C
from src import ui

# min_songs=0: this page documents the full pipeline, so it never stops on filters.
c = ui.page_header("Data Quality & Method", "How was the raw data cleaned, deduplicated and modelled?",
                   min_songs=0)
meta = c["data"]["meta"]
rep = meta["cleaning_report"]

funnel = A.cleaning_funnel(rep)
fig = ch.hbar(funnel.assign(order=range(len(funnel), 0, -1)), "step", "rows", "Rows",
              "Cleaning funnel: raw rows → unique songs")
fig.update_yaxes(categoryorder="array", categoryarray=list(funnel["step"])[::-1])
ui.show(fig)
ui.how_to_read("Each bar is the number of rows left after that step (top to bottom). The biggest drop "
               "is deduplication, not bad data. The sidebar filters don't change this chart.")

left, right = st.columns(2)
with left:
    st.markdown("##### Missing values (raw data)")
    miss = pd.DataFrame({"Column": list(rep["missing_per_column"]),
                         "Missing": list(rep["missing_per_column"].values())})
    miss["% of rows"] = (100 * miss["Missing"] / rep["raw_rows"]).round(4)
    st.dataframe(miss.sort_values("Missing", ascending=False), hide_index=True, width="stretch",
                 height=300)
    ui.how_to_read("Only one row has missing text fields; all audio features are complete.")
with right:
    st.markdown("##### Rows removed or merged")
    st.dataframe(pd.DataFrame([
        ("Missing title / artist / album", rep["dropped_missing_text"]),
        ("Tempo = 0 (no beat detected)", rep["invalid_tempo_rows"]),
        ("Time signature = 0", rep["invalid_time_signature_rows"]),
        ("Shorter than 30 s", rep["too_short_rows"]),
        ("Invalid audio rows (any of the 3 above)", rep["dropped_invalid_audio"]),
        ("Same track_id under several genres", rep["merged_by_track_id"]),
        ("Same title + artists, different id", rep["merged_by_title_artist"]),
    ], columns=["Reason", "Rows"]), hide_index=True, width="stretch")
    ui.how_to_read("Invalid-audio rules overlap (a track can fail several), so their sum exceeds the total.")

st.divider()
ev = meta["explained_variance"]
st.markdown(f"""
#### Method notes

**Deduplication.** The dataset samples ~1,000 tracks *per genre*, so a popular track appears under
several genres with the same `track_id` ({rep['merged_by_track_id']:,} rows). Separately, the same
recording is often released twice (single + album) with different ids; songs with the same lower-cased,
whitespace-normalised title and the same set of artists are merged ({rep['merged_by_title_artist']:,}
more). The most popular version is kept. All genre labels are kept in a separate song–genre table, so
genre filters still find multi-genre songs. Result: **{rep['unique_songs']:,} unique songs**.

**Feature choice.** Modelling uses {', '.join(C.MODEL_FEATURES)}. *Key*, *mode* and *time signature* are
categorical codes (key 11 is not "more" than key 1), so they are filters instead. *Liveness* measures
whether a recording has an audience, which is a property of the recording, not of the song's sound.

**Scaling.** Features are standardised (z-scores) before PCA, K-Means and similarity search. Without this,
tempo (≈60–200 BPM) and loudness (≈−60–0 dB) would dominate every distance only because of their units.

**PCA.** All {len(ev)} components were kept for diagnostics; PC1 + PC2 explain {sum(ev[:2]):.0%} of variance,
the first three {sum(ev[:3]):.0%}. The scatter plot therefore shows a useful but incomplete map.

**Choosing k.** K-Means was run for k = 2…10 (random_state = 42). The silhouette score was computed on a
fixed 20,000-song sample (it is O(n²)), and k = **{meta['chosen_k']}** had the best silhouette within
4–7 (score {meta['silhouette']:.3f}). k = 2 scores higher overall, but a two-way split is
too coarse to describe musical styles. Clusters are numbered by size and named after their two most extreme centroid
z-scores. A silhouette around 0.2 means the clusters overlap: music varies continuously, and the
clusters are a convenient summary, not natural categories.

#### Limitations
- **Genre labels are a sampling artifact.** Each genre has ~1,000 tracks because of how the data was
  collected, not because genres are equally large. Genre counts and genre-level popularity should not be
  read as market shares.
- **Popularity is a snapshot.** Spotify popularity depends on *recent* plays at scraping time and on
  Spotify's own algorithm; older hits can score low.
- **No release year**, so trends over time cannot be studied and popularity is confounded with age.
- Audio features are Spotify's own model outputs, not measurements; their definitions are not public in detail.
- Correlation ≠ causation: a feature that goes with popularity does not make a song popular.
""")

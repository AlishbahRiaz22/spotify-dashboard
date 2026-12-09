"""Page 4 – Musical Similarity: Can songs be reduced to a few dimensions and grouped by sound?"""
import streamlit as st

from src import analysis as A
from src import charts as ch
from src import config as C
from src import ui

c = ui.page_header("Musical Similarity (PCA + K-Means)",
                   "Can songs be reduced to a few dimensions and grouped by sound?")
df, pairs, data = c["df"], c["pairs"], c["data"]
meta = data["meta"]
names = meta["cluster_names"]
ev = meta["explained_variance"]
k = meta["chosen_k"]

st.markdown(f"PCA compresses the {len(C.MODEL_FEATURES)} standardised audio features into components; "
            f"K-Means groups songs into **k = {k}** sound clusters (silhouette = {meta['silhouette']:.3f}). "
            "Both were fitted once on all songs in `src/preprocess.py`; the filters only choose which "
            "songs are shown.")

# ---- PCA scatter
c1, c2 = st.columns([2, 1])
n_max = len(df)
if n_max > 500:
    # A slider needs min < max, so it only appears when there is something to sample.
    size = c1.slider("Songs to plot (random sample)", min_value=500, max_value=min(20_000, n_max),
                     value=min(5_000, n_max), step=100, key="sim_n",
                     help="WebGL handles 20k points, but fewer points overlap less and are easier to read.")
else:
    size = n_max
    c1.caption(f"Plotting all {n_max} filtered songs.")
focus_map = {"All clusters": None} | {ch.cluster_name(int(x), names): int(x)
                                      for x in sorted(df["cluster"].unique())}
focus = focus_map[c2.selectbox("Focus one cluster", list(focus_map), key="sim_focus")]
# Fixed seed: the same filters always draw the same points (no flicker on rerun).
sample = df.sample(n=min(size, n_max), random_state=C.RANDOM_STATE)
ui.show(ch.pca_scatter(sample, names, focus, ev, f"Songs on the first two principal components "
                                                 f"({sum(ev[:2]):.0%} of variance)"))
ui.how_to_read("Each dot is a song; nearby dots sound alike. Colours are the K-Means clusters. "
               "Overlapping colours show the clusters blend into each other rather than form islands.")

# ---- PCA diagnostics
left, right = st.columns(2)
with left:
    ui.show(ch.scree(ev, "Variance explained by each component"))
    ui.how_to_read("Bars = share of total variation captured by each component; the line adds "
                   "them up. A steep drop after the first bars means a few dimensions carry most information.")
with right:
    ui.show(ch.diverging_heatmap(data["loadings"], "PCA loadings (feature weights)",
                                 value_name="loading", x_labels=list(data["loadings"].columns)))
    ui.how_to_read("Each column shows how strongly each feature pushes a component up (blue) or down "
                   "(red). E.g. PC1 is high for loud, energetic, non-acoustic songs.")

# ---- clusters
st.divider()
cent = data["centroids"][C.MODEL_FEATURES]
ui.show(ch.diverging_heatmap(cent, "Cluster profiles: centroid z-scores", value_name="z",
                             zrange=2.0, y_labels=[ch.cluster_name(i, names) for i in cent.index],
                             height=60 * len(cent) + 140))
ui.how_to_read("Each row is a cluster's average song in standard deviations from the overall mean: "
               "blue = above average, red = below. Colour is capped at ±2; the number shows the exact value.")

summary = A.cluster_summary(df)
left, right = st.columns(2)
with left:
    ui.show(ch.cluster_bar(summary, "songs", "Songs (count)", names, ",.0f", "Cluster size"))
    ui.how_to_read("Number of filtered songs in each cluster (C1 = largest overall). Bar colours "
                   "match the scatter plot.")
with right:
    ui.show(ch.cluster_bar(summary, "avg_popularity", "Mean popularity (0–100)", names, ".1f",
                           "Average popularity per cluster"))
    ui.how_to_read("Mean popularity of each cluster's songs: shows whether some sound profiles "
                   "are more popular than others.")

share = A.cluster_genre_share(df, pairs)
share.index = [f"C{i}" for i in share.index]
ui.show(ch.sequential_heatmap(share, "Genre mix of each cluster (row %)", value_name="% of row",
                              x_title="Parent genre", y_title="Cluster"))
ui.how_to_read("Read across a row: the percentages show which genres make up that cluster (each row "
               "sums to 100%). A dark cell = the cluster is dominated by that genre.")

# ---- k selection
st.divider()
left, right = st.columns(2)
with left:
    ui.show(ch.k_selection(data["k_table"], "inertia", k, "Inertia (within-cluster SS)",
                           "Elbow method"))
    ui.how_to_read("Inertia always falls as k grows; look for the bend ('elbow') where extra "
                   "clusters stop helping much.")
with right:
    ui.show(ch.k_selection(data["k_table"], "silhouette", k, "Silhouette score", "Silhouette by k"))
    ui.how_to_read("Higher = better-separated clusters (range −1…1). k was picked as the best "
                   "silhouette between 4 and 7; values near 0.2 mean the groups overlap.")

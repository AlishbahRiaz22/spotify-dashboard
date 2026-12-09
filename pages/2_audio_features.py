"""Page 2 – Audio Features: What do songs sound like and how do features relate?"""
import streamlit as st

from src import analysis as A
from src import charts as ch
from src import config as C
from src import ui

c = ui.page_header("Audio Features", "What do songs sound like and how do features relate?")
df, pairs = c["df"], c["pairs"]

feature = st.selectbox("Feature", C.DISPLAY_FEATURES, format_func=ch.label, key="af_feature")

left, right = st.columns(2)
with left:
    ui.show(ch.histogram(df[feature], ch.label(feature), f"Distribution of {ch.short(feature).lower()}"))
    ui.how_to_read("Bar height = number of songs in each value range. Peaks show the most common "
                   "values; a long tail on one side means the feature is skewed.")
with right:
    stats = A.box_stats(df, pairs, feature)
    ui.show(ch.box_from_stats(stats, feature, f"{ch.short(feature)} by parent genre"))
    ui.how_to_read("Box = middle 50% of songs, line = median, dashed line = mean, whiskers = "
                   "typical range (1.5 × IQR). Genres are sorted by median.")

st.divider()
method = st.radio("Correlation method", ["Pearson", "Spearman"], horizontal=True, key="af_method",
                  help="Pearson measures straight-line relationships; Spearman uses ranks and "
                       "captures any consistently rising/falling relationship, robust to outliers.")
corr_feats = C.DISPLAY_FEATURES + ["popularity"]
ui.show(ch.diverging_heatmap(A.correlation_matrix(df, corr_feats, method),
                             f"{method} correlation between features",
                             value_name="ρ" if method == "Spearman" else "r"))
ui.how_to_read("Blue = features rise together, red = one rises as the other falls, grey ≈ no "
               "relationship. The colour scale is fixed to −1…+1 so cells are comparable across filters.")

st.divider()
st.markdown("#### How two features relate")
cx, cy = st.columns(2)
x = cx.selectbox("X axis", C.DISPLAY_FEATURES, index=C.DISPLAY_FEATURES.index("energy"),
                 format_func=ch.label, key="af_x")
y = cy.selectbox("Y axis", C.DISPLAY_FEATURES, index=C.DISPLAY_FEATURES.index("loudness"),
                 format_func=ch.label, key="af_y")
if x == y:
    st.info("Pick two different features to compare.")
else:
    ui.show(ch.density_heatmap(df, x, y, f"{ch.short(y)} vs {ch.short(x)} (song density)"))
    ui.how_to_read("Each cell counts songs with that combination of values; darker blue = more "
                   "songs. Used instead of a scatter plot because ~80k dots would hide each other.")

"""Page 3 – Popularity: Which musical characteristics relate to popularity?"""
import streamlit as st

from src import analysis as A
from src import charts as ch
from src import config as C
from src import ui

c = ui.page_header("Popularity", "Which musical characteristics relate to popularity?")
df, pairs, data = c["df"], c["pairs"], c["data"]
feats = C.DISPLAY_FEATURES

# ---- headline callout: strongest single correlation under current filters
rho = A.popularity_correlations(df, feats)
best = A.strongest_correlation(rho)
if best is None:
    st.info("Popularity does not vary within the current filter, so correlations can't be computed. "
            "Widen the popularity range.")
    st.stop()
f, r = best
direction = "more popular" if r > 0 else "less popular"
st.info(f"**Strongest relationship:** {ch.short(f).lower()} (Spearman ρ = {r:+.3f}, "
        f"{A.strength_word(r)}). Songs with higher {ch.short(f).lower()} tend to be slightly "
        f"{direction}. Every feature on its own explains only a little of popularity.")

left, right = st.columns(2)
with left:
    ui.show(ch.signed_bar(rho, "Spearman ρ with popularity", "Correlation of each feature with popularity"))
    ui.how_to_read("Bars to the right (blue) = higher values go with higher popularity; left (red) = "
                   "lower popularity. |ρ| < 0.1 is negligible.")
with right:
    qc = A.quartile_comparison(df, feats, data["bounds"])
    ui.show(ch.grouped_bar(qc, "feature", "group", "scaled_mean", "Mean (min–max scaled, 0–1)",
                           "Top-25% vs bottom-25% songs by popularity",
                           order=["Top 25%", "Bottom 25%"], raw_col="mean"))
    q25, q75 = qc["cutoff"].min(), qc["cutoff"].max()
    ui.how_to_read(f"Compare the two bars per feature: a gap means popular songs (popularity ≥ {q75:.0f}) "
                   f"differ from unpopular ones (≤ {q25:.0f}). Values are scaled 0–1; hover shows raw means.")

st.divider()
dfeat = st.selectbox("Feature for decile profile", feats, format_func=ch.label, key="pop_decile",
                     index=feats.index(f) if f in feats else 0)
dec = A.decile_profile(df, dfeat)
if dec.empty:
    st.info(f"{ch.short(dfeat)} has only one value under the current filters; nothing to split into deciles.")
else:
    ui.show(ch.decile_line(dec, dfeat, f"Mean popularity across {ch.short(dfeat).lower()} deciles"))
    ui.how_to_read("Songs are split into 10 equal-sized groups from lowest to highest feature value (songs with "
                   "identical values stay together, which can merge groups). A rising line = more popular at "
                   "higher values; whiskers are 95% confidence intervals, and overlapping whiskers mean the "
                   "difference may be noise.")

st.divider()
wg = A.within_genre_correlations(df, pairs, feats)
if wg.empty:
    st.info("No parent genre has at least 30 songs under the current filters, so within-genre "
            "correlations are not shown.")
else:
    ui.show(ch.diverging_heatmap(wg, "Feature–popularity correlation within each parent genre",
                                 value_name="ρ", y_labels=list(wg.index)))
    ui.how_to_read("Each cell is the Spearman ρ between a feature and popularity inside one genre "
                   "(genres with ≥ 30 songs). If a colour holds across rows, the pattern is not "
                   "just a genre effect; if it flips, the relationship depends on the genre.")

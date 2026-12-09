"""Pure analysis functions (no Streamlit, no Plotly).

Every function takes DataFrames/arrays and returns DataFrames/Series, so the
same logic is reused by the dashboard pages, the report notebook and the tests.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from src import config as C


# ====================================================================== loading
def load_processed() -> dict:
    """Read every artefact written by src/preprocess.py (used by the app and the notebook).

    The app never refits a model: PCA / K-Means results come from
    preprocess.py so every user sees identical, reproducible clusters.
    """
    songs = pd.read_parquet(C.SONGS_PATH)             # RangeIndex = row position
    pairs = pd.read_parquet(C.SONG_GENRE_PATH)
    z = pd.read_parquet(C.FEATURES_Z_PATH)
    # Attach each pair to its song's row position so joins are integer lookups.
    pos = pd.Series(songs.index, index=songs["song_id"])
    pairs["row"] = pairs["song_id"].map(pos).astype(int)
    # Align z-scores to songs' row order (saved in the same order, but
    # reindexing by id keeps this safe if that ever changes).
    Z = z.set_index("song_id").loc[songs["song_id"], C.MODEL_FEATURES].to_numpy()
    return {
        "songs": songs,
        "pairs": pairs,
        "Z": Z,
        "meta": json.loads(C.META_PATH.read_text(encoding="utf-8")),
        "loadings": pd.read_csv(C.PCA_LOADINGS_PATH, index_col=0),
        "k_table": pd.read_csv(C.K_SELECTION_PATH),
        "centroids": pd.read_csv(C.CENTROIDS_PATH, index_col=0),
        # Fixed min/max from the full data for 0-1 scaling (radar, profiles).
        "bounds": minmax_bounds(songs, C.DISPLAY_FEATURES),
        "full_kpis": kpis(songs),
    }

# ====================================================================== filters
DEFAULT_FILTERS = {
    "parents": [],            # empty list = no restriction
    "subs": [],
    "clusters": [],
    "explicit": "All",        # All / Clean / Explicit
    "mode": "All",            # All / Major / Minor
    "popularity": (0, 100),
    "duration": (0.0, 10.0),  # minutes; upper 10 means "10 or more"
    "exclude_zero_pop": True,
}
DURATION_SLIDER_MAX = 10.0


def apply_filters(songs: pd.DataFrame, pairs: pd.DataFrame, f: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (filtered songs, filtered song-genre pairs).

    HOW genre filtering works: a song passes if ANY of its genre labels
    (from song_genre) matches the selection, so a song tagged both "pop" and
    "dance" is found under either. Sub-genres, when chosen, are more specific
    than parents and take precedence.
    The returned pairs keep only labels inside the genre selection, so
    per-genre charts don't show unrelated genres of multi-genre songs.
    """
    mask = pd.Series(True, index=songs.index)

    # Genre restriction via the pairs table (row = position in songs).
    gp = pairs
    if f["subs"]:
        gp = gp[gp["track_genre"].isin(f["subs"])]
    elif f["parents"]:
        gp = gp[gp["parent_genre"].isin(f["parents"])]
    if f["subs"] or f["parents"]:
        mask &= songs.index.isin(gp["row"].unique())

    if f["clusters"]:
        mask &= songs["cluster"].isin(f["clusters"])
    if f["explicit"] == "Clean":
        mask &= ~songs["explicit"]
    elif f["explicit"] == "Explicit":
        mask &= songs["explicit"]
    if f["mode"] == "Major":
        mask &= songs["mode"] == 1
    elif f["mode"] == "Minor":
        mask &= songs["mode"] == 0

    lo, hi = f["popularity"]
    mask &= songs["popularity"].between(lo, hi)
    if f["exclude_zero_pop"]:
        mask &= songs["popularity"] > 0

    dlo, dhi = f["duration"]
    mask &= songs["duration_min"] >= dlo
    if dhi < DURATION_SLIDER_MAX:          # top of the slider = no upper limit
        mask &= songs["duration_min"] <= dhi

    out = songs[mask]
    out_pairs = gp[gp["row"].isin(out.index)]
    return out, out_pairs


def parent_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Unique (row, parent_genre): a song with 'house' + 'edm' counts once for Electronic."""
    return pairs[["row", "parent_genre"]].drop_duplicates()


# ====================================================================== KPIs
def kpis(df: pd.DataFrame) -> dict:
    """Headline numbers for the KPI row."""
    # Count every credited artist, not just the first one.
    artists = df["artists"].str.split(";").explode().str.strip()
    return {
        "songs": len(df),
        "artists": artists.nunique(),
        "avg_popularity": df["popularity"].mean() if len(df) else np.nan,
        "median_duration": df["duration_min"].median() if len(df) else np.nan,
        "pct_explicit": 100 * df["explicit"].mean() if len(df) else np.nan,
    }


# ====================================================================== genre aggregates
def songs_by_parent(df: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Song count and mean popularity per parent genre (multi-genre songs count in each)."""
    pp = parent_pairs(pairs).merge(df[["popularity"]], left_on="row", right_index=True)
    return (pp.groupby("parent_genre")["popularity"]
              .agg(songs="size", avg_popularity="mean")
              .reset_index())


def box_stats(df: pd.DataFrame, pairs: pd.DataFrame, feature: str, by: str = "parent_genre") -> pd.DataFrame:
    """Precomputed box-plot statistics per genre.

    WHY: sending ~100k raw values to the browser for a box plot is slow;
    five numbers per box are all the chart needs. Whiskers follow Tukey's
    1.5 x IQR rule, clipped to the observed min/max.
    """
    cols = ["row", by] if by == "track_genre" else ["row", "parent_genre"]
    g = pairs[cols].drop_duplicates().merge(df[[feature]], left_on="row", right_index=True)
    rows = []
    for name, s in g.groupby(by)[feature]:
        q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        rows.append({
            "group": name, "n": len(s), "q1": q1, "median": med, "q3": q3, "mean": s.mean(),
            "lowerfence": max(s.min(), q1 - 1.5 * iqr),
            "upperfence": min(s.max(), q3 + 1.5 * iqr),
        })
    return pd.DataFrame(rows).sort_values("median", ascending=False)


# ====================================================================== correlations
def correlation_matrix(df: pd.DataFrame, features: list[str], method: str = "pearson") -> pd.DataFrame:
    """Feature x feature correlation matrix (Pearson = linear, Spearman = monotonic/rank)."""
    return df[features].corr(method=method.lower())


def popularity_correlations(df: pd.DataFrame, features: list[str]) -> pd.Series:
    """Spearman rho of each feature with popularity, sorted.

    WHY Spearman: popularity is skewed and bounded and relationships are
    rarely linear; rank correlation is robust to both.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # constant input -> NaN, handled by callers
        return df[features].corrwith(df["popularity"], method="spearman").sort_values()


def strongest_correlation(rho: pd.Series) -> tuple[str, float] | None:
    """(feature, rho) with the largest |rho|, or None if all are NaN."""
    rho = rho.dropna()
    if rho.empty:
        return None
    f = rho.abs().idxmax()
    return f, float(rho[f])


def strength_word(r: float) -> str:
    """Common rule-of-thumb wording for |r|."""
    a = abs(r)
    return ("negligible" if a < 0.1 else "weak" if a < 0.3
            else "moderate" if a < 0.5 else "strong")


def minmax_bounds(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Min and max of each feature in the reference data (used to scale onto 0-1)."""
    return df[features].agg(["min", "max"])


def minmax_scale(values: pd.DataFrame | pd.Series, bounds: pd.DataFrame) -> pd.DataFrame | pd.Series:
    """Scale features to 0-1 with FIXED bounds from the full dataset.

    WHY fixed bounds: scaling each filtered subset by its own min/max would
    make the same song look different under different filters.
    """
    lo, hi = bounds.loc["min"], bounds.loc["max"]
    return (values - lo) / (hi - lo).replace(0, np.nan)


def quartile_comparison(df: pd.DataFrame, features: list[str], bounds: pd.DataFrame) -> pd.DataFrame:
    """Mean features of the top-25% vs bottom-25% most popular songs.

    Returns long format with both raw and 0-1-scaled means (scaled means let
    tempo and loudness share an axis with the 0-1 features).
    """
    q25, q75 = df["popularity"].quantile([0.25, 0.75])
    groups = {"Bottom 25%": df[df["popularity"] <= q25],
              "Top 25%": df[df["popularity"] >= q75]}
    rows = []
    for g, sub in groups.items():
        raw = sub[features].mean()
        scaled = minmax_scale(raw, bounds[features])
        for f in features:
            rows.append({"group": g, "feature": f, "mean": raw[f], "scaled_mean": scaled[f],
                         "n": len(sub), "cutoff": q25 if g.startswith("Bottom") else q75})
    return pd.DataFrame(rows)


def decile_profile(df: pd.DataFrame, feature: str) -> pd.DataFrame:
    """Mean popularity (with 95% CI) for each decile bin of a feature.

    HOW: pd.qcut splits songs into 10 equal-count bins by feature value.
    Tied values must stay in the SAME bin: songs.parquet is sorted by
    popularity, so breaking ties by row order (rank 'first') would put the
    most popular zero-instrumentalness songs in bin 1 and fake a trend.
    With heavy ties (e.g. ~30% of songs have instrumentalness = 0) bins are
    merged (duplicates='drop'), so a feature may get fewer than 10 bins.
    CI = mean +/- 1.96 * SD / sqrt(n) (normal approximation, fine for n >> 30).
    """
    if len(df) < 10 or df[feature].nunique() < 2:
        return pd.DataFrame()
    bins = pd.qcut(df[feature], 10, duplicates="drop")
    g = df.groupby(bins, observed=True).agg(
        mean_pop=("popularity", "mean"), sd=("popularity", "std"), n=("popularity", "size"),
        lo=(feature, "min"), hi=(feature, "max"))
    g["ci"] = 1.96 * g["sd"].fillna(0) / np.sqrt(g["n"])
    g["share"] = g["n"] / g["n"].sum()
    g["decile"] = np.arange(1, len(g) + 1)
    return g.reset_index(drop=True)


def within_genre_correlations(df: pd.DataFrame, pairs: pd.DataFrame, features: list[str],
                              min_n: int = 30) -> pd.DataFrame:
    """Parent genre x feature matrix of Spearman rho(feature, popularity) inside each genre.

    WHY: pooled correlations can be driven by genre differences (e.g. a
    popular genre that is also danceable). Within-genre rho shows whether the
    relationship holds *inside* genres. Genres with < min_n songs are skipped.
    """
    pp = parent_pairs(pairs).merge(df[features + ["popularity"]], left_on="row", right_index=True)
    out = {}
    for name, sub in pp.groupby("parent_genre"):
        if len(sub) >= min_n:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out[name] = sub[features].corrwith(sub["popularity"], method="spearman")
    return pd.DataFrame(out).T


# ====================================================================== clusters
def cluster_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Size and mean popularity per cluster in the filtered data."""
    return (df.groupby("cluster")["popularity"]
              .agg(songs="size", avg_popularity="mean").reset_index())


def cluster_genre_share(df: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Cluster x parent genre table of row percentages (each row sums to 100).

    Reads as "of the songs in cluster C2, X% carry the Rock label". Multi-genre
    songs count once per parent genre, so it is a share of genre labels.
    """
    pp = parent_pairs(pairs).merge(df[["cluster"]], left_on="row", right_index=True)
    ct = pd.crosstab(pp["cluster"], pp["parent_genre"])
    return ct.div(ct.sum(axis=1), axis=0) * 100


# ====================================================================== genre profiles
def genre_profiles(df: pd.DataFrame, pairs: pd.DataFrame, level: str, genres: list[str],
                   features: list[str]) -> pd.DataFrame:
    """Mean features, song count and mean popularity for each selected genre.

    level is 'parent_genre' or 'track_genre'.
    """
    if level == "parent_genre":
        gp = parent_pairs(pairs)
    else:
        gp = pairs[["row", "track_genre"]]
    gp = gp[gp[level].isin(genres)].merge(df[features + ["popularity"]],
                                          left_on="row", right_index=True)
    prof = gp.groupby(level).agg(
        songs=("row", "size"), avg_popularity=("popularity", "mean"),
        **{f: (f, "mean") for f in features})
    # Keep the user's selection order so colours stay attached to picks.
    return prof.reindex([g for g in genres if g in prof.index])


def top_subgenres_by_popularity(df: pd.DataFrame, pairs: pd.DataFrame, n: int = 20,
                                min_songs: int = 30) -> pd.DataFrame:
    """Sub-genres with the highest mean popularity (ignoring tiny groups)."""
    g = (pairs[["row", "track_genre", "parent_genre"]]
         .merge(df[["popularity"]], left_on="row", right_index=True)
         .groupby(["track_genre", "parent_genre"])["popularity"]
         .agg(songs="size", avg_popularity="mean").reset_index())
    return g[g["songs"] >= min_songs].nlargest(n, "avg_popularity")


# ====================================================================== similarity
def search_songs(df: pd.DataFrame, query: str, limit: int = 50) -> pd.DataFrame:
    """Case-insensitive substring search in title or artists, most popular first."""
    q = query.strip().lower()
    if not q:
        return df.iloc[0:0]
    hit = (df["track_name"].str.lower().str.contains(q, regex=False)
           | df["artists"].str.lower().str.contains(q, regex=False))
    return df[hit].nlargest(limit, "popularity")


def nearest_neighbours(Z: np.ndarray, row: int, candidates: np.ndarray, k: int = 10) -> pd.DataFrame:
    """k nearest songs to `row` by Euclidean distance on z-scored model features.

    HOW: Z holds every song's standardised features (same row order as
    songs.parquet); we compute distances from the query to all candidate rows
    in one vectorised step and take the k smallest (excluding the song itself).
    WHY z-scores: each feature contributes on the same scale, so tempo in BPM
    does not swamp danceability in 0-1.
    """
    cand = candidates[candidates != row]
    d = np.linalg.norm(Z[cand] - Z[row], axis=1)
    k = min(k, len(cand))
    if k == 0:
        return pd.DataFrame(columns=["row", "distance"])
    idx = np.argpartition(d, k - 1)[:k]          # O(n) partial sort
    idx = idx[np.argsort(d[idx])]
    return pd.DataFrame({"row": cand[idx], "distance": d[idx]})


def spotify_url(track_id: str) -> str:
    return f"https://open.spotify.com/track/{track_id}"


# ====================================================================== data quality
def cleaning_funnel(report: dict) -> pd.DataFrame:
    """Rows remaining after each cleaning step (from meta.json's cleaning_report)."""
    steps = [
        ("Raw rows", report["raw_rows"]),
        ("Missing title/artist/album removed", report["raw_rows"] - report["dropped_missing_text"]),
        ("Invalid audio removed", report["rows_after_cleaning"]),
        ("Duplicate track_id merged", report["unique_track_ids_after_cleaning"]),
        ("Same title + artists merged", report["unique_songs"]),
    ]
    return pd.DataFrame(steps, columns=["step", "rows"])

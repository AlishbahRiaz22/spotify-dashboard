"""Offline preprocessing: raw CSV -> cleaned, deduplicated, modelled parquet/json.

Run once from the project root:
    python src/preprocess.py            # auto-pick k (best silhouette in 4..7)
    python src/preprocess.py --k 6      # force k (capped at 8)

The Streamlit app only READS the outputs; it never refits a model, so the
dashboard is fast and every user sees the same clusters.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Make "from src..." imports work when this file is run directly as a script
# (python puts src/ on sys.path, not the project root).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config as C  # noqa: E402
from src.genre_map import to_parent  # noqa: E402

T0 = time.time()


def log(msg: str) -> None:
    """Print a progress line with elapsed seconds."""
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- 1. load
def load_raw(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read the raw CSV, drop the pandas index column, start the cleaning report."""
    if not path.exists():
        sys.exit(f"ERROR: raw dataset not found at {path}.\n"
                 "Download the Kaggle 'Spotify Tracks Dataset' (Maharshi Pandya) "
                 "and save it as data/raw/dataset.csv.")
    df = pd.read_csv(path)
    # "Unnamed: 0" is just the row index written by a previous to_csv() call.
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    report = {
        "raw_rows": int(len(df)),
        "raw_unique_track_ids": int(df["track_id"].nunique()),
        "duplicate_track_id_rows": int(df["track_id"].duplicated().sum()),
        "missing_per_column": {c: int(n) for c, n in df.isna().sum().items()},
    }
    return df, report


# ---------------------------------------------------------------- 2. clean
def drop_invalid(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Remove rows with missing text fields or physically impossible audio values."""
    n0 = len(df)
    df = df.dropna(subset=["track_name", "artists", "album_name"])
    report["dropped_missing_text"] = int(n0 - len(df))

    # tempo == 0 and time_signature == 0 mean Spotify's analyser failed (no beat
    # detected); durations under 30 s are snippets/intros. Count each rule on
    # the same frame so the report shows how many rows each rule matches.
    bad_tempo = df["tempo"] == 0
    bad_ts = df["time_signature"] == 0
    too_short = df["duration_ms"] < C.MIN_DURATION_MS
    report["invalid_tempo_rows"] = int(bad_tempo.sum())
    report["invalid_time_signature_rows"] = int(bad_ts.sum())
    report["too_short_rows"] = int(too_short.sum())
    invalid = bad_tempo | bad_ts | too_short
    report["dropped_invalid_audio"] = int(invalid.sum())
    df = df.loc[~invalid].copy()
    report["rows_after_cleaning"] = int(len(df))
    return df


# ---------------------------------------------------------------- 3. dedup
def _norm_text(s: pd.Series) -> pd.Series:
    """Lowercase, trim and collapse whitespace so trivial differences don't block a match."""
    return s.str.lower().str.strip().map(lambda x: re.sub(r"\s+", " ", x))


def _norm_artists(s: pd.Series) -> pd.Series:
    """Normalise a ';'-separated artist list and sort it, so 'A;B' == 'B;A'."""
    return s.map(lambda x: ";".join(sorted(re.sub(r"\s+", " ", a.strip().lower())
                                          for a in x.split(";"))))


def deduplicate(df: pd.DataFrame, report: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two-layer dedup -> (songs, song_genre).

    Layer a) one track_id listed under several genres (the dataset samples
    ~1000 tracks *per genre*, so popular tracks appear repeatedly).
    Layer b) the same recording released under different ids (single vs album
    version). We treat identical normalised title + artist set as one song.

    Both layers collapse to a "song_key"; within a key we keep the row with the
    highest popularity (the version listeners actually play). All genre labels
    of every merged row are kept in song_genre so genre filters don't lose songs.
    """
    df = df.copy()
    df["song_key"] = _norm_text(df["track_name"]) + "||" + _norm_artists(df["artists"])

    # Sort so the first row per key is the most popular; track_id breaks ties
    # deterministically, so re-runs always pick the same representative.
    df = df.sort_values(["popularity", "track_id"], ascending=[False, True])
    songs = df.drop_duplicates("song_key", keep="first").copy()
    songs["song_id"] = songs["track_id"]

    report["unique_track_ids_after_cleaning"] = int(df["track_id"].nunique())
    report["unique_songs"] = int(len(songs))
    report["merged_by_track_id"] = int(len(df) - df["track_id"].nunique())
    report["merged_by_title_artist"] = int(df["track_id"].nunique() - len(songs))

    # Every original (row -> genre) is re-pointed at its song's representative id.
    key_to_song = songs.set_index("song_key")["song_id"]
    pairs = pd.DataFrame({"song_id": df["song_key"].map(key_to_song).values,
                          "track_genre": df["track_genre"].values})
    song_genre = pairs.drop_duplicates().reset_index(drop=True)
    song_genre["parent_genre"] = song_genre["track_genre"].map(to_parent)
    report["song_genre_pairs"] = int(len(song_genre))

    # n_genres helps explain why a song shows up under several filters.
    n_genres = song_genre.groupby("song_id").size()
    songs["n_genres"] = songs["song_id"].map(n_genres).astype(int)
    songs = songs.drop(columns=["song_key", "track_id"]).reset_index(drop=True)
    return songs, song_genre


# ---------------------------------------------------------------- 4. derived
def add_derived(songs: pd.DataFrame) -> pd.DataFrame:
    """Columns the dashboard needs that aren't in the raw data."""
    # The representative row's genre is a "main" genre for single-label views;
    # multi-genre membership lives in song_genre.
    songs["parent_genre"] = songs["track_genre"].map(to_parent)
    songs["duration_min"] = songs["duration_ms"] / 60_000
    songs["primary_artist"] = songs["artists"].str.split(";").str[0].str.strip()
    songs["explicit"] = songs["explicit"].astype(bool)
    return songs


# ---------------------------------------------------------------- 5-6. scale + PCA
def scale_and_pca(songs: pd.DataFrame) -> tuple[np.ndarray, PCA]:
    """Z-score the model features, then fit PCA with all components.

    WHY scale: tempo (~60-200 BPM) and loudness (~-60-0 dB) would otherwise
    dominate distances and variance purely because of their units.
    """
    X = songs[C.MODEL_FEATURES].to_numpy(dtype=float)
    Z = StandardScaler().fit_transform(X)
    pca = PCA(n_components=len(C.MODEL_FEATURES), random_state=C.RANDOM_STATE).fit(Z)
    return Z, pca


# ---------------------------------------------------------------- 7. K-Means
def evaluate_k(Z: np.ndarray) -> pd.DataFrame:
    """Fit K-Means for each k in K_RANGE; record inertia (elbow) and silhouette."""
    rng = np.random.default_rng(C.RANDOM_STATE)
    # One fixed sample for every k so silhouettes are comparable across k.
    sample_idx = rng.choice(len(Z), size=min(C.SILHOUETTE_SAMPLE, len(Z)), replace=False)
    rows = []
    for k in C.K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit(Z)
        sil = silhouette_score(Z[sample_idx], km.labels_[sample_idx])
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(sil)})
        log(f"  k={k:2d}  inertia={km.inertia_:12.0f}  silhouette={sil:.4f}")
    return pd.DataFrame(rows)


def choose_k(k_table: pd.DataFrame, k_override: int | None) -> int:
    """Best silhouette within K_AUTO_RANGE, unless the user forces --k (max 8)."""
    if k_override is not None:
        k = int(min(max(k_override, 2), C.K_MAX_OVERRIDE))
        if k != k_override:
            log(f"  --k {k_override} out of range, using k={k} (allowed 2..{C.K_MAX_OVERRIDE})")
        return k
    lo, hi = C.K_AUTO_RANGE
    window = k_table[(k_table["k"] >= lo) & (k_table["k"] <= hi)]
    return int(window.loc[window["silhouette"].idxmax(), "k"])


def fit_final_kmeans(Z: np.ndarray, k: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Fit the chosen k, renumber clusters by size (1 = largest), return labels + centroids.

    WHY renumber: K-Means label ids are arbitrary; ordering by size makes
    "C1" stable and meaningful, and keeps cluster colours consistent.
    """
    km = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit(Z)
    sizes = np.bincount(km.labels_, minlength=k)
    order = np.argsort(-sizes, kind="stable")              # old ids, largest first
    remap = {old: new + 1 for new, old in enumerate(order)}
    labels = np.vectorize(remap.get)(km.labels_)
    # Centroids are already in z-score units because K-Means ran on Z.
    centroids = pd.DataFrame(km.cluster_centers_[order], columns=C.MODEL_FEATURES)
    centroids.index = pd.Index(range(1, k + 1), name="cluster")
    return labels, centroids


def name_clusters(centroids: pd.DataFrame) -> dict[int, str]:
    """Name each cluster after its 2 most extreme centroid z-scores.

    HOW: rank features by |z|; the sign gives "High"/"Low".
    e.g. z(energy)=+1.1, z(acousticness)=-0.9 -> "High energy · Low acousticness".
    """
    names = {}
    for cid, row in centroids.iterrows():
        top = row.abs().sort_values(ascending=False).index[:2]
        parts = [f"{'High' if row[f] > 0 else 'Low'} {f}" for f in top]
        names[int(cid)] = parts[0] + " · " + parts[1]
    return names


# ---------------------------------------------------------------- main
def main(k_override: int | None = None) -> None:
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    log(f"Loading {C.RAW_PATH.relative_to(C.ROOT)}")
    df, report = load_raw(C.RAW_PATH)
    log(f"  raw rows: {report['raw_rows']:,}")

    log("Cleaning (missing text, invalid tempo/time signature, < 30 s)")
    df = drop_invalid(df, report)
    log(f"  rows after cleaning: {report['rows_after_cleaning']:,}")

    log("Deduplicating (track_id across genres, then title + artists)")
    songs, song_genre = deduplicate(df, report)
    songs = add_derived(songs)
    log(f"  unique songs: {report['unique_songs']:,}   song-genre pairs: {len(song_genre):,}")

    log("Scaling + PCA")
    Z, pca = scale_and_pca(songs)
    pcs = pca.transform(Z)
    for i in range(3):
        songs[f"PC{i + 1}"] = pcs[:, i]
    explained = pca.explained_variance_ratio_
    pc_names = [f"PC{i + 1}" for i in range(len(explained))]
    # components_ rows are PCs; transpose so rows = features (easier heatmap).
    loadings = pd.DataFrame(pca.components_.T, index=C.MODEL_FEATURES, columns=pc_names)
    loadings.index.name = "feature"

    log(f"K-Means for k = {C.K_RANGE.start}..{C.K_RANGE.stop - 1} "
        f"(silhouette on {C.SILHOUETTE_SAMPLE:,}-song sample)")
    k_table = evaluate_k(Z)
    k = choose_k(k_table, k_override)
    log(f"Chosen k = {k}" + (" (override)" if k_override else " (best silhouette in 4..7)"))
    labels, centroids = fit_final_kmeans(Z, k)
    songs["cluster"] = labels.astype(int)
    cluster_names = name_clusters(centroids)
    centroids.insert(0, "name", centroids.index.map(cluster_names))

    log("Saving outputs")
    songs.to_parquet(C.SONGS_PATH, index=False)
    song_genre.to_parquet(C.SONG_GENRE_PATH, index=False)
    z_df = pd.DataFrame(Z, columns=C.MODEL_FEATURES)
    z_df.insert(0, "song_id", songs["song_id"].values)
    z_df.to_parquet(C.FEATURES_Z_PATH, index=False)
    loadings.to_csv(C.PCA_LOADINGS_PATH)
    k_table.to_csv(C.K_SELECTION_PATH, index=False)
    centroids.to_csv(C.CENTROIDS_PATH)

    chosen_sil = float(k_table.loc[k_table["k"] == k, "silhouette"].iloc[0])
    meta = {
        "cleaning_report": report,
        "model_features": C.MODEL_FEATURES,
        "explained_variance": [float(v) for v in explained],
        "chosen_k": k,
        "k_overridden": k_override is not None,
        "silhouette": chosen_sil,
        "cluster_names": {str(c): n for c, n in cluster_names.items()},
        "cluster_sizes": {str(c): int(n) for c, n in songs["cluster"].value_counts().sort_index().items()},
        "random_state": C.RANDOM_STATE,
    }
    C.META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"Done. Outputs in {C.PROCESSED_DIR.relative_to(C.ROOT)}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=None,
                        help=f"force number of clusters (2..{C.K_MAX_OVERRIDE})")
    main(parser.parse_args().k)

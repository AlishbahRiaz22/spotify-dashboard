"""Central configuration: paths, feature lists, labels, colours and the random seed.

Every other module imports from here so a change (e.g. a new colour or an extra
model feature) happens in exactly one place.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
# ROOT is resolved from this file's location so scripts work no matter which
# folder they are launched from (terminal, notebook, Streamlit Cloud).
ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "dataset.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

SONGS_PATH = PROCESSED_DIR / "songs.parquet"            # one row per unique song
SONG_GENRE_PATH = PROCESSED_DIR / "song_genre.parquet"  # every (song, genre) pair
FEATURES_Z_PATH = PROCESSED_DIR / "features_z.parquet"  # z-scored model features
PCA_LOADINGS_PATH = PROCESSED_DIR / "pca_loadings.csv"
K_SELECTION_PATH = PROCESSED_DIR / "k_selection.csv"
CENTROIDS_PATH = PROCESSED_DIR / "cluster_centroids.csv"
META_PATH = PROCESSED_DIR / "meta.json"

FIGURES_DIR = ROOT / "reports" / "figures"              # notebook PNG exports

# ---------------------------------------------------------------- modelling
RANDOM_STATE = 42

# Features used for scaling, PCA, K-Means and similarity search.
# key / mode / time_signature are categorical (used as filters instead) and
# liveness describes the recording (live vs studio), not the song's sound.
MODEL_FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "valence",
    "tempo",
]

# Features offered in the dashboard's descriptive charts (superset of the above).
DISPLAY_FEATURES = MODEL_FEATURES + ["liveness", "duration_min"]

# Features that are NOT on a 0-1 scale; min-max scaled for the radar chart.
UNBOUNDED_FEATURES = ["loudness", "tempo", "duration_min"]

K_RANGE = range(2, 11)          # k values evaluated for the elbow/silhouette charts
K_AUTO_RANGE = (4, 7)           # auto-pick best silhouette inside this window
K_MAX_OVERRIDE = 8              # palette has 8 colours -> never more than 8 clusters
SILHOUETTE_SAMPLE = 20_000      # silhouette is O(n^2); a fixed sample keeps it fast

MIN_DURATION_MS = 30_000        # anything shorter is a snippet/intro, not a song

# ---------------------------------------------------------------- labels
FEATURE_LABELS = {
    "danceability": "Danceability (0–1)",
    "energy": "Energy (0–1)",
    "loudness": "Loudness (dB)",
    "speechiness": "Speechiness (0–1)",
    "acousticness": "Acousticness (0–1)",
    "instrumentalness": "Instrumentalness (0–1)",
    "valence": "Valence / positivity (0–1)",
    "tempo": "Tempo (BPM)",
    "liveness": "Liveness (0–1)",
    "duration_min": "Duration (min)",
    "popularity": "Popularity (0–100)",
}

# Short names for axis ticks / heatmap labels where space is tight.
FEATURE_SHORT = {
    "danceability": "Danceability",
    "energy": "Energy",
    "loudness": "Loudness",
    "speechiness": "Speechiness",
    "acousticness": "Acousticness",
    "instrumentalness": "Instrumentalness",
    "valence": "Valence",
    "tempo": "Tempo",
    "liveness": "Liveness",
    "duration_min": "Duration",
    "popularity": "Popularity",
}

KEY_NAMES = ["C", "C♯/D♭", "D", "D♯/E♭", "E", "F", "F♯/G♭", "G", "G♯/A♭", "A", "A♯/B♭", "B"]

# ---------------------------------------------------------------- colours
# Fixed categorical palette. Index i always belongs to the same entity
# (cluster C1 -> PALETTE[0], C2 -> PALETTE[1], ...); never cycled.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PRIMARY = "#257de0"     # single-series bars
MUTED = "#c8cdd3"       # greyed-out / de-emphasised marks
POS_COLOR = "#257de0"   # positive correlation (blue end of diverging scale)
NEG_COLOR = "#ec4647"   # negative correlation (red end)

# Diverging blue <-> grey <-> red, used with zmin=-1, zmax=1.
# Red = negative, blue = positive, grey midpoint = 0.
DIVERGING_SCALE = [[0.0, "#c62f35"], [0.25, "#ee9a9c"], [0.5, "#eeeeee"],
                   [0.75, "#8fbcef"], [1.0, "#1a5fb0"]]
# Sequential single-hue blue for counts / shares / means.
SEQUENTIAL_SCALE = [[0.0, "#f2f7fd"], [0.5, "#7fb2ec"], [1.0, "#174f93"]]


def cluster_color(cluster_id: int) -> str:
    """Colour for cluster C<cluster_id> (1-based). Same on every page."""
    return PALETTE[(cluster_id - 1) % len(PALETTE)]

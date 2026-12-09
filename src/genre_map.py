"""Map the dataset's ~114 Spotify genre labels to 12 broader parent genres.

WHY: 114 sub-genres are too many to compare visually (a chart with 114 bars or a
heatmap with 114 rows is unreadable). Grouping them into a dozen parents gives a
readable overview, while the sub-genre stays available as a drill-down filter.
The grouping is a judgement call based on musical style; regional/language
labels (e.g. "french", "turkish") go to "World & Regional" because they describe
a market, not a sound.
"""

PARENT_GENRES = {
    "Pop": [
        "pop", "indie-pop", "power-pop", "synth-pop", "k-pop", "j-pop", "j-idol",
        "cantopop", "mandopop", "pop-film", "anime",
    ],
    "Rock": [
        "rock", "alt-rock", "alternative", "indie", "hard-rock", "psych-rock",
        "punk", "punk-rock", "grunge", "emo", "j-rock", "rock-n-roll",
        "rockabilly", "garage", "goth",
    ],
    "Metal & Hardcore": [
        "metal", "heavy-metal", "black-metal", "death-metal", "metalcore",
        "grindcore", "hardcore", "industrial",
    ],
    "Electronic & Dance": [
        "edm", "electro", "electronic", "house", "deep-house", "chicago-house",
        "progressive-house", "techno", "detroit-techno", "minimal-techno",
        "trance", "dubstep", "drum-and-bass", "breakbeat", "hardstyle", "idm",
        "trip-hop", "club", "dance", "j-dance",
    ],
    "Hip-Hop & R&B": ["hip-hop", "r-n-b"],
    "Soul, Funk & Gospel": ["soul", "funk", "groove", "disco", "gospel"],
    "Jazz & Blues": ["jazz", "blues"],
    "Latin & Brazilian": [
        "latin", "latino", "reggaeton", "salsa", "samba", "pagode", "sertanejo",
        "forro", "mpb", "brazil", "tango", "spanish",
    ],
    "Folk, Country & Acoustic": [
        "country", "bluegrass", "honky-tonk", "folk", "acoustic",
        "singer-songwriter", "songwriter", "guitar",
    ],
    "Classical & Ambient": [
        "classical", "opera", "piano", "ambient", "new-age", "sleep", "study", "chill",
    ],
    "World & Regional": [
        "afrobeat", "dancehall", "reggae", "ska", "dub", "indian", "iranian",
        "turkish", "malay", "french", "german", "swedish", "british", "world-music",
    ],
    "Kids, Stage & Mood": [
        "children", "kids", "disney", "show-tunes", "comedy", "happy", "sad",
        "romance", "party",
    ],
}

OTHER = "Other"

# Flatten to {sub_genre: parent} for O(1) lookup.
GENRE_TO_PARENT = {sub: parent for parent, subs in PARENT_GENRES.items() for sub in subs}

# Display order for parent genres (dict order above, "Other" last).
PARENT_ORDER = list(PARENT_GENRES) + [OTHER]


def to_parent(genre: str) -> str:
    """Return the parent genre for a Spotify sub-genre label ('Other' if unmapped)."""
    return GENRE_TO_PARENT.get(genre, OTHER)

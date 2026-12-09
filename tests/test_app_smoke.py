"""Smoke test: every dashboard page renders without an exception under a range
of filter combinations (defaults, narrow, tiny and empty results).

Uses Streamlit's headless AppTest, so no browser is needed:
    pytest tests/test_app_smoke.py
"""
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src import config as C  # noqa: E402

PAGES = [
    "pages/1_overview.py", "pages/2_audio_features.py", "pages/3_popularity.py",
    "pages/4_similarity.py", "pages/5_genres.py", "pages/6_song_explorer.py",
    "pages/7_data_quality.py",
]

FILTER_CASES = {
    "defaults": {},
    "rock_explicit_minor": {"f_parents": ["Rock"], "f_explicit": "Explicit", "f_mode": "Minor"},
    "subgenre_cluster": {"f_parents": ["Electronic & Dance"], "f_subs": ["techno"], "f_clusters": [2]},
    "single_popularity": {"f_popularity": (50, 50)},          # popularity is constant
    "tiny": {"f_subs": ["comedy"], "f_popularity": (70, 100)},  # a handful of songs
    "empty": {"f_popularity": (100, 100), "f_parents": ["Jazz & Blues"]},
    "long_tracks": {"f_duration": (9.5, 10.0), "f_zero": False},
    "stale_subgenre": {"f_parents": ["Rock"], "f_subs": ["blues", "punk"]},  # blues not under Rock
}

pytestmark = pytest.mark.skipif(not C.SONGS_PATH.exists(), reason="run src/preprocess.py first")


@pytest.mark.parametrize("case", list(FILTER_CASES))
@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page, case):
    at = AppTest.from_file(str(C.ROOT / "app.py"), default_timeout=120)
    for k, v in FILTER_CASES[case].items():
        at.session_state[k] = v
    at.run()
    at.switch_page(page)
    at.run()
    assert not at.exception, f"{page} [{case}]: {at.exception}"

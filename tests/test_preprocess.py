"""Checks on the preprocessing outputs and the dedup logic.

    python src/preprocess.py   # once, to create data/processed/
    pytest
"""
import json

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.preprocess import deduplicate, drop_invalid

needs_outputs = pytest.mark.skipif(not C.SONGS_PATH.exists(), reason="run src/preprocess.py first")


@pytest.fixture(scope="module")
def songs():
    return pd.read_parquet(C.SONGS_PATH)


@pytest.fixture(scope="module")
def meta():
    return json.loads(C.META_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- outputs
@needs_outputs
def test_no_duplicate_song_ids(songs):
    assert songs["song_id"].is_unique


@needs_outputs
def test_no_duplicate_title_artist(songs):
    key = songs["track_name"].str.lower().str.strip() + "||" + songs["artists"].str.lower()
    assert key.duplicated().sum() == 0


@needs_outputs
def test_no_invalid_audio_rows(songs):
    assert (songs["tempo"] > 0).all()
    assert (songs["time_signature"] > 0).all()
    assert (songs["duration_ms"] >= C.MIN_DURATION_MS).all()


@needs_outputs
def test_every_song_has_a_cluster(songs, meta):
    assert songs["cluster"].notna().all()
    assert set(songs["cluster"].unique()) == set(range(1, meta["chosen_k"] + 1))
    # renumbered by size: C1 is the largest cluster
    sizes = songs["cluster"].value_counts().sort_index()
    assert sizes.is_monotonic_decreasing


@needs_outputs
def test_pca_explained_variance_sums_to_one(meta):
    assert np.isclose(sum(meta["explained_variance"]), 1.0, atol=1e-6)


@needs_outputs
def test_every_song_has_a_genre():
    sg = pd.read_parquet(C.SONG_GENRE_PATH)
    s = pd.read_parquet(C.SONGS_PATH, columns=["song_id"])
    assert set(sg["song_id"]) == set(s["song_id"])


# ---------------------------------------------------------------- dedup logic on toy data
def _row(tid, name, artists, genre, pop, tempo=120.0, ts=4, dur=200_000):
    return dict(track_id=tid, track_name=name, artists=artists, album_name="x", track_genre=genre,
                popularity=pop, tempo=tempo, time_signature=ts, duration_ms=dur)


def test_dedup_both_layers_keeps_most_popular():
    df = pd.DataFrame([
        _row("a", "Song", "X;Y", "pop", 50),
        _row("a", "Song", "X;Y", "dance", 50),       # layer a: same id, another genre
        _row("b", "song ", "y; x", "pop", 70),       # layer b: same song, other id, more popular
        _row("c", "Other", "Z", "rock", 10),
    ])
    report = {}
    songs, pairs = deduplicate(df, report)
    assert len(songs) == 2
    assert songs.loc[songs["track_name"].str.strip().str.lower() == "song", "song_id"].item() == "b"
    # genre labels of all merged rows survive
    assert set(pairs.loc[pairs["song_id"] == "b", "track_genre"]) == {"pop", "dance"}


def test_drop_invalid_rules():
    df = pd.DataFrame([
        _row("ok", "A", "X", "pop", 1),
        _row("t0", "B", "X", "pop", 1, tempo=0),
        _row("s0", "C", "X", "pop", 1, ts=0),
        _row("short", "D", "X", "pop", 1, dur=10_000),
    ])
    out = drop_invalid(df, {})
    assert list(out["track_id"]) == ["ok"]

"""End-to-end unit and integration tests for CineVibe backend and architecture."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import requests

from src.build_index import (
    DROPPED_NOISY_COLUMNS,
    KEPT_SOURCE_COLUMNS,
    build_index,
    format_semantic_text,
    load_and_clean_movies,
)
from src.pitches import generate_pitches
from src.recommender import MovieRecommender
from src.tmdb import build_poster_url, fetch_upcoming_movies


class _FakeEmbeddingModel:
    """Deterministic lightweight embedding mock for offline/fast tests."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode(self, texts, batch_size=128, show_progress_bar=False, normalize_embeddings=True):
        vectors = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            lower = text.lower()
            # Map distinct themes to distinct orthogonal subspaces so semantic + MMR behave realistically.
            if "sci-fi" in lower or "space" in lower or "lonely" in lower or "mind-bending" in lower:
                vec[0] += 3.0
                vec[1] += 1.0
            if "cozy" in lower or "warm" in lower or "comfort" in lower or "baking" in lower:
                vec[2] += 3.0
            if "cry" in lower or "grief" in lower or "emotional" in lower or "drama" in lower:
                vec[3] += 3.0
            if "action" in lower or "adrenaline" in lower or "heist" in lower:
                vec[4] += 3.0
            if "comedy" in lower or "laugh" in lower or "hilarious" in lower:
                vec[5] += 3.0
            if "korean" in lower or "seoul" in lower:
                vec[6] += 2.0
            if "horror" in lower or "haunted" in lower:
                vec[7] += 3.0
            if "franchise clone" in lower:
                # Near-identical vector to test MMR diversity penalty.
                vec[0] = 3.0
                vec[1] = 1.0
            # Deterministic small tie-breaker hash per title/text.
            vec[8 + (abs(hash(lower)) % (self.dim - 8))] += 0.25
            norm = np.linalg.norm(vec)
            if norm > 0 and normalize_embeddings:
                vec = vec / norm
            vectors.append(vec)
        return np.vstack(vectors)


def _sample_raw_csv(tmp_path: Path) -> Path:
    rows = [
        # Valid high-vote sci-fi (duplicate pair to test deduplication keeping highest votes)
        {
            "Unnamed: 0": 0,
            "title": "Solar Echo",
            "status": "Released",
            "release_date": "2014-11-07",
            "runtime": 148,
            "original_language": "en",
            "overview": "A lonely astronaut discovers an enigmatic sci-fi signal in deep space.",
            "tagline": "Space remembers.",
            "genres": "Sci-Fi, Drama",
            "keywords": "space|lonely|time dilation",
            "cast": "Actor A, Actor B, Actor C, Actor D, Actor E, Actor F",
            "director": "Director One",
            "vote_average": 8.4,
            "vote_count": 12000,
            "imdb_rating": 8.6,
            "imdb_votes": 150000,
            "imdb_id": "tt1000001",
            "poster_path": "/solar.jpg",
            "certification_us": "PG-13",
            "revenue": 500000000,
            "budget": 100000000,
            "popularity": 99.1,
            "original_title": "Solar Echo",
            "production_companies": "Studio X",
            "production_countries": "USA",
            "spoken_languages": "English",
            "director_of_photography": "DP Name",
            "writers": "Writer Name",
            "producers": "Producer Name",
            "music_composer": "Composer Name",
        },
        # Lower-vote duplicate of Solar Echo (2014) -> should be dropped in deduplication
        {
            "Unnamed: 0": 1,
            "title": "Solar Echo",
            "status": "Released",
            "release_date": "2014-11-07",
            "runtime": 148,
            "original_language": "en",
            "overview": "Duplicate lower-vote entry.",
            "tagline": "",
            "genres": "Sci-Fi",
            "keywords": "space",
            "cast": "Actor A",
            "director": "Director One",
            "vote_average": 6.0,
            "vote_count": 60,
            "imdb_rating": np.nan,
            "imdb_votes": np.nan,
            "imdb_id": None,
            "poster_path": None,
            "certification_us": None,
            "revenue": 0,
            "budget": 0,
            "popularity": 1.0,
            "original_title": "Solar Echo",
            "production_companies": None,
            "production_countries": None,
            "spoken_languages": None,
            "director_of_photography": None,
            "writers": None,
            "producers": None,
            "music_composer": None,
        },
        # Near-duplicate franchise clone to test MMR diversity
        {
            "Unnamed: 0": 2,
            "title": "Franchise Clone 2",
            "status": "Released",
            "release_date": "2016-05-01",
            "runtime": 130,
            "original_language": "en",
            "overview": "Franchise clone in deep space.",
            "tagline": None,
            "genres": "Sci-Fi, Drama",
            "keywords": "space|lonely",
            "cast": "Actor A, Actor B",
            "director": "Director One",
            "vote_average": 8.1,
            "vote_count": 8000,
            "imdb_rating": 8.2,
            "imdb_votes": 90000,
            "imdb_id": "tt1000002",
            "poster_path": "/clone.jpg",
            "certification_us": "PG-13",
            "revenue": 1,
            "budget": 1,
            "popularity": 1,
            "original_title": "Franchise Clone 2",
            "production_companies": None,
            "production_countries": None,
            "spoken_languages": None,
            "director_of_photography": None,
            "writers": None,
            "producers": None,
            "music_composer": None,
        },
        # Cozy Korean comedy (missing imdb_rating/votes -> tests fallback to vote_average/vote_count)
        {
            "Unnamed: 0": 3,
            "title": "Seoul Bakery",
            "status": "Released",
            "release_date": "2021-03-12",
            "runtime": 95,
            "original_language": "ko",
            "overview": "A warm, cozy Seoul neighborhood bakery brings strangers together.",
            "tagline": "Warm bread, warmer hearts.",
            "genres": "Comedy, Drama",
            "keywords": "baking|cozy|neighborhood",
            "cast": "Star 1, Star 2",
            "director": "Kim Lee",
            "vote_average": 7.9,
            "vote_count": 400,
            "imdb_rating": np.nan,
            "imdb_votes": np.nan,
            "imdb_id": "tt1000003",
            "poster_path": None,
            "certification_us": "PG",
            "revenue": 0,
            "budget": 0,
            "popularity": 10.0,
            "original_title": "Seoul Bakery",
            "production_companies": None,
            "production_countries": None,
            "spoken_languages": None,
            "director_of_photography": None,
            "writers": None,
            "producers": None,
            "music_composer": None,
        },
        # R-rated Horror (excluded by Family filter)
        {
            "Unnamed: 0": 4,
            "title": "Midnight Haunting",
            "status": "Released",
            "release_date": "1998-10-31",
            "runtime": 92,
            "original_language": "en",
            "overview": "A haunted house terrorizes visitors.",
            "tagline": None,
            "genres": "Horror, Thriller",
            "keywords": "haunted|ghosts",
            "cast": "Scream Queen",
            "director": "Horror Dir",
            "vote_average": 7.1,
            "vote_count": 1200,
            "imdb_rating": 7.2,
            "imdb_votes": 35000,
            "imdb_id": "tt1000004",
            "poster_path": "/haunt.jpg",
            "certification_us": "R",
            "revenue": 0,
            "budget": 0,
            "popularity": 10.0,
            "original_title": "Midnight Haunting",
            "production_companies": None,
            "production_countries": None,
            "spoken_languages": None,
            "director_of_photography": None,
            "writers": None,
            "producers": None,
            "music_composer": None,
        },
        # Emotional Hindi drama
        {
            "Unnamed: 0": 5,
            "title": "Monsoon Letters",
            "status": "Released",
            "release_date": "2008-08-15",
            "runtime": 122,
            "original_language": "hi",
            "overview": "An emotional drama about family letters across decades.",
            "tagline": None,
            "genres": "Drama, Romance",
            "keywords": "emotional|family|letters",
            "cast": "Lead A, Lead B",
            "director": "Dir Rao",
            "vote_average": 8.0,
            "vote_count": 900,
            "imdb_rating": 8.1,
            "imdb_votes": 22000,
            "imdb_id": "tt1000005",
            "poster_path": "/monsoon.jpg",
            "certification_us": "PG",
            "revenue": 0,
            "budget": 0,
            "popularity": 10.0,
            "original_title": "Monsoon Letters",
            "production_companies": None,
            "production_countries": None,
            "spoken_languages": None,
            "director_of_photography": None,
            "writers": None,
            "producers": None,
            "music_composer": None,
        },
        # Adrenaline Japanese action
        {
            "Unnamed: 0": 6,
            "title": "Tokyo Drift Heist",
            "status": "Released",
            "release_date": "2019-07-04",
            "runtime": 115,
            "original_language": "ja",
            "overview": "High-octane adrenaline heist through neon Tokyo.",
            "tagline": None,
            "genres": "Action, Thriller",
            "keywords": "heist|adrenaline|neon",
            "cast": "Action Star",
            "director": "Sato Ken",
            "vote_average": 7.7,
            "vote_count": 3000,
            "imdb_rating": 7.8,
            "imdb_votes": 45000,
            "imdb_id": "tt1000006",
            "poster_path": "/tokyo.jpg",
            "certification_us": "PG-13",
            "revenue": 0,
            "budget": 0,
            "popularity": 10.0,
            "original_title": "Tokyo Drift Heist",
            "production_companies": None,
            "production_countries": None,
            "spoken_languages": None,
            "director_of_photography": None,
            "writers": None,
            "producers": None,
            "music_composer": None,
        },
        # Other language family film (French)
        {
            "Unnamed: 0": 7,
            "title": "Paris Laughs",
            "status": "Released",
            "release_date": "1986-04-10",
            "runtime": 88,
            "original_language": "fr",
            "overview": "A hilarious French comedy about mistaken identities.",
            "tagline": None,
            "genres": "Comedy",
            "keywords": "laugh|comedy|paris",
            "cast": "Pierre, Claire",
            "director": "Jean Luc",
            "vote_average": 7.4,
            "vote_count": 300,
            "imdb_rating": 7.5,
            "imdb_votes": 8000,
            "imdb_id": "tt1000007",
            "poster_path": "/paris.jpg",
            "certification_us": "G",
            "revenue": 0,
            "budget": 0,
            "popularity": 5.0,
            "original_title": "Paris Laughs",
            "production_companies": None,
            "production_countries": None,
            "spoken_languages": None,
            "director_of_photography": None,
            "writers": None,
            "producers": None,
            "music_composer": None,
        },
        # Should be DROPPED: Unreleased status
        {
            "Unnamed: 0": 8,
            "title": "Future Unreleased",
            "status": "In Production",
            "release_date": "2026-01-01",
            "runtime": 100,
            "original_language": "en",
            "overview": "Not released yet.",
            "tagline": None,
            "genres": "Sci-Fi",
            "keywords": "space",
            "cast": "Nobody",
            "director": "Nobody",
            "vote_average": 9.0,
            "vote_count": 500,
            "imdb_rating": 9.0,
            "imdb_votes": 5000,
            "imdb_id": "tt9999991",
            "poster_path": None,
            "certification_us": None,
            "revenue": 0,
            "budget": 0,
            "popularity": 0,
            "original_title": "Future Unreleased",
            "production_companies": None,
            "production_countries": None,
            "spoken_languages": None,
            "director_of_photography": None,
            "writers": None,
            "producers": None,
            "music_composer": None,
        },
        # Should be DROPPED: Pre-1980
        {
            "Unnamed: 0": 9,
            "title": "Classic 1975",
            "status": "Released",
            "release_date": "1975-06-01",
            "runtime": 120,
            "original_language": "en",
            "overview": "Classic older movie.",
            "tagline": None,
            "genres": "Drama",
            "keywords": "classic",
            "cast": "Old Star",
            "director": "Old Dir",
            "vote_average": 8.5,
            "vote_count": 5000,
            "imdb_rating": 8.5,
            "imdb_votes": 50000,
            "imdb_id": "tt9999992",
            "poster_path": None,
            "certification_us": "PG",
            "revenue": 0,
            "budget": 0,
            "popularity": 0,
            "original_title": "Classic 1975",
            "production_companies": None,
            "production_countries": None,
            "spoken_languages": None,
            "director_of_photography": None,
            "writers": None,
            "producers": None,
            "music_composer": None,
        },
        # Should be DROPPED: Low votes (< 50 on both IMDb and TMDB)
        {
            "Unnamed: 0": 10,
            "title": "Tiny Indie",
            "status": "Released",
            "release_date": "2015-01-01",
            "runtime": 90,
            "original_language": "en",
            "overview": "Too few votes to pass quality threshold.",
            "tagline": None,
            "genres": "Drama",
            "keywords": "indie",
            "cast": "Indie Actor",
            "director": "Indie Dir",
            "vote_average": 7.0,
            "vote_count": 12,
            "imdb_rating": 7.0,
            "imdb_votes": 20,
            "imdb_id": "tt9999993",
            "poster_path": None,
            "certification_us": None,
            "revenue": 0,
            "budget": 0,
            "popularity": 0,
            "original_title": "Tiny Indie",
            "production_companies": None,
            "production_countries": None,
            "spoken_languages": None,
            "director_of_photography": None,
            "writers": None,
            "producers": None,
            "music_composer": None,
        },
    ]
    csv_path = tmp_path / "movies_sample.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8")
    return csv_path


def test_load_and_clean_movies_rules(tmp_path: Path) -> None:
    csv_path = _sample_raw_csv(tmp_path)
    df, stats = load_and_clean_movies(csv_path)

    assert stats["total_raw_rows"] == 11
    assert stats["released_rows"] == 10
    assert stats["filtered_rows"] == 8  # includes duplicate before dedup
    assert stats["deduplicated_rows"] == 7

    # Exact column whitelist + release_year + norm_rating
    expected_cols = list(KEPT_SOURCE_COLUMNS) + ["release_year", "norm_rating"]
    assert list(df.columns) == expected_cols

    for dropped in DROPPED_NOISY_COLUMNS:
        assert dropped not in df.columns
    assert not any(c.lower().startswith("unnamed:") for c in df.columns)

    # Dedup kept highest vote count row for Solar Echo
    solar = df[df["title"] == "Solar Echo"].iloc[0]
    assert solar["imdb_votes"] == 150000

    # Missing values NEVER filled with "-"
    for col in df.columns:
        if df[col].dtype == object:
            assert not (df[col] == "-").any()

    # Seoul Bakery has NaN imdb_rating preserved
    seoul = df[df["title"] == "Seoul Bakery"].iloc[0]
    assert pd.isna(seoul["imdb_rating"])
    assert pd.isna(seoul["poster_path"])

    # norm_rating bounded in [0, 1]
    assert df["norm_rating"].min() >= 0.0
    assert df["norm_rating"].max() <= 1.0


def test_format_semantic_text_skips_missing_and_limits_cast() -> None:
    text = format_semantic_text(
        {
            "title": "Test Film",
            "genres": "Sci-Fi, Drama",
            "keywords": "space|time|memory",
            "tagline": np.nan,
            "overview": "A deep story.",
            "cast": "Actor1, Actor2, Actor3, Actor4, Actor5, Actor6, Actor7",
            "director": None,
        }
    )
    assert "Tagline:" not in text
    assert "Director:" not in text
    assert "space, time, memory" in text
    assert "Actor1, Actor2, Actor3, Actor4, Actor5" in text
    assert "Actor6" not in text


def test_build_index_and_recommender_e2e(tmp_path: Path) -> None:
    csv_path = _sample_raw_csv(tmp_path)
    processed_dir = tmp_path / "processed"
    fake_model = _FakeEmbeddingModel()

    build_res = build_index(
        csv_path=csv_path,
        processed_dir=processed_dir,
        model=fake_model,
    )
    assert build_res.deduplicated_rows == 7
    assert Path(build_res.parquet_path).exists()
    assert Path(build_res.index_path).exists()

    rec = MovieRecommender(
        parquet_path=build_res.parquet_path,
        index_path=build_res.index_path,
        model=fake_model,
    )

    # Validation: requires at least one of moods or prompt
    with pytest.raises(ValueError):
        rec.recommend(moods=[], prompt="   ")

    # Standard recommendation with anchor + Family filter (must exclude R-rated Horror)
    result = rec.recommend(
        moods=["Mind-bending"],
        prompt="A lonely sci-fi story",
        company="Family",
        anchor_movie="Solar Echo (2014)",
        top_k=6,
    )
    titles = [m.title for m in result.recommendations]
    assert "Solar Echo" not in titles  # anchor excluded
    assert "Midnight Haunting" not in titles  # R-rated Horror excluded by Family
    assert result.relaxed_filters == []
    assert len(result.recommendations) == 5

    # Verify JSON-clean values (no NaN floats)
    as_dict = result.to_dict()
    assert isinstance(as_dict["recommendations"], list)
    for item in as_dict["recommendations"]:
        if item["imdb_rating"] is not None:
            assert not np.isnan(item["imdb_rating"])

    # Graceful filter relaxation order: era -> runtime -> company -> language
    # No Korean 1980s Epic movie exists, so Era (1980s) -> Runtime (Epic) -> Company?
    # Seoul Bakery is Korean, 2021, 95m, PG -> relaxing Era + Runtime leaves Seoul Bakery!
    relaxed_res = rec.recommend(
        moods=["Comfort / Cozy"],
        company="Family",
        runtime="Epic (140m+)",
        era="1980s",
        language="Korean",
    )
    assert [m.title for m in relaxed_res.recommendations] == ["Seoul Bakery"]
    assert relaxed_res.relaxed_filters == ["Era: 1980s", "Runtime: Epic (140m+)"]


def test_pitches_batched_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    movies = [
        {"title": "Solar Echo", "release_year": 2014, "genres": "Sci-Fi, Drama", "keywords": "space|lonely"},
        {"title": "Seoul Bakery", "release_year": 2021, "genres": "Comedy", "keywords": "cozy|baking"},
    ]

    # Missing key -> deterministic fallback
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    fallback_pitches = generate_pitches(movies, moods=["Mind-bending"], prompt="space")
    assert len(fallback_pitches) == 2
    assert all(isinstance(p, str) and len(p) > 10 for p in fallback_pitches)

    # Mocked Gemini client returning structured JSON
    fake_client = MagicMock()
    fake_parsed = SimpleNamespace(
        pitches=[
            SimpleNamespace(index=0, pitch="A hypnotic cosmic meditation tailor-made for your mind-bending craving."),
            SimpleNamespace(index=1, pitch="Warm, gentle comfort cinema baked to soothe your evening."),
        ]
    )
    fake_client.models.generate_content.return_value = SimpleNamespace(parsed=fake_parsed, text="")

    llm_pitches = generate_pitches(movies, moods=["Mind-bending"], client=fake_client)
    assert llm_pitches[0].startswith("A hypnotic cosmic meditation")
    assert llm_pitches[1].startswith("Warm, gentle comfort")
    fake_client.models.generate_content.assert_called_once()


def test_tmdb_client_success_and_offline_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    assert build_poster_url("/abc.jpg") == "https://image.tmdb.org/t/p/w500/abc.jpg"
    assert build_poster_url(None) is None

    # Missing key -> []
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    assert fetch_upcoming_movies() == []

    # Network timeout -> []
    monkeypatch.setenv("TMDB_API_KEY", "test_tmdb_key")
    with patch("src.tmdb.requests.get", side_effect=requests.Timeout("timed out")):
        assert fetch_upcoming_movies() == []

    # Valid response
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "results": [
            {
                "id": 42,
                "title": "Future Horizon",
                "release_date": "2026-12-25",
                "overview": "Sci-fi epic.",
                "poster_path": "/horizon.jpg",
                "vote_average": 7.5,
                "original_language": "en",
            }
        ]
    }
    with patch("src.tmdb.requests.get", return_value=mock_resp):
        upcoming = fetch_upcoming_movies(limit=5)
    assert len(upcoming) == 1
    assert upcoming[0].title == "Future Horizon"
    assert upcoming[0].poster_url == "https://image.tmdb.org/t/p/w500/horizon.jpg"


def test_app_py_strictly_separated_from_ml_and_apis() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    forbidden = {"faiss", "sentence_transformers", "pandas", "numpy", "google", "requests", "dotenv", "torch"}
    assert imported_roots.isdisjoint(forbidden), f"Forbidden imports in app.py: {imported_roots & forbidden}"


def test_mmr_diversity_penalizes_near_duplicates() -> None:
    # Candidate 0 and Candidate 1 are identical vectors; Candidate 2 is orthogonal with slightly lower score.
    v_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    vecs = np.vstack([v_a, v_a, v_b])
    scores = [0.90, 0.89, 0.80]
    selected = MovieRecommender._mmr_select([0, 1, 2], scores, vecs, top_k=2, lambda_mult=0.7)
    # 0 is picked first; for 2nd pick:
    # item 1 MMR = 0.7 * 0.89 - 0.3 * 1.0 = 0.323
    # item 2 MMR = 0.7 * 0.80 - 0.3 * 0.0 = 0.560 -> item 2 wins!
    assert selected == [0, 2]


def test_streamlit_app_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    csv_path = _sample_raw_csv(tmp_path)
    processed_dir = tmp_path / "processed"
    fake_model = _FakeEmbeddingModel()
    build_res = build_index(csv_path=csv_path, processed_dir=processed_dir, model=fake_model)

    rec = MovieRecommender(
        parquet_path=build_res.parquet_path,
        index_path=build_res.index_path,
        model=fake_model,
    )

    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    app_file = Path(__file__).resolve().parent.parent / "app.py"
    with patch("src.recommender.MovieRecommender", return_value=rec):
        at = AppTest.from_file(str(app_file), default_timeout=15)
        at.run()
        assert not at.exception
        # Fill vibe prompt and click submit button
        at.text_area[0].set_value("A lonely sci-fi adventure").run()
        at.button[0].click().run()
        assert not at.exception

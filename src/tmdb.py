"""TMDB v3 API client for live Upcoming Movies with timeout and offline fallback."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any

import requests
from dotenv import load_dotenv

TMDB_UPCOMING_URL = "https://api.themoviedb.org/3/movie/upcoming"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p"
_PLACEHOLDER_KEYS = {"", "your_tmdb_api_key_here", "none", "null"}


@dataclass(frozen=True)
class UpcomingMovie:
    """Normalized upcoming movie entry returned by the TMDB v3 client."""

    id: int
    title: str
    release_date: str | None
    overview: str | None
    poster_path: str | None
    poster_url: str | None
    vote_average: float | None
    original_language: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_poster_url(poster_path: str | None, size: str = "w500") -> str | None:
    """Build a TMDB poster image URL directly from ``poster_path`` without live API calls."""
    if not poster_path:
        return None
    cleaned = str(poster_path).strip()
    if not cleaned or cleaned.lower() == "nan":
        return None
    if cleaned.startswith("http://") or cleaned.startswith("https://"):
        return cleaned
    if not cleaned.startswith("/"):
        cleaned = f"/{cleaned}"
    return f"{TMDB_IMAGE_BASE}/{size}{cleaned}"


def _get_tmdb_api_key() -> str | None:
    load_dotenv()
    api_key = (os.getenv("TMDB_API_KEY") or "").strip()
    if api_key.lower() in _PLACEHOLDER_KEYS:
        return None
    return api_key


def fetch_upcoming_movies(
    limit: int = 10,
    timeout: float = 5.0,
    language: str = "en-US",
    page: int = 1,
) -> list[UpcomingMovie]:
    """Fetch upcoming releases from TMDB v3; return ``[]`` on missing key, timeout, or error."""
    api_key = _get_tmdb_api_key()
    if not api_key:
        return []

    try:
        response = requests.get(
            TMDB_UPCOMING_URL,
            params={"api_key": api_key, "language": language, "page": page},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return []

    results = payload.get("results")
    if not isinstance(results, list):
        return []

    upcoming: list[UpcomingMovie] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        title = (item.get("title") or "").strip()
        if not title:
            continue
        poster_path = item.get("poster_path")
        raw_vote = item.get("vote_average")
        vote_avg = float(raw_vote) if raw_vote is not None else None
        release_date = (item.get("release_date") or "").strip() or None
        overview = (item.get("overview") or "").strip() or None
        orig_lang = (item.get("original_language") or "").strip() or None

        upcoming.append(
            UpcomingMovie(
                id=int(item.get("id", 0)),
                title=title,
                release_date=release_date,
                overview=overview,
                poster_path=poster_path,
                poster_url=build_poster_url(poster_path),
                vote_average=vote_avg,
                original_language=orig_lang,
            )
        )
        if len(upcoming) >= limit:
            break

    return upcoming

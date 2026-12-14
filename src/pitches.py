"""Batched Gemini Flash pitch generator with deterministic fallback."""

from __future__ import annotations

import os
from typing import Any, Sequence

from dotenv import load_dotenv
from pydantic import BaseModel, Field

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
_PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "none", "null"}


class _PitchItem(BaseModel):
    index: int = Field(..., description="Zero-based index matching the input movie list.")
    pitch: str = Field(..., description="Punchy 1-sentence explanation of why this movie fits the user's vibe.")


class _PitchBatchResponse(BaseModel):
    pitches: list[_PitchItem]


def _get_field(movie: Any, key: str, default: Any = None) -> Any:
    if isinstance(movie, dict):
        return movie.get(key, default)
    return getattr(movie, key, default)


def _split_clean(raw: Any, limit: int = 3) -> list[str]:
    if not raw:
        return []
    text = str(raw).replace("|", ",")
    items = [part.strip() for part in text.split(",") if part.strip()]
    return items[:limit]


def build_deterministic_pitch(
    movie: Any,
    moods: Sequence[str] | None = None,
    prompt: str = "",
    company: str = "Any",
) -> str:
    """Create a deterministic, metadata-grounded 1-sentence pitch when Gemini is unavailable."""
    genres = _split_clean(_get_field(movie, "genres"), limit=2)
    keywords = _split_clean(_get_field(movie, "keywords"), limit=3)
    director = _get_field(movie, "director")
    mood_list = [m.strip() for m in (moods or []) if m and m.strip()]

    genre_phrase = " / ".join(genres) if genres else "genre-blending"
    if mood_list:
        vibe_phrase = f"your {' + '.join(mood_list[:2]).lower()} mood"
    elif prompt and prompt.strip():
        vibe_phrase = "your vibe request"
    else:
        vibe_phrase = "tonight's watchlist"

    details: list[str] = []
    if keywords:
        details.append(f"themes of {', '.join(keywords[:2])}")
    if director:
        details.append(f"direction by {director}")
    if company and company != "Any":
        details.append(f"a great fit for {company.lower()} viewing")

    if details:
        return f"A {genre_phrase} pick that matches {vibe_phrase} with {', '.join(details[:2])}."
    return f"A {genre_phrase} pick tailored to {vibe_phrase}."


def _get_gemini_api_key() -> str | None:
    load_dotenv()
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if api_key.lower() in _PLACEHOLDER_KEYS:
        return None
    return api_key


def _build_batch_prompt(
    movies: Sequence[Any],
    moods: Sequence[str] | None,
    prompt: str,
    company: str,
    anchor_movie: str | None,
) -> str:
    mood_str = ", ".join(moods) if moods else "None specified"
    prompt_str = prompt.strip() if prompt and prompt.strip() else "None specified"
    anchor_str = anchor_movie.strip() if anchor_movie and anchor_movie.strip() else "None"

    lines = [
        "You are a sharp, film-savvy movie curator.",
        "For EACH movie below, write exactly ONE punchy, spoiler-free sentence explaining why it fits the user's vibe.",
        "Keep each pitch concise (15-28 words), vivid, and specific to that movie.",
        "",
        f"User Moods: {mood_str}",
        f"User Vibe Prompt: {prompt_str}",
        f"Viewing Company: {company}",
        f"Anchor Movie: {anchor_str}",
        "",
        "Movies:",
    ]

    for idx, movie in enumerate(movies):
        title = _get_field(movie, "title", "Unknown")
        year = _get_field(movie, "release_year")
        genres = _get_field(movie, "genres") or "Unknown"
        keywords = _get_field(movie, "keywords") or ""
        director = _get_field(movie, "director") or ""
        overview = _get_field(movie, "overview") or ""
        lines.append(
            f"[{idx}] {title} ({year or '?'}) | Genres: {genres} | "
            f"Director: {director} | Keywords: {keywords} | Overview: {overview[:280]}"
        )

    return "\n".join(lines)


def generate_pitches(
    movies: Sequence[Any],
    moods: Sequence[str] | None = None,
    prompt: str = "",
    company: str = "Any",
    anchor_movie: str | None = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
    client: Any | None = None,
) -> list[str]:
    """Generate 1-sentence pitches for all recommended movies in one batched Gemini call.

    Falls back cleanly per movie to a deterministic explanation if the API key is missing,
    rate-limited, or returns incomplete/invalid output.
    """
    if not movies:
        return []

    fallbacks = [
        build_deterministic_pitch(m, moods=moods, prompt=prompt, company=company)
        for m in movies
    ]

    api_key = _get_gemini_api_key()
    if client is None and not api_key:
        return fallbacks

    try:
        from google import genai
        from google.genai import types

        active_client = client or genai.Client(api_key=api_key)
        batch_prompt = _build_batch_prompt(movies, moods, prompt, company, anchor_movie)
        response = active_client.models.generate_content(
            model=model_name,
            contents=batch_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_PitchBatchResponse,
                temperature=0.7,
            ),
        )

        parsed = getattr(response, "parsed", None)
        if parsed is None:
            raw_text = getattr(response, "text", "") or ""
            parsed = _PitchBatchResponse.model_validate_json(raw_text)

        pitch_by_index: dict[int, str] = {}
        for item in parsed.pitches:
            cleaned = (item.pitch or "").strip()
            if 0 <= item.index < len(movies) and cleaned:
                pitch_by_index[item.index] = cleaned

        return [pitch_by_index.get(i, fallbacks[i]) for i in range(len(movies))]
    except Exception:
        return fallbacks
